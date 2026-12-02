"""What a watch on the racket wrist would have read, worked out from the skeleton: the virtual watch (Prompt 14, item 4).

The watch measures turning in its own axes (CoreMotion's device frame): x across the face from 9 to 3 o'clock,
y from 6 to 12 o'clock, z out of the face. Strapped on the back of the wrist with the Digital Crown setting
"right" (reference/watch.py), on either wrist:

- z points out of the back of the wrist (the dorsal side),
- y points to the little finger's side,
- x = y cross z runs along the forearm: towards the elbow on a right wrist, towards the hand on a left wrist,

so pronation is + about x on either wrist, as reference.watch.pronation_sign says.

From four points of the hitting arm (elbow, wrist, index and pinky knuckles), each frame:

- the forearm's axis f = wrist - elbow,
- the back of the hand's normal n = (index - wrist) cross (pinky - wrist), turned to point out of the back of
  the hand (it points out of the palm on a right hand), less its part along f,
- z = n (the dorsal side), x = -f on a right wrist and +f on a left one, y = z cross x (the little finger's side).

The wrist bends the hand two ways, up and down and side to side, but cannot turn it about the forearm: only
the forearm turns. Any bend about an axis square to the forearm moves the hand's normal along f alone (to first
order), and f's part is taken off, so the bend never reads as roll; flexing first and then bending sideways
about the hand's own axis (the ISB wrist order) leaves it out exactly. The knuckles' own line (index - pinky)
would not: MediaPipe's index knuckle sits further down the hand than its pinky knuckle, so bending the wrist
tilts that line about the forearm.

The angular velocity in the watch's own axes comes from the frame-to-frame rotation: R_k^T R_k+1 is the turn
the watch itself felt between the frames, divided by their real time apart and centred back on the frames.
The forearm's roll is that rate about x, integrated over time from the first frame (deg, + = pronation). The
watch sits on the forearm just above the wrist, so the hand's bending is left out by construction.

The points are smoothed first (a centred average over smooth_ms, never across a gap): pose noise is far
larger frame to frame than a real arm's turn.

A virtual watch runs on the REAL skeleton when it is checked against the real watch: mirroring turns every
rotation's sense around, so compare_to_watch refuses a mirrored copy. In right-hand space (a mirrored
left-hander as a right-hander) it reads what a watch on that right-hander would read.

compare_to_watch(skeleton, watch, sync) checks it against the real watch for one hit: the correlation of the
two turn-rate traces (|omega|, which no axis convention can flip), the peak-time difference in ms (virtual
minus real, on the phone's clock) and the peak ratio (virtual over real), with the roll-rate trace's (x)
correlation alongside. scripts/virtual_watch_check.py runs it over a set of hits and writes c3.virtual_watch.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.spatial.transform import Rotation

from physics.skeleton import ARM, to_array
from pipeline.pose import smooth
from reference.mirror import swing_hand
from reference.watch import pronation_sign
from sync.clocks import ClockFit
from sync.interp import watch_at
from wrist.load import Recording

DEFAULT_SMOOTH_MS = 20.0
COMPARE_WINDOW_MS = (-300.0, 200.0)  # around contact: the forward swing, contact and the follow-through
MIN_SAMPLES = 10
VIRTUAL = "VIRTUAL"


class VirtualWatchError(ValueError):
    """The virtual watch can't be worked out or checked for this swing."""


@dataclass(frozen=True)
class VirtualWatch:
    t: np.ndarray  # the frames' times, seconds
    gyro_dps: np.ndarray  # (frames, 3): turning about the watch's own x, y, z, deg/s
    roll_deg: np.ndarray  # forearm roll from the first tracked frame, deg, + = pronation
    hand: str
    crown: str
    smooth_ms: float
    label: str = VIRTUAL

    @property
    def speed_dps(self) -> np.ndarray:
        """The total turn rate |omega|, deg/s."""
        return np.linalg.norm(self.gyro_dps, axis=1)

    @property
    def roll_rate_dps(self) -> np.ndarray:
        return self.gyro_dps[:, 0]


def _unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 1e-9, v / n, np.nan)


def watch_axes(P: np.ndarray, hand: str) -> np.ndarray:
    """(frames, 3, 3): the watch's x, y and z axes (columns) in P's coordinates, NaN where a point is missing.

    P: (frames, >=23, 3) in a right-handed frame (MediaPipe's, the pipeline's or the court's). hand: the wrist
    the watch is on, which is the racket hand.
    """
    if hand not in ARM:
        raise VirtualWatchError(f"hand must be 'R' or 'L', got {hand!r}")
    j = ARM[hand]
    wr = P[:, j["wr"]]
    f = _unit(wr - P[:, j["el"]])
    n = np.cross(P[:, j["index"]] - wr, P[:, j["pinky"]] - wr)  # out of the palm on a right hand
    n = n - np.sum(n * f, axis=1, keepdims=True) * f
    z = _unit(-n if hand == "R" else n)
    x = -f if hand == "R" else f
    y = np.cross(z, x)
    return np.stack([x, y, z], axis=-1)


def body_rates(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    """(frames, 3) angular velocity in the body's own axes (rad/s) from rotation matrices R (frames, 3, 3).

    Each pair of frames gives the turn R_k^T R_k+1 over their time apart; a frame takes the mean of the two
    pairs either side of it (one at the ends). NaN where a frame is missing.
    """
    n = len(R)
    out = np.full((n, 3), np.nan)
    if n < 2:
        return out
    ok = np.isfinite(R).all(axis=(1, 2))
    pair_ok = ok[:-1] & ok[1:]
    mid = np.full((n - 1, 3), np.nan)
    if pair_ok.any():
        rel = np.einsum("nji,njk->nik", R[:-1][pair_ok], R[1:][pair_ok])
        dt = np.diff(t)[pair_ok]
        mid[pair_ok] = Rotation.from_matrix(rel).as_rotvec() / dt[:, None]
    before = np.vstack([np.full((1, 3), np.nan), mid])
    after = np.vstack([mid, np.full((1, 3), np.nan)])
    with np.errstate(invalid="ignore"):
        both = (before + after) / 2
    out = np.where(np.isfinite(both), both, np.where(np.isfinite(before), before, after))
    out[~ok] = np.nan
    return out


def _smooth_points(P: np.ndarray, t: np.ndarray, smooth_ms: float) -> np.ndarray:
    fps = 1.0 / float(np.median(np.diff(t)))
    win = int(round(smooth_ms / 1000.0 * fps)) | 1
    # pipeline.pose.smooth writes through a reshaped view, so it needs a C-ordered array: a column pick such
    # as P[:, [13, 15]] comes back in another order and would be returned all NaN.
    return smooth(np.ascontiguousarray(P), win) if win > 1 else P


def virtual_watch_points(P: np.ndarray, t: np.ndarray, hand: str, crown: str = "right",
                         smooth_ms: float = DEFAULT_SMOOTH_MS) -> VirtualWatch:
    """The virtual watch from a (frames, >=23, 3) point array and its frame times (seconds)."""
    pronation_sign(hand, crown)  # refuses a crown-left watch until its sign has been checked (reference/watch.py)
    t = np.asarray(t, dtype=float)
    if len(t) != len(P) or len(t) < 3 or not np.all(np.diff(t) > 0):
        raise VirtualWatchError("the frames need at least three increasing times, one per frame")
    j = ARM[hand]
    keep = [j["el"], j["wr"], j["index"], j["pinky"]]
    Q = np.full_like(np.asarray(P, dtype=float), np.nan)
    Q[:, keep] = _smooth_points(np.asarray(P, dtype=float)[:, keep], t, smooth_ms) if smooth_ms > 0 else P[:, keep]
    w = body_rates(watch_axes(Q, hand), t)
    rate = np.degrees(w)
    roll = np.full(len(t), np.nan)
    ok = np.flatnonzero(np.isfinite(rate[:, 0]))
    if len(ok) >= 2:
        span = np.arange(ok[0], ok[-1] + 1)
        r = np.interp(t[span], t[ok], rate[ok, 0])
        roll[span] = cumulative_trapezoid(r, t[span], initial=0.0)
    return VirtualWatch(t=t, gyro_dps=rate, roll_deg=roll, hand=hand, crown=crown, smooth_ms=float(smooth_ms))


def virtual_watch(swing: dict, hand: str | None = None, crown: str = "right",
                  smooth_ms: float = DEFAULT_SMOOTH_MS) -> VirtualWatch:
    """The virtual watch for a Swing (lib/ghost/types.ts), on the racket wrist (hand: session.yaml's, if given)."""
    try:
        h = swing_hand(swing, hand)
    except ValueError as exc:
        raise VirtualWatchError(str(exc)) from None
    t = np.array([float(f["t"]) for f in swing.get("frames") or []])
    return virtual_watch_points(to_array(swing), t, h, crown, smooth_ms)


def clock_from_sync(data: dict[str, Any]) -> ClockFit:
    """The phone-to-watch clock line from a sync.json (sync/run.py): watch_s = offset_s + (1 + drift_ppm/1e6) phone_s."""
    if not isinstance(data, dict) or not isinstance(data.get("offset_s"), (int, float)):
        raise VirtualWatchError("this sync.json has no clock fit (offset_s): the watch was never put on the phone's clock")
    return ClockFit(offset_s=float(data["offset_s"]), drift_ppm=float(data.get("drift_ppm") or 0.0),
                    drift_fitted=bool(data.get("drift_fitted")), x_mean=float(data.get("t_mid_s") or 0.0), sxx=0.0,
                    sigma_s=float(data.get("rms_ms") or 0.0) / 1000.0, n=int(data.get("n_impacts") or 0))


def _peak(t: np.ndarray, v: np.ndarray) -> tuple[float, float]:
    """(time, value) of the largest sample, refined by a parabola through it and its neighbours."""
    k = int(np.nanargmax(v))
    if 0 < k < len(v) - 1 and np.isfinite(v[k - 1]) and np.isfinite(v[k + 1]):
        y0, y1, y2 = float(v[k - 1]), float(v[k]), float(v[k + 1])
        den = y0 - 2 * y1 + y2
        off = 0.5 * (y0 - y2) / den if abs(den) > 1e-12 else 0.0
        off = float(np.clip(off, -0.5, 0.5))
        step = (t[k + 1] - t[k - 1]) / 2
        return float(t[k] + off * step), float(y1 - 0.25 * (y0 - y2) * off)
    return float(t[k]), float(v[k])


def _corr(a: np.ndarray, b: np.ndarray) -> float | None:
    if len(a) < 3 or np.std(a) == 0 or np.std(b) == 0:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def compare_to_watch(skeleton: dict, watch: Recording, sync: ClockFit | dict[str, Any], *, hand: str | None = None,
                     crown: str = "right", t_contact_s: float | None = None,
                     window_ms: tuple[float, float] = COMPARE_WINDOW_MS,
                     smooth_ms: float = DEFAULT_SMOOTH_MS) -> dict[str, Any]:
    """The virtual watch against the real one for one hit (see the module docstring).

    skeleton: the hit's real (never mirrored) Swing, frame times on the phone's audio clock. watch: the watch's
    Recording (gyro in rad/s, its own clock). sync: the clock fit, or the sync.json that holds it.
    t_contact_s: the hit's contact time (phone clock); the swing's contactFrame without it.
    """
    meta = skeleton.get("metadata") if isinstance(skeleton.get("metadata"), dict) else {}
    if meta.get("mirrored"):
        raise VirtualWatchError("this skeleton is a mirrored copy: check the real skeleton against the real watch")
    vw = virtual_watch(skeleton, hand, crown, smooth_ms)
    fit = sync if isinstance(sync, ClockFit) else clock_from_sync(sync)
    tc = t_contact_s
    if tc is None:
        cf = skeleton.get("contactFrame")
        if isinstance(cf, bool) or not isinstance(cf, int) or not 0 <= cf < len(vw.t):
            raise VirtualWatchError("no contact time: pass t_contact_s or give the swing a contactFrame")
        tc = float(vw.t[cf])
    lo, hi = tc + window_ms[0] / 1000.0, tc + window_ms[1] / 1000.0
    real = watch_at(vw.t, fit, watch.t, np.degrees(watch.gyro)).value
    inside = (vw.t >= lo) & (vw.t <= hi)
    both = inside & np.isfinite(vw.gyro_dps).all(axis=1) & np.isfinite(real).all(axis=1)
    if both.sum() < MIN_SAMPLES:
        raise VirtualWatchError(f"only {int(both.sum())} frames have both watches inside the window "
                                f"{window_ms[0]:g} to {window_ms[1]:g} ms around contact ({MIN_SAMPLES} needed)")
    v_speed = vw.speed_dps[both]
    r_speed = np.linalg.norm(real[both], axis=1)
    sign = pronation_sign(vw.hand, crown)
    roll_corr = _corr(vw.roll_rate_dps[both], sign * real[both, 0])

    # Peaks: the virtual one on the video frames, the real one on the watch's own samples, both on the phone clock.
    tv, pv = _peak(vw.t[both], v_speed)
    w_lo, w_hi = float(fit.to_watch(lo)), float(fit.to_watch(hi))
    in_w = (watch.t >= w_lo) & (watch.t <= w_hi)
    if in_w.sum() < 3:
        raise VirtualWatchError("the watch has fewer than three samples inside the window")
    tw, pw = _peak(watch.t[in_w], np.degrees(np.linalg.norm(watch.gyro[in_w], axis=1)))
    tr = float(fit.to_phone(tw))
    return {
        "hit": skeleton.get("id"),
        "label": "MOCK" if (watch.mock or meta.get("label") == "MOCK") else "MEASURED",
        "hand": vw.hand, "crown": crown,
        "window_ms": [float(window_ms[0]), float(window_ms[1])],
        "n_samples": int(both.sum()),
        "correlation": _corr(v_speed, r_speed),
        "roll_rate_correlation": roll_corr,
        "peak_dt_ms": (tv - tr) * 1000.0,
        "peak_ratio": pv / pw if pw > 0 else None,
        "virtual_peak_dps": pv, "real_peak_dps": pw,
        "virtual_peak_s": tv, "real_peak_s": tr,
        "smooth_ms": float(smooth_ms),
    }


__all__ = ["COMPARE_WINDOW_MS", "DEFAULT_SMOOTH_MS", "VIRTUAL", "VirtualWatch", "VirtualWatchError", "body_rates",
           "clock_from_sync", "compare_to_watch", "virtual_watch", "virtual_watch_points", "watch_axes"]
