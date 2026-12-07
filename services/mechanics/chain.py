"""Splits the racket hand's speed at contact between pelvis, trunk and arm, and times the chain. Owner: aryan.

A swing file holds the joints relative to the hip centre, so every speed here is relative to the hips. How
the whole body travels across the floor is not in the file, and it is not guessed.

With H the hip centre, S, E, W the racket-side shoulder, elbow and wrist, and r_S = S - H:

    v_W = v_S + d/dt(E - S) + d/dt(W - E)                          exact
    v_S = w_pelvis x r_S + (w_thorax - w_pelvis) x r_S + rest       exact: this line defines "rest"

w_pelvis is the turn rate of the frame carried by the hip line and the vertical. w_thorax is the turn rate
of the frame carried by the shoulder line and the spine (hip centre to shoulder centre). Each term is
projected on the direction the hand moves at contact, so the five parts are speeds that add up to the
hand's speed:

    pelvis       what the pelvis's turn gives the shoulder
    trunk        what the thorax's turn on the pelvis adds to the shoulder
    rest         shoulder motion no rigid turn explains (the shoulder blade sliding, the spine bending)
    upper_arm    the elbow's motion about the shoulder
    forearm      the wrist's motion about the elbow

Every position and every rate comes from one linear operator (mechanics/localfit.py), so the sum holds to
rounding with any noise and any smoothing.

A second table, the lever view, asks a different question: how much of the HAND's speed does each turn
drive? There the pelvis and the trunk act on the whole lever from the hip centre to the wrist, and the arm
gets only what it does on top of the thorax. Both views are exact and both add up. They answer different
questions, which is why they are printed side by side.

The chain's timing: when the pelvis turn rate, the thorax turn rate, the upper arm's and the forearm's
angular speed and the hand's speed each peak, the order of those peaks, a score from -1 to +1 for how
closely the order runs from the hips out to the hand, and the lags between neighbours. An angular speed
from two joints misses any spin about the bone's own length (a camera skeleton cannot see it).

The place of a maximum is far more sensitive to noise than a value at a fixed moment, so a peak is timed on
a curve smoothed over a longer window than the split uses: 80 ms for the pelvis and the thorax, whose
rates are read off short lines (the hip line is about 0.3 m) and change slowly, down to 30 ms for the
hand. More smoothing drags the peak of a lopsided bell, so each peak also says how far it moves when its
window is halved. The peak's value is read at that moment from a curve smoothed over 30 ms, and still
reads a few percent low.

Racket-head speed is a band and never one number: the file has no racket. Its lower edge treats the racket
as a rigid extension of the forearm line. Its upper edge adds the fastest ASSUMED release of the wrist.

Uncertainty: the joints are redrawn with noise (three times larger along the camera's depth axis) and
everything is worked out again. The spread of the redraws is the sd printed beside each number.

    python -m mechanics.chain <swing.json> [--hand R] [--watch window.json] [--json PATH]
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import asdict, dataclass, replace
from typing import Any

import numpy as np

from mechanics import io as mio
from mechanics.errors import ChainError, MechanicsError
from mechanics.labels import ASSUMED, MOCK, WIDTH, fit_width, label_for, stamp
from mechanics.localfit import DEFAULT_HALF_WINDOW_S, LocalFitError, local_fit
from physics.metrics import contact_frame
from physics.skeleton import ARM, L_HIP, L_SH, R_HIP, R_SH, swing_hand, to_array, up_vector

PARTS = ("pelvis", "trunk", "rest", "upper_arm", "forearm")
SIGNALS = ("pelvis_turn", "thorax_turn", "upper_arm_speed", "forearm_speed", "hand_speed")  # hips out to the hand
ANGULAR = ("pelvis_turn", "thorax_turn", "upper_arm_speed", "forearm_speed")
PART_NAMES = {"pelvis": "pelvis", "trunk": "trunk (on the pelvis)", "rest": "rest (not a rigid turn)",
              "upper_arm": "upper arm", "forearm": "forearm"}
SIGNAL_NAMES = {"pelvis_turn": "pelvis turn rate", "thorax_turn": "thorax turn rate",
                "upper_arm_speed": "upper-arm angular speed", "forearm_speed": "forearm angular speed",
                "hand_speed": "hand speed", "watch_roll_rate": "forearm roll rate (watch)"}
MIN_FRAMES = 8  # usable frames a swing needs
MAX_CONTACT_WINDOW_S = 0.100  # a contact fit wider than this means the frames near contact are missing


@dataclass(frozen=True)
class ChainSettings:
    """Every choice the chain makes. The ASSUMED ones are printed beside the numbers they touch."""

    half_window_s: float = DEFAULT_HALF_WINDOW_S  # the local fit's half window for the split and the band
    timing_windows_s: tuple[float, ...] = (0.080, 0.080, 0.060, 0.045, 0.030)  # per signal, in SIGNALS' order
    value_window_s: float = 0.030  # the curve a peak's value is read from
    grid_step_s: float = 0.002  # how finely the signals are sampled to find their peaks
    search_s: tuple[float, float] = (-0.350, 0.060)  # where a peak is looked for, seconds from contact
    reach_m: tuple[float, float] = (0.40, 0.50)  # ASSUMED: wrist to the middle of the strings
    release_rad_s: tuple[float, float] = (0.0, 35.0)  # ASSUMED: the wrist's own release, 0 to about 2000 deg/s
    noise_m: float = 0.005  # ASSUMED: joint noise, one sd on each axis
    depth_factor: float = 3.0  # ASSUMED: how many times larger the noise is along the camera's depth axis
    depth_axis: int = 2  # z: away from a phone behind the player
    draws: int = 200  # noise redraws
    seed: int = 0


DEFAULT = ChainSettings()


# ---- vectors ---------------------------------------------------------------------------------------------

def _dot(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (a * b).sum(axis=-1)


def _norm(a: np.ndarray) -> np.ndarray:
    return np.sqrt((a * a).sum(axis=-1))


def frame_turn(a: np.ndarray, da: np.ndarray, b: np.ndarray, db: np.ndarray) -> np.ndarray:
    """Angular velocity (rad/s) of the frame that two vectors carry, from the vectors and their rates.

    The frame's first axis lies along a. Its third is b made square to a, and its second completes the set.
    For a rigid frame each axis moves as d(axis)/dt = w x axis, which gives
    w = (de2 . e3) e1 + (de3 . e1) e2 + (de1 . e2) e3. Works on any leading shape (..., 3).
    """
    na = _norm(a)[..., None]
    e1 = a / na
    de1 = (da - _dot(da, e1)[..., None] * e1) / na
    along = _dot(b, e1)[..., None]
    c = b - along * e1
    dc = db - _dot(db, e1)[..., None] * e1 - _dot(b, de1)[..., None] * e1 - along * de1
    nc = _norm(c)[..., None]
    e3 = c / nc
    de3 = (dc - _dot(dc, e3)[..., None] * e3) / nc
    e2 = np.cross(e3, e1)
    de2 = np.cross(de3, e1) + np.cross(e3, de1)
    return _dot(de2, e3)[..., None] * e1 + _dot(de3, e1)[..., None] * e2 + _dot(de1, e2)[..., None] * e3


def swing_speed(r: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Angular speed (rad/s) of a bone from its end-to-end vector r and that vector's rate v: |r x v| / |r|^2.
    Spin about the bone's own length is not in it."""
    return _norm(np.cross(r, v)) / (r * r).sum(axis=-1)


# ---- the chain on a grid of moments -------------------------------------------------------------------------

@dataclass(frozen=True)
class Motion:
    """The chain at each moment of the grid. Arrays are (..., G, 3): any leading shape (noise redraws), then
    the grid, then x, y, z. Positions are the local fit's values and rates its slopes."""

    at: np.ndarray  # (G,) the moments, seconds on the file's clock
    contact: int  # where contact sits in the grid
    r_s: np.ndarray  # hip centre to the racket shoulder
    v_s: np.ndarray
    arm: np.ndarray  # shoulder to elbow
    v_arm: np.ndarray
    fore: np.ndarray  # elbow to wrist
    v_fore: np.ndarray
    r_w: np.ndarray  # hip centre to the wrist
    v_w: np.ndarray  # the hand's velocity, fitted straight from the wrist (not as a sum of the parts)
    w_pelvis: np.ndarray
    w_thorax: np.ndarray
    half_window_s: float  # the fit's half window at contact
    points: int  # frames that carried weight at contact


def search_grid(t: np.ndarray, t_contact: float, settings: ChainSettings = DEFAULT) -> tuple[np.ndarray, int]:
    """(moments, index of contact): contact and every grid step from it that lies inside both the frames and
    the search span."""
    step = float(settings.grid_step_s)
    if not t[0] <= t_contact <= t[-1]:
        raise ChainError(f"contact at {t_contact:.4f} s lies outside the usable frames ({t[0]:.4f} to {t[-1]:.4f} s): "
                         "check the file's contact time, or record a swing that holds the moment of contact")
    lo = max(float(t[0]), t_contact + settings.search_s[0])
    hi = min(float(t[-1]), t_contact + settings.search_s[1])
    k_lo, k_hi = int(np.ceil((lo - t_contact) / step - 1e-9)), int(np.floor((hi - t_contact) / step + 1e-9))
    k = np.arange(min(k_lo, 0), max(k_hi, 0) + 1)
    at = np.clip(t_contact + k * step, t[0], t[-1])
    return at, int(np.nonzero(k == 0)[0][0])


def chain_motion(t: np.ndarray, C: np.ndarray, t_contact: float, up: np.ndarray, hand: str,
                 settings: ChainSettings = DEFAULT) -> Motion:
    """The chain on the search grid, from frame times t (n,) and the six chain joints C (..., n, 6, 3) in
    the order left hip, right hip, left shoulder, right shoulder, racket elbow, racket wrist."""
    if hand not in ARM:
        raise ChainError(f"hand must be 'R' or 'L', not {hand!r}")
    at, contact = search_grid(t, t_contact, settings)
    try:
        fit = local_fit(t, at, settings.half_window_s)
    except LocalFitError as exc:
        raise ChainError(f"the frames can't carry the chain's fit: {exc}") from exc
    if fit.half_window_s[contact] > MAX_CONTACT_WINDOW_S:
        raise ChainError(f"the nearest {int(fit.points[contact])} usable frames to contact span "
                         f"{1000 * fit.half_window_s[contact]:.0f} ms each way, too wide to say what happened at "
                         "contact: the hips, shoulders or racket arm are missing there. Use another swing.")
    X, V = fit.value(C, axis=-3), fit.rate(C, axis=-3)  # (..., G, 6, 3)
    l_hip, r_hip, l_sh, r_sh, el, wr = (X[..., j, :] for j in range(6))
    dl_hip, dr_hip, dl_sh, dr_sh, d_el, d_wr = (V[..., j, :] for j in range(6))
    hip, d_hip = (l_hip + r_hip) / 2, (dl_hip + dr_hip) / 2
    sh, d_sh = (r_sh, dr_sh) if hand == "R" else (l_sh, dl_sh)
    mid_sh, d_mid_sh = (l_sh + r_sh) / 2, (dl_sh + dr_sh) / 2
    up_b, still = np.broadcast_to(up, hip.shape), np.zeros_like(hip)
    return Motion(
        at=at, contact=contact,
        r_s=sh - hip, v_s=d_sh - d_hip, arm=el - sh, v_arm=d_el - d_sh, fore=wr - el, v_fore=d_wr - d_el,
        r_w=wr - hip, v_w=d_wr - d_hip,
        w_pelvis=frame_turn(r_hip - l_hip, dr_hip - dl_hip, up_b, still),
        w_thorax=frame_turn(r_sh - l_sh, dr_sh - dl_sh, mid_sh - hip, d_mid_sh - d_hip),
        half_window_s=float(fit.half_window_s[contact]), points=int(fit.points[contact]),
    )


def split_at_contact(m: Motion) -> dict[str, Any]:
    """The hand's speed at contact (m/s) and its five parts, in both views. Values are arrays over any
    leading shape. `sum_error` is |sum of the parts - hand speed| / hand speed, which should be rounding."""
    i = m.contact
    r_s, v_s, r_w, v_w = m.r_s[..., i, :], m.v_s[..., i, :], m.r_w[..., i, :], m.v_w[..., i, :]
    arm, v_arm, fore, v_fore = m.arm[..., i, :], m.v_arm[..., i, :], m.fore[..., i, :], m.v_fore[..., i, :]
    w_p, w_t = m.w_pelvis[..., i, :], m.w_thorax[..., i, :]
    speed = _norm(v_w)
    u = v_w / speed[..., None]
    rest = _dot(v_s - np.cross(w_t, r_s), u)
    parts = {"pelvis": _dot(np.cross(w_p, r_s), u), "trunk": _dot(np.cross(w_t - w_p, r_s), u), "rest": rest,
             "upper_arm": _dot(v_arm, u), "forearm": _dot(v_fore, u)}
    lever = {"pelvis": _dot(np.cross(w_p, r_w), u), "trunk": _dot(np.cross(w_t - w_p, r_w), u), "rest": rest,
             "upper_arm": _dot(v_arm - np.cross(w_t, arm), u), "forearm": _dot(v_fore - np.cross(w_t, fore), u)}
    return {"hand_speed": speed, "direction": u, "parts": parts, "lever": lever,
            "sum_error": np.abs(sum(parts.values()) - speed) / speed,
            "lever_sum_error": np.abs(sum(lever.values()) - speed) / speed}


def chain_signals(m: Motion, up: np.ndarray,
                  sense: np.ndarray | None = None) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """({signal: (..., G)}, sense). Turn rates are about the vertical in rad/s, signed so that the way the
    thorax turns when it turns fastest counts as positive (`sense` is that sign, so a backhand or a
    left-hander reads the same as a right-hander's forehand; pass one in to keep it across curves).
    Angular speeds are rad/s, the hand's speed is m/s."""
    pelvis, thorax = _dot(m.w_pelvis, up), _dot(m.w_thorax, up)
    if sense is None:
        k = np.argmax(np.abs(thorax), axis=-1)
        sense = np.sign(np.take_along_axis(thorax, k[..., None], axis=-1))[..., 0]
        sense = np.where(sense == 0, 1.0, sense)
    return {"pelvis_turn": pelvis * sense[..., None], "thorax_turn": thorax * sense[..., None],
            "upper_arm_speed": swing_speed(m.arm, m.v_arm), "forearm_speed": swing_speed(m.fore, m.v_fore),
            "hand_speed": _norm(m.v_w)}, sense


def peak_of(at: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(time, value, at_edge) of the largest value of y (..., G) on the evenly spaced grid `at`, refined by
    the parabola through the top sample and its two neighbours. at_edge marks a top sample at either end of
    the grid: the true peak may lie outside the search span."""
    n = y.shape[-1]
    k = np.argmax(y, axis=-1)
    edge = (k == 0) | (k == n - 1)
    kc = np.clip(k, 1, max(n - 2, 1))
    if n < 3:
        return at[k], np.take_along_axis(y, k[..., None], axis=-1)[..., 0], np.ones_like(edge)
    y0, y1, y2 = (np.take_along_axis(y, (kc + d)[..., None], axis=-1)[..., 0] for d in (-1, 0, 1))
    den = y0 - 2.0 * y1 + y2
    with np.errstate(divide="ignore", invalid="ignore"):
        off = np.where(den < 0, 0.5 * (y0 - y2) / den, 0.0)
    off = np.where(edge, 0.0, np.clip(off, -1.0, 1.0))
    step = float(at[1] - at[0])
    when = np.where(edge, at[k], at[kc] + off * step)
    value = np.where(edge, np.take_along_axis(y, k[..., None], axis=-1)[..., 0], y1 - 0.25 * (y0 - y2) * off)
    return when, value, edge


def value_at(at: np.ndarray, y: np.ndarray, when: np.ndarray) -> np.ndarray:
    """y (..., G) read at the moments `when` (...,), by a straight line between the grid's samples."""
    x = np.clip((when - at[0]) / float(at[1] - at[0]), 0.0, len(at) - 1.0)
    i = np.clip(np.floor(x).astype(int), 0, len(at) - 2)
    part = x - i
    left = np.take_along_axis(y, i[..., None], axis=-1)[..., 0]
    right = np.take_along_axis(y, (i + 1)[..., None], axis=-1)[..., 0]
    return left * (1.0 - part) + right * part


def chain_peaks(t: np.ndarray, C: np.ndarray, t_contact: float, up: np.ndarray, hand: str,
                settings: ChainSettings = DEFAULT) -> dict[str, dict[str, np.ndarray]]:
    """{signal: {"t_s" (seconds from contact), "value", "at_edge"}} for the five signals, plus
    {"sense": {"value"}}. Each signal is timed on the curve smoothed over its own window and its value is
    read from the curve smoothed over value_window_s at that moment."""
    if len(settings.timing_windows_s) != len(SIGNALS):
        raise ChainError(f"timing_windows_s needs one window for each of {', '.join(SIGNALS)}")
    windows = dict(zip(SIGNALS, (float(w) for w in settings.timing_windows_s)))
    curves: dict[float, tuple[np.ndarray, dict[str, np.ndarray]]] = {}
    sense = None
    contact = 0
    for w in sorted({*windows.values(), float(settings.value_window_s)}, reverse=True):  # calmest curve first
        m = chain_motion(t, C, t_contact, up, hand, replace(settings, half_window_s=w))
        signals, sense = chain_signals(m, up, sense)
        curves[w], contact = (m.at, signals), m.contact
    out: dict[str, dict[str, np.ndarray]] = {}
    at_v, values = curves[float(settings.value_window_s)]
    for name in SIGNALS:
        at, signals = curves[windows[name]]
        when, _, edge = peak_of(at, signals[name])
        out[name] = {"t_s": when - at[contact], "value": value_at(at_v, values[name], when), "at_edge": edge}
    out["sense"] = {"value": sense}
    return out


def order_of(times: dict[str, float]) -> list[str]:
    """The five signals in the order their peaks come (ties keep the hips-out order)."""
    return sorted(SIGNALS, key=lambda s: (times[s], SIGNALS.index(s)))


def sequence_score(times: np.ndarray) -> np.ndarray:
    """How closely the peaks run from the hips out to the hand: (pairs in order - pairs out of order) / pairs,
    over the 10 pairs of the five signals. +1 is the textbook order, -1 its reverse. times: (..., 5) in the
    order of SIGNALS."""
    total = np.zeros(times.shape[:-1])
    pairs = 0
    for i in range(times.shape[-1]):
        for j in range(i + 1, times.shape[-1]):
            total = total + np.sign(times[..., j] - times[..., i])
            pairs += 1
    return total / pairs


def racket_band(m: Motion, settings: ChainSettings = DEFAULT) -> tuple[np.ndarray, np.ndarray]:
    """(lower, upper) racket-head speed at contact in m/s, relative to the hips.

    lower: the head rides rigidly on the forearm line, `reach` past the wrist, at whichever ASSUMED reach
    gives least; plus the slowest ASSUMED wrist release. upper: the largest rigid speed over the reach, plus
    the fastest ASSUMED release times that reach."""
    i = m.contact
    fore, v_fore, v_w = m.fore[..., i, :], m.v_fore[..., i, :], m.v_w[..., i, :]
    length = _norm(fore)[..., None]
    f_hat = fore / length
    swing = (v_fore - _dot(v_fore, f_hat)[..., None] * f_hat) / length  # rate of the forearm's direction
    lo_reach, hi_reach = (float(x) for x in settings.reach_m)
    lo_rel, hi_rel = (float(x) for x in settings.release_rad_s)

    def rigid(reach: np.ndarray | float) -> np.ndarray:
        return _norm(v_w + np.asarray(reach)[..., None] * swing)

    with np.errstate(divide="ignore", invalid="ignore"):
        best = np.where(_dot(swing, swing) > 0, -_dot(v_w, swing) / _dot(swing, swing), lo_reach)
    slowest = np.clip(best, lo_reach, hi_reach)  # |v + reach x swing| is a bowl in reach: least at its bottom
    lower = rigid(slowest) + lo_rel * slowest
    upper = np.maximum(rigid(lo_reach) + hi_rel * lo_reach, rigid(hi_reach) + hi_rel * hi_reach)
    return lower, upper


# ---- one swing, with its uncertainty --------------------------------------------------------------------------

@dataclass(frozen=True)
class ChainInput:
    """What the chain needs from a swing file: frame times, the six chain joints, the hand and which way is up."""

    t: np.ndarray  # (n,) seconds, usable frames only
    C: np.ndarray  # (n, 6, 3)
    t_contact: float
    hand: str
    up: np.ndarray
    contact_from: str  # where the contact time came from
    frames_total: int
    mock: bool


def chain_joints(P: np.ndarray, hand: str) -> np.ndarray:
    """(..., n, 6, 3): both hips, both shoulders and the racket arm's elbow and wrist out of (..., n, joints, 3)."""
    if hand not in ARM:
        raise ChainError(f"hand must be 'R' or 'L', not {hand!r}")
    return P[..., [L_HIP, R_HIP, L_SH, R_SH, ARM[hand]["el"], ARM[hand]["wr"]], :]


def chain_input(swing: dict[str, Any], hand: str | None = None) -> ChainInput:
    """Read what the chain needs out of a Swing dict (lib/ghost/types.ts). Frames that lack any of the six
    chain joints are dropped. Contact is metadata.t_hit_s when the file has it, else the contact frame's time."""
    frames = swing.get("frames") if isinstance(swing, dict) else None
    if not isinstance(frames, list) or not frames:
        raise ChainError("the swing has no frames: pass a swing file written by the pipeline or the measuring step")
    P = to_array(swing)
    fps = float(swing.get("fps") or 0.0)
    times = [f.get("t") for f in frames]
    if any(not isinstance(x, (int, float)) for x in times):
        if fps <= 0:
            raise ChainError("the frames carry no times and the swing no fps, so rates can't be worked out")
        times = [i / fps for i in range(len(frames))]
    t_all = np.asarray(times, dtype=float)
    if hand is None:
        hand = swing_hand(swing, P)
    C_all = chain_joints(P, hand)
    ok = np.isfinite(C_all).all(axis=(1, 2)) & np.isfinite(t_all)
    if ok.sum() < MIN_FRAMES:
        raise ChainError(f"only {int(ok.sum())} of {len(frames)} frames hold the hips, both shoulders and the "
                         f"{'right' if hand == 'R' else 'left'} elbow and wrist; the chain needs {MIN_FRAMES}. "
                         "Check --hand, or use a swing where the racket arm is in view.")
    t, C = t_all[ok], C_all[ok]
    if np.any(np.diff(t) <= 0):
        raise ChainError("the frame times are not increasing: the swing file is damaged, write it again")
    meta = swing.get("metadata") if isinstance(swing.get("metadata"), dict) else {}
    t_hit = meta.get("t_hit_s")
    if isinstance(t_hit, (int, float)) and np.isfinite(t_hit) and t[0] <= float(t_hit) <= t[-1]:
        t_contact, source = float(t_hit), "metadata.t_hit_s"
    else:
        k = contact_frame(swing, P, hand)
        t_contact = float(t_all[k])
        source = "contactFrame" if isinstance(swing.get("contactFrame"), int) else "fastest wrist frame (a guess)"
    try:
        up = up_vector(P)
    except ValueError as exc:
        raise ChainError(f"{exc}. The chain needs the vertical to split the pelvis's turn.") from exc
    mock = bool(meta.get("synthetic")) or meta.get("label") == MOCK
    return ChainInput(t=t, C=C, t_contact=t_contact, hand=hand, up=up, contact_from=source,
                      frames_total=len(frames), mock=mock)


def chain_numbers(t: np.ndarray, C: np.ndarray, t_contact: float, up: np.ndarray, hand: str,
                  settings: ChainSettings = DEFAULT) -> dict[str, np.ndarray]:
    """Every number of the chain for joints C (..., n, 6, 3), as {flat name: array over the leading shape}."""
    m = chain_motion(t, C, t_contact, up, hand, settings)
    split, peaks = split_at_contact(m), chain_peaks(t, C, t_contact, up, hand, settings)
    lower, upper = racket_band(m, settings)
    speed = split["hand_speed"]
    out = {"hand_speed_mps": speed, "sum_error": split["sum_error"], "lever_sum_error": split["lever_sum_error"],
           "band_lower_mps": lower, "band_upper_mps": upper,
           "fit_points": np.asarray(m.points), "fit_half_window_s": np.asarray(m.half_window_s)}
    for view, key in (("parts", "part"), ("lever", "lever")):
        for name in PARTS:
            out[f"{key}_mps.{name}"] = split[view][name]
            out[f"{key}_pct.{name}"] = 100.0 * split[view][name] / speed
    for name in SIGNALS:
        value = peaks[name]["value"]
        out[f"peak_ms.{name}"] = 1000.0 * peaks[name]["t_s"]
        out[f"peak_value.{name}"] = value if name == "hand_speed" else np.degrees(value)
        out[f"peak_edge.{name}"] = peaks[name]["at_edge"].astype(float)
    for a, b in zip(SIGNALS[:-1], SIGNALS[1:]):
        out[f"lag_ms.{a}>{b}"] = out[f"peak_ms.{b}"] - out[f"peak_ms.{a}"]
    out["score"] = sequence_score(np.stack([out[f"peak_ms.{s}"] for s in SIGNALS], axis=-1))
    out["sense"] = peaks["sense"]["value"]
    return out


def noise_scale(settings: ChainSettings = DEFAULT) -> np.ndarray:
    """(3,) joint noise sd in metres on x, y, z: the depth axis gets depth_factor times the others."""
    scale = np.full(3, float(settings.noise_m))
    scale[int(settings.depth_axis)] *= float(settings.depth_factor)
    return scale


def chain_spread(t: np.ndarray, C: np.ndarray, t_contact: float, up: np.ndarray, hand: str,
                 settings: ChainSettings = DEFAULT) -> dict[str, np.ndarray]:
    """{flat name: (draws,)}: the chain's numbers for `draws` noisy copies of the joints (seeded)."""
    rng = np.random.default_rng(settings.seed)
    noisy = C[None] + rng.normal(0.0, 1.0, (int(settings.draws),) + C.shape) * noise_scale(settings)
    return chain_numbers(t, noisy, t_contact, up, hand, settings)


def _r(x: Any, digits: int = 4) -> float | None:
    x = float(x)
    return round(x, digits) if np.isfinite(x) else None


def analyse(inp: ChainInput, settings: ChainSettings = DEFAULT, watch: dict[str, Any] | None = None) -> dict[str, Any]:
    """The whole chain report for one swing, labelled MOCK for a made-up swing and PREDICTED for a real one."""
    try:
        best = chain_numbers(inp.t, inp.C, inp.t_contact, inp.up, inp.hand, settings)
        draws = chain_spread(inp.t, inp.C, inp.t_contact, inp.up, inp.hand, settings) if settings.draws > 1 else {}
    except FloatingPointError as exc:  # pragma: no cover - numpy only raises this when asked to
        raise ChainError(f"the chain's arithmetic failed: {exc}") from exc
    if not np.isfinite(best["hand_speed_mps"]) or best["hand_speed_mps"] <= 0:
        raise ChainError("the hand is not moving at contact in this file, so its speed can't be split")

    def sd(name: str) -> float | None:
        return _r(np.std(draws[name], ddof=1)) if name in draws else None

    label = label_for(inp.mock)

    def table(key: str) -> dict[str, Any]:
        return {name: {"mps": _r(best[f"{key}_mps.{name}"]), "sd_mps": sd(f"{key}_mps.{name}"),
                       "percent": _r(best[f"{key}_pct.{name}"], 2), "sd_percent": sd(f"{key}_pct.{name}")}
                for name in PARTS}

    peak_ms = {s: float(best[f"peak_ms.{s}"]) for s in SIGNALS}
    order = order_of(peak_ms)
    halved = chain_peaks(inp.t, inp.C, inp.t_contact, inp.up, inp.hand,
                         replace(settings, timing_windows_s=tuple(w / 2 for w in settings.timing_windows_s)))
    windows = dict(zip(SIGNALS, settings.timing_windows_s))
    peaks = {s: {"t_ms": _r(peak_ms[s], 2), "sd_ms": sd(f"peak_ms.{s}"), "value": _r(best[f"peak_value.{s}"], 2),
                 "sd_value": sd(f"peak_value.{s}"), "unit": "m/s" if s == "hand_speed" else "deg/s",
                 "at_edge": bool(best[f"peak_edge.{s}"]), "window_ms": _r(1000 * windows[s], 1),
                 "moves_if_window_halved_ms": _r(1000 * float(halved[s]["t_s"]) - peak_ms[s], 2)} for s in SIGNALS}
    lags = {f"{a}>{b}": {"ms": _r(best[f"lag_ms.{a}>{b}"], 2), "sd_ms": sd(f"lag_ms.{a}>{b}")}
            for a, b in zip(SIGNALS[:-1], SIGNALS[1:])}
    same_order = None
    if draws:
        drawn = np.stack([draws[f"peak_ms.{s}"] for s in SIGNALS], axis=-1)
        mine = np.array([SIGNALS.index(s) for s in order])
        same_order = _r(np.mean(np.all(np.argsort(drawn, axis=-1, kind="stable") == mine, axis=-1)), 3)
    report: dict[str, Any] = {
        "what": "kinetic chain of one swing: the racket hand's speed at contact, split, and the chain's timing",
        "hand": inp.hand,
        "contact": {"t_s": _r(inp.t_contact, 5), "from": inp.contact_from},
        "frames": {"total": inp.frames_total, "usable": int(len(inp.t)), "at_contact_fit": int(best["fit_points"]),
                   "half_window_ms": _r(1000 * float(best["fit_half_window_s"]), 2)},
        "hand_speed": {"mps": _r(best["hand_speed_mps"]), "sd_mps": sd("hand_speed_mps"),
                       "relative_to": "the hip centre"},
        "contributions": table("part"),
        "lever_view": table("lever"),
        "sum_check": {"relative_error": float(best["sum_error"]),
                      "lever_relative_error": float(best["lever_sum_error"]),
                      "worst_in_redraws": float(np.max(draws["sum_error"])) if draws else None},
        "peaks": peaks,
        "order": order,
        "order_kept_in_redraws": same_order,
        "sequence_score": {"value": _r(best["score"], 3), "sd": sd("score"),
                           "meaning": "+1 = peaks run pelvis, thorax, upper arm, forearm, hand; -1 = the reverse"},
        "lags": lags,
        "turn_sense": "anticlockwise from above" if float(best["sense"]) * float(inp.up[1] or 1.0) > 0
                      else "clockwise from above",
        "racket_head_speed_band": {
            "label": label, "kind": f"band with {ASSUMED} inputs, never one number",
            "lower_mps": _r(best["band_lower_mps"], 2), "sd_lower_mps": sd("band_lower_mps"),
            "upper_mps": _r(best["band_upper_mps"], 2), "sd_upper_mps": sd("band_upper_mps"),
            "relative_to": "the hip centre",
            "assumed": {"label": ASSUMED, "reach_m": list(settings.reach_m),
                        "release_rad_s": list(settings.release_rad_s),
                        "lower_edge": "racket rigid along the forearm line, no release",
                        "upper_edge": "rigid speed plus the fastest release times the reach"}},
        "uncertainty": {"label": ASSUMED, "method": "joints redrawn with independent noise, everything recomputed",
                        "noise_m": settings.noise_m, "depth_factor": settings.depth_factor,
                        "depth_axis": "xyz"[settings.depth_axis], "draws": settings.draws, "seed": settings.seed},
        "settings": {k: (list(v) if isinstance(v, tuple) else v) for k, v in asdict(settings).items()},
        "notes": [
            "Every speed is relative to the hip centre. How the whole body travels is not in the file.",
            "Depth is the pose model's guess from one camera, so the depth part of every speed is the weakest.",
            "An angular speed from two joints misses spin about the bone's own length.",
        ],
    }
    if watch is not None:
        report["watch_roll_rate_peak"] = watch_peak(watch, settings)
    return stamp(report, label)


def watch_peak(watch: dict[str, Any], settings: ChainSettings = DEFAULT) -> dict[str, Any]:
    """When the forearm's roll rate peaks and how high, from a watch series around one hit.

    watch: {"t_s": seconds from contact, increasing, and "roll_rate_dps" or "roll_deg"} (mechanics.io reads
    the file). The series goes through the same local fit as the joints."""
    t = np.asarray(watch["t_s"], dtype=float)
    lo, hi = max(float(t[0]), settings.search_s[0]), min(float(t[-1]), settings.search_s[1])
    if hi - lo < 4 * settings.grid_step_s:
        raise ChainError("the watch series does not cover the swing: it needs samples from before contact to "
                         "after it, with times in seconds from contact")
    at = np.arange(lo, hi + 1e-12, settings.grid_step_s)
    try:
        fit = local_fit(t, at, settings.value_window_s)
    except LocalFitError as exc:
        raise ChainError(f"the watch series can't carry a fit: {exc}") from exc
    if watch.get("roll_rate_dps") is not None:
        rate, source = fit.value(np.asarray(watch["roll_rate_dps"], dtype=float)), "roll_rate_dps"
    else:
        unwrapped = np.degrees(np.unwrap(np.radians(np.asarray(watch["roll_deg"], dtype=float))))
        rate, source = fit.rate(unwrapped), "roll_deg"
    when, value, edge = peak_of(at, np.abs(rate))
    return {"t_ms": _r(1000 * float(when), 2), "value": _r(float(value), 1), "unit": "deg/s", "from": source,
            "at_edge": bool(edge), "sign": "+" if float(rate[int(np.argmax(np.abs(rate)))]) >= 0 else "-"}


def chain_report(swing: dict[str, Any], hand: str | None = None, settings: ChainSettings = DEFAULT,
                 watch: dict[str, Any] | None = None) -> dict[str, Any]:
    """The chain report for a Swing dict. hand: "R" or "L" to overrule the file."""
    report = analyse(chain_input(swing, hand), settings, watch)
    report["swing_id"] = swing.get("id")
    return report


# ---- printing ---------------------------------------------------------------------------------------------------

def _pm(value: float | None, sd: float | None, fmt: str = "{:7.2f}") -> str:
    if value is None:
        return "      -"
    return fmt.format(value) + (f" +-{sd:5.2f}" if sd is not None else "")


def format_report(report: dict[str, Any], width: int = WIDTH) -> str:
    """The report as plain text, every block under its label, no line longer than `width`."""
    label = report["label"]
    hs = report["hand_speed"]
    lines = [
        f"KINETIC CHAIN  [{label}]  report only  swing {report.get('swing_id')}  hand {report['hand']}",
        f"contact at {report['contact']['t_s']} s (from {report['contact']['from']}); "
        f"{report['frames']['usable']} of {report['frames']['total']} frames usable; fit at contact uses "
        f"{report['frames']['at_contact_fit']} frames, +-{report['frames']['half_window_ms']} ms (asked for "
        f"+-{1000 * report['settings']['half_window_s']:g} ms)",
        f"hand speed at contact, relative to the hips: {_pm(hs['mps'], hs['sd_mps'], '{:.2f}')} m/s  [{label}]",
        "",
        f"Where the hand's speed comes from  [{label}]      share +- sd        m/s +- sd     lever view share",
    ]
    for name in PARTS:
        c, lv = report["contributions"][name], report["lever_view"][name]
        lines.append(f"  {PART_NAMES[name]:<26} {_pm(c['percent'], c['sd_percent'], '{:6.1f}')} %   "
                     f"{_pm(c['mps'], c['sd_mps'])}   {_pm(lv['percent'], lv['sd_percent'], '{:6.1f}')} %")
    lines += [
        f"  parts sum to the hand's speed to {report['sum_check']['relative_error']:.1e} (relative)",
        "  lever view: the pelvis and trunk act on the whole lever from the hips to the wrist; the arm gets",
        "  what it does on top of the thorax",
        "",
        f"When each part peaks  [{label}]    ms from contact +- sd     peak value +- sd    window  if halved",
    ]
    for name in report["order"]:
        p = report["peaks"][name]
        edge = "  EDGE" if p["at_edge"] else ""
        lines.append(f"  {SIGNAL_NAMES[name]:<26} {_pm(p['t_ms'], p['sd_ms'], '{:8.1f}')}    "
                     f"{_pm(p['value'], p['sd_value'], '{:8.1f}')} {p['unit']:<5} {p['window_ms']:5.0f} ms "
                     f"{p['moves_if_window_halved_ms']:+6.1f} ms{edge}")
    if any(report["peaks"][name]["at_edge"] for name in report["order"]):
        lines.append("  EDGE: the peak sits at the edge of the search span, so the true peak may lie outside it")
    if report.get("watch_roll_rate_peak"):
        w = report["watch_roll_rate_peak"]
        lines.append(f"  {SIGNAL_NAMES['watch_roll_rate']:<26} {w['t_ms']:8.1f}             "
                     f"{w['value']:8.1f} {w['unit']}")
    score = report["sequence_score"]
    kept = report.get("order_kept_in_redraws")
    lines.append(f"  hips-to-hand score {_pm(score['value'], score['sd'], '{:+.2f}')} (+1 = pelvis, thorax, upper arm, "
                 "forearm, hand)" + (f"; this order kept in {100 * kept:.0f}% of the noise redraws" if kept is not None
                                     else ""))
    lines.append("  lags: " + ", ".join(f"{k.replace('>', ' to ')} {_pm(v['ms'], v['sd_ms'], '{:+.1f}')} ms"
                                        for k, v in report["lags"].items()))
    band = report["racket_head_speed_band"]
    a = band["assumed"]
    lines += [
        "",
        f"Racket-head speed band  [{band['label']}, {ASSUMED} inputs]: {band['lower_mps']:.1f} to "
        f"{band['upper_mps']:.1f} m/s relative to the hips",
        f"  (sd of the edges under the noise: {band['sd_lower_mps']} and {band['sd_upper_mps']} m/s)"
        if band["sd_lower_mps"] is not None else "  (no noise redraws asked for)",
        f"  {ASSUMED}: wrist to the middle of the strings {a['reach_m'][0]} to {a['reach_m'][1]} m; the wrist's own "
        f"release {a['release_rad_s'][0]} to {a['release_rad_s'][1]} rad/s",
        "  lower edge: racket rigid along the forearm line. Never read this band as one number.",
        "",
        f"Uncertainty  [{ASSUMED}]: {report['uncertainty']['draws']} redraws with "
        f"{1000 * report['uncertainty']['noise_m']:.0f} mm joint noise, "
        f"{report['uncertainty']['depth_factor']:g} times "
        f"that along {report['uncertainty']['depth_axis']} (the camera's depth axis)",
    ]
    lines += [f"note: {n}" for n in report["notes"]]
    return "\n".join(fit_width(lines, width=width))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m mechanics.chain", description=(
        "Split the racket hand's speed at contact into what the pelvis, the trunk, the upper arm and the forearm "
        "each contribute, and time the chain's peaks. Report only."))
    parser.add_argument("swing", help="a swing file (JSON)")
    parser.add_argument("--hand", choices=["R", "L"], help="the racket hand, to overrule the file")
    parser.add_argument("--watch", help="a watch window JSON for this hit (t_ms with roll_rate_dps or roll_deg)")
    parser.add_argument("--draws", type=int, default=DEFAULT.draws, help="noise redraws for the sd (default 200)")
    parser.add_argument("--noise-mm", type=float, default=1000 * DEFAULT.noise_m,
                        help="ASSUMED joint noise in mm on each axis, three times that in depth (default 5)")
    parser.add_argument("--seed", type=int, default=DEFAULT.seed)
    parser.add_argument("--json", help="also write the report to this path")
    args = parser.parse_args(argv)
    settings = ChainSettings(draws=args.draws, noise_m=args.noise_mm / 1000.0, seed=args.seed)
    try:
        swing = mio.read_swing(args.swing)
        watch = mio.read_watch_window(args.watch) if args.watch else None
        report = chain_report(swing, hand=args.hand, settings=settings, watch=watch)
        report["source"] = str(args.swing)
    except MechanicsError as exc:
        print(f"mechanics.chain: {exc}", file=sys.stderr)
        return 2
    print(format_report(report))
    if args.json:
        print(f"report written to {mio.write_report(args.json, report)}")
    return 0


__all__ = ["DEFAULT", "PARTS", "SIGNALS", "ChainInput", "ChainSettings", "Motion", "analyse", "chain_input",
           "chain_joints", "chain_motion", "chain_numbers", "chain_peaks", "chain_report", "chain_signals",
           "chain_spread", "format_report", "frame_turn", "main", "noise_scale", "order_of", "peak_of",
           "racket_band", "search_grid", "sequence_score", "split_at_contact", "swing_speed", "watch_peak"]

if __name__ == "__main__":
    raise SystemExit(main())
