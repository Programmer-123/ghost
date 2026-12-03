"""The watch numbers at each contact, on the phone's clock. Owner: aryan.

    watch_track(clip, export, geometry, wrist, crown, duration_s)   the watch put on one clip's clock
    calibration_poses(t, gyro, rots, t0, t1)                         still, forearm-level, palm-down holds
    roll_zero(track, start_pose, end_pose)                           the block's zero for forearm roll
    watch_numbers(track, t_contact_s, zero)                          the hit table's watch columns for one hit
    sync_unc_s(track, t)                                             how far the clock mapping could be off at t

The clock fit is sync.run.sync_files (the watch's knocks matched to the clip's sounds); its line
maps any phone time to the watch's clock (sync.clocks.ClockFit), and sync.interp.time_unc_s says
how far that mapping could be off at that moment: `sync_unc_ms`. The fit takes the racket sound's
travel to the phone off every sound before matching, so the line maps the moment a sound was made, and
watch_numbers reads the watch at the moment of contact: the hit table's t_contact_s (the heard time)
less that same delay (measure/timing.py).

The columns (docs/showcase/SHOWCASE.md, "Hit table contract"):

- forearm_roll_deg: the forearm's roll at contact from the block's calibration pose (forearm level,
  palm down, held still for 2 s at the start and the end of the block), + = pronation on either wrist
  (reference.watch.pronation_sign). It is the twist about the watch's x axis (along the forearm) of
  the turn from the pose to contact, from the watch's own orientation. Its heading drifts (a Series 4
  has no compass), but that drift is a turn about the vertical, which hardly touches a twist about
  a forearm held near level. A block with no pose leaves it empty. When the start and end poses
  differ by more than SLIP_DEG about the forearm, the strap may have slipped, and the hit says so.
- roll_rate_dps: the turn rate about the watch's x axis at contact, + = pronating.
- heading_change_deg: the forearm's turn about the vertical from the top of the backswing to contact,
  + = anticlockwise seen from above, so a right-hander's forehand swing is +. The top is where that
  turn changed from backwards to forwards, after turning backwards faster than TOP_MIN_DPS, within
  BACKSWING_S before contact. A hit with no backswing leaves it empty.
- peak_rot_dps: the fastest turn (any axis) from 150 ms before contact to 100 ms after, as
  wrist.metrics does. At 100 samples a second a short peak can fall between samples, so it is a
  lower bound.
- sync_unc_ms: how far the clock mapping could be off at the contact.

Two things leave a hit's watch columns empty on purpose, with a reason in its flags:

- A contact with a gap in the recording anywhere from BACKSWING_S before it to 0.1 s after it gets
  none of them: "contact in a gap in the watch recording". A gap (wrist.load's Recording.gaps) is
  where Sensor Logger wrote no samples, and the even time grid is interpolated across it. A still
  stretch inside a gap is never taken for a calibration pose either.
- A recording from a phone's own sensors (Sensor Logger's Accelerometer.csv and Gyroscope.csv, a
  phone strapped to the forearm, Recording.device "phone") gives no forearm_roll_deg or
  roll_rate_dps: both are turns about the WATCH's x axis with the watch's sign, and a phone's axis
  along the forearm, and which way it turns with pronation, depend on how it was strapped. The flag
  says "no forearm roll from phone sensors". heading_change_deg (a turn about the vertical, from the
  phone's own orientation), peak_rot_dps and sync_unc_ms don't depend on the axes and are kept.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from sync.clocks import ClockFit
from wrist.load import Recording

STILL_DPS = 15.0  # a hold: every axis together turning slower than this
POSE_MIN_S = 1.8  # the protocol says 2 s; a little slack for the start and end of the hold
POSE_TILT_DEG = 20.0  # palm down and forearm level: the watch face within this of straight up
POSE_SEARCH_S = 30.0  # a pose is looked for in the first and last 30 s of each clip
SLIP_DEG = 10.0  # start and end poses further apart than this about the forearm: the strap may have slipped
BACKSWING_S = 1.0  # the top of the backswing is looked for in the second before contact
TOP_MIN_DPS = 15.0  # a backswing turns back faster than this; slower is noise about zero, not a backswing
PEAK_WINDOW_S = (-0.150, 0.100)  # wrist.metrics.WINDOW_MS
X_AXIS = np.array([1.0, 0.0, 0.0])  # along the forearm (reference/watch.py)
UP = np.array([0.0, 0.0, 1.0])  # the watch's world frame has z vertical (Core Motion's xArbitraryZVertical)
DRIFT_PRIOR_PPM = 50.0  # sync.clocks.fit_clocks' default when the drift is held
PHONE_ROLL_REASON = "no forearm roll from phone sensors: the roll columns need the watch's axes"


class WatchError(ValueError):
    """A watch recording that can't be put on the clip's clock."""


@dataclass
class Pose:
    t0: float  # watch clock, seconds
    t1: float
    rot: Rotation  # the watch's orientation in the middle of the hold
    tilt_deg: float  # how far the face is from straight up

    @property
    def mid(self) -> float:
        return 0.5 * (self.t0 + self.t1)


@dataclass
class Track:
    rec: Recording
    fit: ClockFit
    rots: Rotation | None  # watch axes -> world, at rec.t; None without the watch's own orientation
    orientation: str
    sign: int  # x pronation sign for this wrist and crown setting
    sync: dict[str, Any]
    poses: list[Pose] = field(default_factory=list)
    span_w: tuple[float, float] = (0.0, 0.0)  # the clip on the watch clock


def clock_fit_from_sync(sync: dict[str, Any]) -> ClockFit:
    """The ClockFit behind a sync.run result, rebuilt from its matched pairs (or its motion fallback)."""
    from sync.clocks import _fit_line

    pairs = sync.get("pairs") or []
    if len(pairs) >= 2:
        x = np.array([p["phone_s"] for p in pairs], float)
        y = np.array([p["watch_s"] for p in pairs], float)
        fitted = bool(sync.get("drift_fitted"))
        return _fit_line(x, y, fitted, float(sync.get("drift_ppm") or 0.0), DRIFT_PRIOR_PPM, robust=False)
    # The motion fallback: one offset with its uncertainty, drift held.
    unc = float(sync.get("offset_mid_unc_ms") or 0.0) / 1000.0
    return ClockFit(offset_s=float(sync["offset_s"]), drift_ppm=float(sync.get("drift_ppm") or 0.0), drift_fitted=False,
                    x_mean=float(sync.get("t_mid_s") or 0.0), sxx=0.0, sigma_s=unc, n=1,
                    drift_prior_unc_ppm=DRIFT_PRIOR_PPM)


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """[start, end) index runs where mask is True."""
    d = np.diff(np.r_[0, mask.astype(int), 0])
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def calibration_poses(t: np.ndarray, gyro: np.ndarray, rots: Rotation, t0: float, t1: float,
                      gaps: tuple[tuple[float, float], ...] = ()) -> list[Pose]:
    """Holds between watch times t0 and t1: still for POSE_MIN_S with the face within POSE_TILT_DEG of up.

    gaps: stretches with no samples written (Recording.gaps); the grid there is made up, so it never counts as still.
    """
    sel = (t >= t0) & (t <= t1)
    if not sel.any():
        return []
    idx = np.flatnonzero(sel)
    speed = np.degrees(np.linalg.norm(gyro[idx], axis=1))
    k = max(1, int(round(0.1 / float(np.median(np.diff(t))))))  # 0.1 s running max: one quiet sample is not a hold
    pad = np.pad(speed, (k, k), mode="edge")
    smooth = np.array([pad[i:i + 2 * k + 1].max() for i in range(speed.size)])
    face = rots[idx].apply(UP, inverse=True)  # world up in watch axes: +z when the face points up
    tilt = np.degrees(np.arccos(np.clip(face[:, 2], -1.0, 1.0)))
    poses = []
    made_up = np.zeros(idx.size, bool)
    for g0, g1 in gaps:
        made_up |= (t[idx] > g0) & (t[idx] < g1)
    for a, b in _runs((smooth < STILL_DPS) & (tilt < POSE_TILT_DEG) & ~made_up):
        ta, tb = float(t[idx[a]]), float(t[idx[b - 1]])
        if tb - ta >= POSE_MIN_S:
            m = idx[(a + b) // 2]
            poses.append(Pose(t0=ta, t1=tb, rot=rots[int(m)], tilt_deg=float(np.median(tilt[a:b]))))
    return poses


def twist_about_x_deg(rel: Rotation) -> float:
    """Signed twist (degrees, -180..180] of a rotation about the watch's x axis."""
    q = rel.as_quat()
    ang = 2.0 * np.arctan2(float(q[:3] @ X_AXIS), float(q[3]))
    return float(np.degrees((ang + np.pi) % (2 * np.pi) - np.pi))


def watch_track(clip: str | Path, export: str | Path, geometry: Any, wrist: str, crown: str,
                duration_s: float | None, *, sync_fn: Any = None) -> Track:
    """Load the watch file, fit its clock to the clip's sounds, and find the clip's calibration poses."""
    from reference.watch import pronation_sign
    from wrist.load import load_recording
    from wrist.metrics import choose_orientation

    if sync_fn is None:
        from sync.run import sync_files as sync_fn
    rec = load_recording(export, device="auto")
    try:
        sync = sync_fn(clip, export, geometry=geometry, recording=rec)
    except Exception as exc:  # noqa: BLE001 - SyncFitError and anything the files throw: the clip keeps its sound rows
        raise WatchError(f"watch clock not fitted: {exc}") from exc
    fit = clock_fit_from_sync(sync)
    sign = 1  # a phone's recording gives no roll columns (PHONE_ROLL_REASON), so its sign is never used
    if rec.device == "watch":
        try:
            sign = pronation_sign(wrist, crown)
        except ValueError as exc:
            raise WatchError(f"watch roll sign unknown: {exc}") from exc
    rots: Rotation | None = None
    orientation = "none"
    if rec.quat is not None:
        r, report, _ = choose_orientation(rec)
        if report.get("source") == "phone":  # the device's own orientation (wrist.metrics calls every device "phone")
            rots, orientation = r, "the watch's own orientation"
        else:
            orientation = f"not used: {report.get('why_not_phone', 'it does not match the gyro')}"
    span = (float(fit.to_watch(0.0)), float(fit.to_watch(duration_s if duration_s else rec.t[-1])))
    track = Track(rec=rec, fit=fit, rots=rots, orientation=orientation, sign=sign, sync=sync, span_w=span)
    if rots is not None:
        a, b = span
        gaps = getattr(rec, "gaps", ())
        track.poses = (calibration_poses(rec.t, rec.gyro, rots, a - 5.0, min(b, a + POSE_SEARCH_S), gaps)
                       + calibration_poses(rec.t, rec.gyro, rots, max(a, b - POSE_SEARCH_S), b + 5.0, gaps))
        # A short clip's two search windows overlap: keep each hold once.
        seen: set[tuple[float, float]] = set()
        track.poses = [p for p in track.poses if not ((p.t0, p.t1) in seen or seen.add((p.t0, p.t1)))]
    return track


@dataclass
class Zero:
    rot: Rotation | None
    pose: Pose | None
    slip_deg: float | None
    reasons: list[str]


def roll_zero(track: Track, poses: list[Pose] | None = None) -> Zero:
    """The block's zero: the first pose in the clip's opening seconds, else the last in its closing ones."""
    poses = track.poses if poses is None else poses
    if track.rots is None:
        return Zero(None, None, None, ["watch has no orientation"])
    if not poses:
        return Zero(None, None, None, ["no calibration pose"])
    a, b = track.span_w
    start = [p for p in poses if p.t0 <= a + POSE_SEARCH_S]
    end = [p for p in poses if p.t1 >= b - POSE_SEARCH_S]
    first = start[0] if start else None
    last = end[-1] if end else None
    zero = first or last
    reasons: list[str] = []
    slip = None
    if first is not None and last is not None and last is not first:
        slip = twist_about_x_deg(first.rot.inv() * last.rot)
        if abs(slip) > SLIP_DEG:
            reasons.append(f"strap may have slipped: the calibration poses differ by {abs(slip):.0f} deg")
    if zero is None:
        return Zero(None, None, None, ["no calibration pose"])
    if first is None or last is None:
        reasons.append("only one calibration pose")
    return Zero(zero.rot, zero, slip, reasons)


def _interp(t: np.ndarray, v: np.ndarray, at: float) -> float:
    return float(np.interp(at, t, v))


def backswing_top(t: np.ndarray, yaw_rate: np.ndarray, t_contact_w: float) -> float | None:
    """The top of the backswing: where the turn about the vertical changed from backwards to forwards.

    Forwards is the way the forearm turns at contact. The top is the first zero crossing after the last
    moment within BACKSWING_S before contact that the forearm turned backwards faster than TOP_MIN_DPS,
    so sensor noise around zero (an arm held still, or rounding) never counts as a backswing. None when
    there was no such backswing.
    """
    sel = (t >= t_contact_w - BACKSWING_S) & (t <= t_contact_w)
    idx = np.flatnonzero(sel)
    if idx.size < 3:
        return None
    forward = float(np.sign(np.interp(t_contact_w, t, yaw_rate)))
    if forward == 0.0:
        return None
    y = forward * yaw_rate[idx]  # + = turning forwards
    back = np.flatnonzero(y <= -TOP_MIN_DPS)
    if back.size == 0:
        return None
    k = int(back[-1])
    ahead = np.flatnonzero(y[k:] >= 0.0)  # an exact 0 counts as the crossing
    if ahead.size == 0:
        return None
    i0, i1 = idx[k + int(ahead[0]) - 1], idx[k + int(ahead[0])]
    y0, y1 = yaw_rate[i0], yaw_rate[i1]
    return float(t[i0] + (t[i1] - t[i0]) * (y0 / (y0 - y1)))  # where the line between the two samples crosses zero


def sync_unc_s(track: Track, phone_t: float) -> float:
    """How far the clock mapping could be off at phone_t.

    From matched knocks: the fitted line's uncertainty plus the knocks' scatter about it
    (sync.interp.time_unc_s). The motion fallback has no scatter of its own, only its offset's
    uncertainty (growing with the drift prior away from the middle), so that is used alone.
    """
    from sync.interp import time_unc_s

    if track.sync.get("pairs"):
        return float(time_unc_s(track.fit, phone_t)[0])
    return float(track.fit.line_unc_s(phone_t))


def sound_delay_s(track: Track) -> float:
    """The racket sound's travel time to the phone that the watch's clock was fitted with (sync.run's
    sound_delay_ms, 0 when it has none). sync.run matches the watch's knocks to the heard sounds less this
    delay, so the fitted clock line maps the moment of contact, not the moment the phone heard it."""
    v = track.sync.get("sound_delay_ms")
    if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v):
        return float(v) / 1000.0
    return 0.0


def watch_numbers(track: Track, t_contact_s: float, zero: Zero) -> tuple[dict[str, Any], list[str]]:
    """The watch columns for one hit, and the reasons any of them is empty.

    t_contact_s: the hit table's contact time, when the racket's sound reached the phone. The watch is read at
    the moment of contact, t_contact_s less the sound delay the clock was fitted with (measure/timing.py)."""
    rec = track.rec
    t_hit = float(t_contact_s) - sound_delay_s(track)
    tw = float(track.fit.to_watch(t_hit))
    out: dict[str, Any] = {}
    reasons: list[str] = []
    lo, hi = tw + PEAK_WINDOW_S[0], tw + PEAK_WINDOW_S[1]
    if lo < rec.t[0] or hi > rec.t[-1]:
        return out, ["contact outside the watch recording"]
    gap = rec.gap_overlapping(tw - BACKSWING_S, hi) if hasattr(rec, "gap_overlapping") else None
    if gap is not None:  # every sample the columns read must be a real one
        return out, [f"contact in a gap in the watch recording: no samples from {gap[0]:.2f} to {gap[1]:.2f} s on its clock"]
    roll_axes = getattr(rec, "device", "watch") == "watch"
    out["sync_unc_ms"] = round(1000.0 * sync_unc_s(track, t_hit), 3)
    if roll_axes:
        gx = np.degrees(rec.gyro[:, 0])
        out["roll_rate_dps"] = round(track.sign * _interp(rec.t, gx, tw), 2)
    else:
        reasons.append(PHONE_ROLL_REASON)
    win = (rec.t >= lo) & (rec.t <= hi)
    out["peak_rot_dps"] = round(float(np.degrees(np.linalg.norm(rec.gyro[win], axis=1)).max()), 1)
    if track.rots is None:
        reasons.append("watch has no orientation")
        return out, reasons
    # Orientation at contact: the nearest samples, slerped.
    from scipy.spatial.transform import Slerp

    i = int(np.clip(np.searchsorted(rec.t, tw), 1, rec.t.size - 1))
    pair = Slerp(rec.t[i - 1:i + 1], track.rots[i - 1:i + 1])
    r_contact = pair([tw])[0]
    if roll_axes:
        if zero.rot is not None:
            out["forearm_roll_deg"] = round(track.sign * twist_about_x_deg(zero.rot.inv() * r_contact), 2)
        reasons += zero.reasons
    # The turn about the vertical, in the world frame: rots applied to the body rates.
    yaw_rate = np.degrees(track.rots.apply(rec.gyro)[:, 2])
    top = backswing_top(rec.t, yaw_rate, tw)
    if top is None:
        reasons.append("no backswing top in the second before contact")
    else:
        sel = (rec.t >= top) & (rec.t <= tw)
        ts = np.r_[top, rec.t[sel], tw]
        ys = np.interp(ts, rec.t, yaw_rate)
        out["heading_change_deg"] = round(float(np.trapezoid(ys, ts)), 2)
    return out, reasons
