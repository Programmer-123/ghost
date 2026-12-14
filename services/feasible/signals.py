"""Joint signals of one swing: the repo's hinge angles, one fixed filter, angular speed and acceleration. Owner: aryan.

Every angle comes from physics/metrics.py (joint_angle, elbow_angle, wrist_angle, shoulder_yaw) on the skeleton
array of physics/skeleton.py. The front leg is the one opposite the hitting hand. The shoulder turn is signed by
the hitting hand, so a left-hander's mirror reads exactly like the right-hander. Frames must be evenly spaced: a
session's swing file is cut to its full-rate run first (io.py). The filter is a Savitzky-Golay fit (FILTER_MS,
FILTER_ORDER in core.py), which also gives the first and second derivatives. Peaks are read inside WINDOW_MS
around contact, after filtering the whole run, so the window's edges are filtered with real neighbours.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import savgol_filter

from feasible import dynamics
from feasible.core import (BODY_MASS_KG, CHAIN, FILTER_MS, FILTER_ORDER, GAP_FRAMES, JOINTS, WINDOW_MS,
                           FeasibleError, Signals)
from physics.metrics import elbow_angle, joint_angle, shoulder_yaw, wrist_angle
from physics.skeleton import (ARM, L_ANKLE, L_HIP, L_KNEE, L_SH, R_ANKLE, R_HIP, R_KNEE, R_SH, bone_lengths, mid,
                              up_vector)

FRONT = {"R": dict(sh=L_SH, hip=L_HIP, knee=L_KNEE, ankle=L_ANKLE),
         "L": dict(sh=R_SH, hip=R_HIP, knee=R_KNEE, ankle=R_ANKLE)}
HIP = {"R": R_HIP, "L": L_HIP}


def hand_sign(hand: str) -> float:
    if hand not in ("R", "L"):
        raise FeasibleError(f"hand must be 'R' or 'L', got {hand!r}")
    return 1.0 if hand == "R" else -1.0


def joint_angles(P: np.ndarray, hand: str, contact: int) -> dict[str, np.ndarray]:
    """joint -> (frames,) angle in degrees, NaN where a point is missing. P: (frames, 35, 3) from to_array."""
    s = hand_sign(hand)
    f, a = FRONT[hand], ARM[hand]
    up = up_vector(P)
    hips, shoulders = mid(P, L_HIP, R_HIP), mid(P, L_SH, R_SH)
    yaw = shoulder_yaw(P, up)
    turn = s * (yaw - yaw[contact]) if np.isfinite(yaw[contact]) else np.full(len(P), np.nan)
    return {
        "knee": joint_angle(P[:, f["hip"]], P[:, f["knee"]], P[:, f["ankle"]]),
        "hip": joint_angle(P[:, f["sh"]], P[:, f["hip"]], P[:, f["knee"]]),
        "trunk": joint_angle(hips + up, hips, shoulders),
        "shoulder_turn": turn,
        "shoulder": joint_angle(P[:, HIP[hand]], P[:, a["sh"]], P[:, a["el"]]),
        "elbow": elbow_angle(P, hand),
        "wrist": wrist_angle(P, hand),
    }


def fill_gaps(x: np.ndarray, max_gap: int = GAP_FRAMES) -> np.ndarray | None:
    """x with runs of at most max_gap missing frames filled by straight lines; None if a longer run (or an end)
    is missing, or fewer than half the frames exist."""
    ok = np.isfinite(x)
    if ok.all():
        return x
    if ok.sum() < max(2, len(x) // 2) or not ok[0] or not ok[-1]:
        return None
    bad = np.flatnonzero(~ok)
    runs = np.split(bad, np.flatnonzero(np.diff(bad) > 1) + 1)
    if max(len(r) for r in runs) > max_gap:
        return None
    idx = np.arange(len(x))
    return np.interp(idx, idx[ok], x[ok])


def window_frames(fps: float, length_ms: float = FILTER_MS, order: int = FILTER_ORDER) -> int:
    """The filter's window in frames: odd, covering at least length_ms, and longer than the order."""
    w = int(np.ceil(length_ms / 1000.0 * fps))
    w += 1 - w % 2
    return max(w, order + 2 + (order + 1) % 2)


def smooth(x: np.ndarray, fps: float, length_ms: float = FILTER_MS) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(angle, rate per second, rate of the rate) from one Savitzky-Golay fit."""
    w = window_frames(fps, length_ms)
    if len(x) < w:
        raise FeasibleError(f"a swing needs at least {w} evenly spaced frames for the {length_ms:g} ms filter, "
                            f"this one has {len(x)}")
    d = 1.0 / fps
    return (savgol_filter(x, w, FILTER_ORDER, deriv=0, delta=d, mode="interp"),
            savgol_filter(x, w, FILTER_ORDER, deriv=1, delta=d, mode="interp"),
            savgol_filter(x, w, FILTER_ORDER, deriv=2, delta=d, mode="interp"))


def window(n: int, fps: float, contact: int, before_after_ms: tuple[float, float] = WINDOW_MS) -> slice:
    lo = max(0, contact - int(np.floor(before_after_ms[0] * fps / 1000.0 + 1e-9)))
    hi = min(n, contact + int(np.floor(before_after_ms[1] * fps / 1000.0 + 1e-9)) + 1)
    return slice(lo, hi)


def swing_signals(P: np.ndarray, fps: float, contact: int, hand: str, mass_kg: float = BODY_MASS_KG,
                  length_ms: float = FILTER_MS, power: bool = True) -> Signals:
    """The joint signals of one swing inside the analysis window. P: (frames, 35, 3), evenly spaced at fps."""
    if not (np.isfinite(fps) and fps > 0):
        raise FeasibleError(f"fps must be a positive number, got {fps}")
    if not 0 <= contact < len(P):
        raise FeasibleError(f"the contact frame {contact} is outside the swing (0 to {len(P) - 1})")
    raw = joint_angles(P, hand, contact)
    win = window(len(P), fps, contact)
    t = (np.arange(len(P))[win] - contact) / fps
    angle: dict[str, object] = {}
    speed: dict[str, object] = {}
    accel: dict[str, object] = {}
    peak_time: dict[str, float] = {}
    for j in JOINTS:
        x = fill_gaps(raw[j])
        if x is None:
            angle[j] = speed[j] = accel[j] = None
            continue
        a, v, acc = smooth(x, fps, length_ms)
        angle[j], speed[j], accel[j] = a[win], v[win], acc[win]
        peak_time[j] = float(t[int(np.argmax(np.abs(v[win])))])
    pw: dict[str, object] = {j: None for j in CHAIN}
    if power and all(angle[j] is not None for j in CHAIN):
        seg = dynamics.segments(P, hand, mass_kg)
        pw = dynamics.joint_powers(seg, {j: angle[j] for j in CHAIN}, {j: speed[j] for j in CHAIN},
                                   {j: accel[j] for j in CHAIN})
    return Signals(angle=angle, speed=speed, accel=accel, power=pw, fps=float(fps), hand=hand,
                   bones=bone_lengths(P, hand), peak_time=peak_time, win=(win.start, win.stop))


__all__ = ["FRONT", "fill_gaps", "hand_sign", "joint_angles", "smooth", "swing_signals", "window", "window_frames"]
