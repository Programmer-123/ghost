"""Shape features at the phase marks, each with a frame-rate band.

Every feature is an angle or a ratio, so it does not depend on the camera's
distance or the player's size. Speeds and timings are deliberately absent.

The band: at a real frame rate F, a phase mark can be off by up to one frame
(1/F seconds), so a feature that changes at r per second near that phase is
uncertain by about r/F. The rates r come from a 120 fps reference swing
(sensitivity.json, made by proshape.sensitivity). Below 120 fps the band is the
worst error measured when that swing was resampled to the frame rate and sent
through the low-rate path (smooth curve, marks, features); with an older
calibration made without the curve, the larger of the two is used. A feature is
shape-safe at a phase when its band is at most 5 degrees (angles) or 0.05
(ratios). Features read from the hand landmarks also need at least 100 real
frames per second, because the hand blurs at broadcast frame rates.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from proshape import PHASES
from proshape.joints import (L_AN, L_HIP, L_KN, L_SH, R_AN, R_EL, R_HIP, R_IDX, R_KN,
                             R_SH, R_WR, body_axes, hip_mid, leg_length, shoulder_mid,
                             torso_length)

SENSITIVITY_PATH = Path(__file__).with_name("sensitivity.json")
THRESHOLD = {"deg": 5.0, "ratio": 0.05}
HAND_MIN_FPS = 100.0

FEATURES = {
    "elbow_deg": dict(kind="deg", depth=False, hand=False,
                      label="Racket elbow angle", note="180 is a straight arm"),
    "wrist_hand_deg": dict(kind="deg", depth=False, hand=True,
                           label="Forearm to hand angle", note="from the index-finger landmark"),
    "x_factor_deg": dict(kind="deg", depth=True, hand=False,
                         label="Shoulders turned past hips", note="positive = shoulders coiled further back than hips"),
    "trunk_fwd_lean_deg": dict(kind="deg", depth=True, hand=False,
                               label="Trunk forward lean", note="needs a roughly level camera"),
    "shoulder_tilt_deg": dict(kind="deg", depth=False, hand=False,
                              label="Shoulder tilt", note="positive = racket shoulder lower"),
    "knee_racket_deg": dict(kind="deg", depth=False, hand=False,
                            label="Racket-side knee angle", note="180 is a straight leg"),
    "knee_other_deg": dict(kind="deg", depth=False, hand=False,
                           label="Other knee angle", note="180 is a straight leg"),
    "stance_width_ratio": dict(kind="ratio", depth=False, hand=False,
                               label="Stance width", note="ankle gap / leg length"),
    "hand_height_ratio": dict(kind="ratio", depth=False, hand=False,
                              label="Hand height", note="racket wrist above shoulder centre, in torso lengths"),
    "arm_reach_ratio": dict(kind="ratio", depth=False, hand=False,
                            label="Arm reach", note="shoulder-to-wrist / arm length; 1 is fully straight"),
    "hand_ahead_ratio": dict(kind="ratio", depth=True, hand=False,
                             label="Hand ahead of hips", note="along the way the hips face, in torso lengths"),
}


def _angle(a, b, c):
    u, v = a - b, c - b
    cos = np.sum(u * v, -1) / (np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1) + 1e-12)
    return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))


def _dot(a, b):
    return np.sum(a * b, axis=-1)


def series(P: np.ndarray) -> dict[str, np.ndarray]:
    """Every feature for every frame of P, shape (n, 33, 3), GL axes, right-handed."""
    right, up, fwd = body_axes(P)
    hip, sh = hip_mid(P), shoulder_mid(P)
    T = torso_length(P)
    trunk = sh - hip
    sh_line = P[:, R_SH] - P[:, L_SH]
    flat = sh_line * np.array([1.0, 0.0, 1.0])
    with np.errstate(invalid="ignore", divide="ignore"):
        flat = flat / np.linalg.norm(flat, axis=-1, keepdims=True)
        twist = np.degrees(np.arctan2(_dot(np.cross(right, flat), up), _dot(right, flat)))
        tilt = np.degrees(np.arcsin(np.clip(-sh_line[:, 1] / np.linalg.norm(sh_line, axis=-1), -1, 1)))
        reach = (np.linalg.norm(P[:, R_WR] - P[:, R_SH], axis=-1)
                 / (np.linalg.norm(P[:, R_EL] - P[:, R_SH], axis=-1)
                    + np.linalg.norm(P[:, R_WR] - P[:, R_EL], axis=-1)))
    return {
        "elbow_deg": _angle(P[:, R_SH], P[:, R_EL], P[:, R_WR]),
        "wrist_hand_deg": _angle(P[:, R_EL], P[:, R_WR], P[:, R_IDX]),
        "x_factor_deg": -twist,
        "trunk_fwd_lean_deg": np.degrees(np.arctan2(_dot(trunk, fwd), _dot(trunk, up))),
        "shoulder_tilt_deg": tilt,
        "knee_racket_deg": _angle(P[:, R_HIP], P[:, R_KN], P[:, R_AN]),
        "knee_other_deg": _angle(P[:, L_HIP], P[:, L_KN], P[:, L_AN]),
        "stance_width_ratio": np.linalg.norm(P[:, R_AN] - P[:, L_AN], axis=-1) / leg_length(P),
        "hand_height_ratio": (P[:, R_WR, 1] - sh[:, 1]) / T,
        "arm_reach_ratio": reach,
        "hand_ahead_ratio": _dot(P[:, R_WR] - hip, fwd) / T,
    }


def at_phases(P: np.ndarray, frames: dict[str, int]) -> dict[str, dict[str, float]]:
    s = series(P)
    return {phase: {name: float(s[name][i]) for name in FEATURES} for phase, i in frames.items()}


def load_sensitivity(path: str | Path = SENSITIVITY_PATH) -> dict:
    return json.loads(Path(path).read_text())


CHECKED_MIN_FPS = 25.0   # below the lowest resampled rate, nothing is called shape-safe
BAND_ONLY_FPS = 120.0    # at or above the reference rate, the rate-based band is used alone


def _rates_from(table: dict, fps_real: float) -> list[str] | None:
    """Tested rates from the nearest one at or below fps_real upwards. A clip is never
    given a smaller error than a faster tested rate showed: one swing can be lucky at
    one frame rate (a phase mark that flips between two near-equal extremes at some
    offsets and not others), so the worst over the faster rates is kept as well."""
    tested = sorted(float(k) for k in table)
    below = [r for r in tested if r <= fps_real]
    if fps_real < CHECKED_MIN_FPS or not below:
        return None
    return [f"{r:g}" for r in tested if r >= below[-1]]


def empirical_error(feature: str, phase: str, fps_real: float, sens: dict) -> float:
    """Worst error seen when the reference swing was resampled to the nearest tested
    frame rate at or below fps_real, or to any faster tested rate (sensitivity.py
    --check). 0 at or above 120 fps."""
    if fps_real >= BAND_ONLY_FPS:
        return 0.0
    checked = sens.get("checked", {})
    keys = _rates_from(checked, fps_real)
    if keys is None:
        return float("inf")
    errs = [checked[k].get(phase, {}).get(feature) for k in keys]
    return float("inf") if any(e is None for e in errs) else float(max(errs))


def band(feature: str, phase: str, fps_real: float, sens: dict) -> float:
    """Uncertainty from frame rate: the larger of rate x one frame and the measured
    resampling error at this frame rate."""
    rate = sens["rates"].get(phase, {}).get(feature)
    if rate is None or not np.isfinite(rate) or fps_real <= 0:
        return float("inf")
    measured = empirical_error(feature, phase, fps_real, sens)
    if sens.get("dense") and fps_real < BAND_ONLY_FPS:
        return measured   # marks can fall between real frames, so the one-frame model no longer applies
    return max(float(rate) / float(fps_real), measured)


def timing_stats(feature: str, phase: str, fps_real: float, sens: dict) -> tuple[float, float] | None:
    """(bias, sd) of the frame-timing error: the largest bias and spread at the nearest tested
    rate at or below fps_real or any faster tested rate. (0, 0) at or above 120 fps, None
    below the tested range or without a calibration."""
    if fps_real >= BAND_ONLY_FPS:
        return 0.0, 0.0
    stats = sens.get("stats", {})
    keys = _rates_from(stats, fps_real)
    if keys is None:
        return None
    vals = [stats[k].get(phase, {}).get(feature) or {} for k in keys]
    if any(v.get("bias") is None or v.get("sd") is None for v in vals):
        return None
    worst = max(vals, key=lambda v: abs(v["bias"]))
    return float(worst["bias"]), float(max(v["sd"] for v in vals))


def is_safe(feature: str, phase: str, fps_real: float, sens: dict) -> bool:
    spec = FEATURES[feature]
    if spec["hand"] and fps_real < HAND_MIN_FPS:
        return False
    return band(feature, phase, fps_real, sens) <= THRESHOLD[spec["kind"]]


def safe_fps(feature: str, phase: str, sens: dict) -> float | None:
    """Lowest tested real frame rate at which this feature is shape-safe at this phase."""
    for fps in sorted({float(k) for k in sens.get("checked", {})} | {BAND_ONLY_FPS, 240.0}):
        if is_safe(feature, phase, fps, sens):
            return fps
    return None


def measure(P: np.ndarray, frames: dict[str, int], fps_real: float, sens: dict) -> dict:
    """Features at each phase with band and shape-safe flag."""
    values = at_phases(P, frames)
    out = {}
    for phase in PHASES:
        out[phase] = {}
        for name in FEATURES:
            value = values[phase][name]
            b = band(name, phase, fps_real, sens)
            out[phase][name] = {
                "value": value if np.isfinite(value) else None,
                "band": b if np.isfinite(b) else None,
                "safe": bool(np.isfinite(value) and is_safe(name, phase, fps_real, sens)),
            }
    return out
