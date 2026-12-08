"""The numbers read off a pose: small pure functions of joints and velocities. Owner: aryan.

P is joints (..., 12, 3) and V velocities (..., 12, 3), in the order of config.SOLVED, in the swing file's frame
(hip-centred, y up, z the camera's depth). Every function works on a stack of poses at once, which is how
fusion/core.py takes the numerical Jacobian the delta method needs.

    elbow_angle_deg          the inside angle at the racket elbow; 180 is a straight arm
    shoulder_past_hip_deg    how far the shoulder line is turned past the hip line about the vertical, in the
                             direction of the forward swing (anticlockwise seen from above for a right-hander)
    wrist_speed_mps          the racket wrist's speed, in the hip-centred frame
    wrist_height_m           the racket wrist's height above the hip centre
    forearm_direction        the unit vector from the racket elbow to the racket wrist
    forearm_cross_rate_dps   how fast that direction is turning: the forearm's turn rate across its own axis
    roll_rate_dps            the forearm's turn rate about its own axis between two rotations; pronation is +

These follow the hit table's definitions (measure/body.py, physics/metrics.py) but are written here so that the
estimator never calls the measuring code.
"""

from __future__ import annotations

import numpy as np

from fusion import so3
from fusion.config import ARM, L_HIP, L_SH, R_HIP, R_SH, SLOT, pronation_sign

SCALARS = ("elbow_angle_deg", "shoulder_past_hip_deg", "wrist_speed_mps", "wrist_height_m", "forearm_dir_x",
           "forearm_dir_y", "forearm_dir_z", "forearm_cross_rate_dps")
UNITS = {"elbow_angle_deg": "deg", "shoulder_past_hip_deg": "deg", "wrist_speed_mps": "m/s", "wrist_height_m": "m",
         "forearm_direction": "unit vector (sd in deg)", "forearm_cross_rate_dps": "deg/s",
         "forearm_roll_rate_dps": "deg/s"}


def _arm(P: np.ndarray, hand: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    a = ARM[hand]
    return P[..., SLOT[a["sh"]], :], P[..., SLOT[a["el"]], :], P[..., SLOT[a["wr"]], :]


def elbow_angle_deg(P: np.ndarray, hand: str) -> np.ndarray:
    sh, el, wr = _arm(P, hand)
    a, b = sh - el, wr - el
    cos = np.sum(a * b, axis=-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1))
    return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))


def _heading(d: np.ndarray) -> np.ndarray:
    """The turn about the vertical (rad) that takes the +x axis onto the line d, seen from above."""
    return np.arctan2(-d[..., 2], d[..., 0])


def shoulder_past_hip_deg(P: np.ndarray, hand: str) -> np.ndarray:
    shoulders = P[..., SLOT[R_SH], :] - P[..., SLOT[L_SH], :]
    hips = P[..., SLOT[R_HIP], :] - P[..., SLOT[L_HIP], :]
    turn = _heading(shoulders) - _heading(hips)
    turn = (turn + np.pi) % (2.0 * np.pi) - np.pi
    return np.degrees(turn) * (1.0 if hand == "R" else -1.0)


def wrist_speed_mps(V: np.ndarray, hand: str) -> np.ndarray:
    return np.linalg.norm(V[..., SLOT[ARM[hand]["wr"]], :], axis=-1)


def wrist_height_m(P: np.ndarray, hand: str) -> np.ndarray:
    centre = 0.5 * (P[..., SLOT[L_HIP], 1] + P[..., SLOT[R_HIP], 1])
    return P[..., SLOT[ARM[hand]["wr"]], 1] - centre


def forearm_direction(P: np.ndarray, hand: str) -> np.ndarray:
    _, el, wr = _arm(P, hand)
    d = wr - el
    return d / np.linalg.norm(d, axis=-1, keepdims=True)


def forearm_cross_rate_dps(P: np.ndarray, V: np.ndarray, hand: str) -> np.ndarray:
    a = ARM[hand]
    d = P[..., SLOT[a["wr"]], :] - P[..., SLOT[a["el"]], :]
    dv = V[..., SLOT[a["wr"]], :] - V[..., SLOT[a["el"]], :]
    n = np.linalg.norm(d, axis=-1, keepdims=True)
    u = d / n
    return np.degrees(np.linalg.norm(dv - np.sum(dv * u, axis=-1, keepdims=True) * u, axis=-1) / n[..., 0])


def roll_rate_dps(Ra: np.ndarray, Rb: np.ndarray, dt: float | np.ndarray, hand: str) -> np.ndarray:
    """The mean turn rate about the forearm's own axis between rotations Ra and Rb a time dt apart; pronation +."""
    turn = so3.log(np.swapaxes(Ra, -1, -2) @ Rb)
    return np.degrees(turn[..., 0]) / dt * pronation_sign(hand)


def scalars(P: np.ndarray, V: np.ndarray, hand: str) -> np.ndarray:
    """Every read-off that needs joints and velocities only, stacked on the last axis in the order of SCALARS."""
    u = forearm_direction(P, hand)
    return np.stack([elbow_angle_deg(P, hand), shoulder_past_hip_deg(P, hand), wrist_speed_mps(V, hand),
                     wrist_height_m(P, hand), u[..., 0], u[..., 1], u[..., 2],
                     forearm_cross_rate_dps(P, V, hand)], axis=-1)


__all__ = ["SCALARS", "UNITS", "elbow_angle_deg", "forearm_cross_rate_dps", "forearm_direction", "roll_rate_dps",
           "scalars", "shoulder_past_hip_deg", "wrist_height_m", "wrist_speed_mps"]
