"""Joint indices, mirroring and the body frame shared by every proshape module.

Coordinates inside proshape are "GL": x to the camera's right, y up, z toward the
camera, in metres, hip-centred. MediaPipe world landmarks are x right, y down,
z away from the camera, so to_gl() flips y and z. Left-handers are mirrored into
right-handers once, at load time, so every later step assumes the racket hand is
the right hand.
"""

from __future__ import annotations

import numpy as np

NOSE, L_EAR, R_EAR = 0, 7, 8
L_SH, R_SH, L_EL, R_EL, L_WR, R_WR = 11, 12, 13, 14, 15, 16
L_IDX, R_IDX = 19, 20
L_HIP, R_HIP, L_KN, R_KN, L_AN, R_AN = 23, 24, 25, 26, 27, 28

MIRROR = np.arange(33)
for _a, _b in [(1, 4), (2, 5), (3, 6), (7, 8), (9, 10)] + [(i, i + 1) for i in range(11, 33, 2)]:
    MIRROR[_a], MIRROR[_b] = _b, _a

UP = np.array([0.0, 1.0, 0.0])

BONES = (
    (L_SH, R_SH), (L_HIP, R_HIP), (L_SH, L_HIP), (R_SH, R_HIP),
    (L_SH, L_EL), (L_EL, L_WR), (R_SH, R_EL), (R_EL, R_WR), (R_WR, R_IDX), (L_WR, L_IDX),
    (L_HIP, L_KN), (L_KN, L_AN), (R_HIP, R_KN), (R_KN, R_AN),
)


def to_gl(world: np.ndarray) -> np.ndarray:
    """MediaPipe world axes (x right, y down, z away) to GL axes (x right, y up, z toward)."""
    out = np.array(world, dtype=float, copy=True)
    out[..., 1:] *= -1
    return out


def from_gl(points: np.ndarray) -> np.ndarray:
    """Inverse of to_gl (the flip is its own inverse)."""
    return to_gl(points)


def mirror(points: np.ndarray) -> np.ndarray:
    """Mirror left to right: swap left and right joints and flip x."""
    out = np.array(points, dtype=float, copy=True)[..., MIRROR, :]
    out[..., 0] *= -1
    return out


def as_righty(points: np.ndarray, hand: str) -> np.ndarray:
    if hand == "R":
        return np.array(points, dtype=float, copy=True)
    if hand == "L":
        return mirror(points)
    raise ValueError("hand must be 'R' or 'L'")


def hip_mid(P: np.ndarray) -> np.ndarray:
    return (P[..., L_HIP, :] + P[..., R_HIP, :]) / 2


def shoulder_mid(P: np.ndarray) -> np.ndarray:
    return (P[..., L_SH, :] + P[..., R_SH, :]) / 2


def _unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 1e-9, v / n, np.nan)


def body_axes(P: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-frame right, up and forward unit vectors for P of shape (n, 33, 3) in GL axes.

    right is the hip line (left hip to right hip) laid flat; forward = up x right,
    which points the way the player faces. Anatomical left and right come from
    the pose model, so this works from behind, from the side or from the front.
    """
    right = P[:, R_HIP] - P[:, L_HIP]
    right = right * np.array([1.0, 0.0, 1.0])
    right = _unit(right)
    up = np.broadcast_to(UP, right.shape)
    fwd = _unit(np.cross(up, right))
    return right, up, fwd


def torso_length(P: np.ndarray) -> float:
    """Median hip-centre to shoulder-centre distance over the frames (metres)."""
    lengths = np.linalg.norm(shoulder_mid(P) - hip_mid(P), axis=-1)
    finite = lengths[np.isfinite(lengths)]
    if not len(finite) or np.median(finite) <= 0:
        raise ValueError("Cannot measure torso length: shoulders or hips never tracked")
    return float(np.median(finite))


def leg_length(P: np.ndarray) -> float:
    parts = []
    for hip, knee, ankle in ((L_HIP, L_KN, L_AN), (R_HIP, R_KN, R_AN)):
        parts.append(np.linalg.norm(P[:, hip] - P[:, knee], axis=-1)
                     + np.linalg.norm(P[:, knee] - P[:, ankle], axis=-1))
    lengths = np.concatenate(parts)
    finite = lengths[np.isfinite(lengths)]
    if not len(finite):
        return float("nan")
    return float(np.median(finite))


def normalise(P: np.ndarray, i: int) -> np.ndarray:
    """Frame i in body coordinates (right, up, forward), hip-centred, in torso lengths."""
    right, up, fwd = body_axes(P[i:i + 1])
    R = np.stack([right[0], up[0], fwd[0]])
    return (P[i] - hip_mid(P[i])) @ R.T / torso_length(P)


def place(pose_body: np.ndarray, P: np.ndarray, i: int) -> np.ndarray:
    """Put a body-coordinate pose onto frame i of P: same hips, facing and torso length."""
    right, up, fwd = body_axes(P[i:i + 1])
    R = np.stack([right[0], up[0], fwd[0]])
    return hip_mid(P[i]) + (np.asarray(pose_body) * torso_length(P)) @ R


def facing_consistency(P: np.ndarray) -> float:
    """Median cosine between where the face points and the body frame's forward.

    Near +1 when the pose model's left/right labels and depth agree. Negative when
    they disagree, which happens when the model loses track of which way a player
    seen from behind is facing. Such a body frame is mirrored, so its turn and lean
    signs cannot be trusted.
    """
    _, _, fwd = body_axes(P)
    ear = (P[:, L_EAR] + P[:, R_EAR]) / 2
    face = (P[:, NOSE] - ear) * np.array([1.0, 0.0, 1.0])
    with np.errstate(invalid="ignore", divide="ignore"):
        cos = np.sum(face * fwd, axis=1) / np.linalg.norm(face, axis=1)
    return float(np.nanmedian(cos)) if np.isfinite(cos).any() else float("nan")
