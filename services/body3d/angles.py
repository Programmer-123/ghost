"""The body numbers, worked out two ways from the same moment.

`solid` uses the body's 3D points, so it doesn't depend on where the camera stands. `flat` is what app/swing/measure.ts
does: the angle as it looks in the picture, read only when both body parts lie close to the picture's plane.

Points are arrays (..., 12, 3) in the order of J. World axes: y is up. Camera axes: x right, y down, z away.
"""

from __future__ import annotations

import numpy as np

J = ("l_shoulder", "r_shoulder", "l_elbow", "r_elbow", "l_wrist", "r_wrist", "l_hip", "r_hip", "l_knee", "r_knee", "l_ankle", "r_ankle")
I = {n: i for i, n in enumerate(J)}
#: The same points in other layouts.
MEDIAPIPE = [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]
COCO = [5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
#: A body part whose depth is more than this share of its length isn't read flat (app/swing/measure.ts OUT_OF_PLANE).
OUT_OF_PLANE = 0.5


def between(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Angle between two directions, degrees."""
    c = (a * b).sum(-1) / np.maximum(np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1), 1e-9)
    return np.degrees(np.arccos(np.clip(c, -1, 1)))


def parts(p: np.ndarray, side: str) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """The two directions each joint angle joins, for one side of the body."""
    at = lambda n: p[..., I[f"{side}_{n}"], :]
    return {
        "knee": (at("knee") - at("hip"), at("ankle") - at("knee")),
        "elbow": (at("elbow") - at("shoulder"), at("wrist") - at("elbow")),
        "arm_away": (at("elbow") - at("shoulder"), at("hip") - at("shoulder")),
    }


def joint_angles(p: np.ndarray, side: str) -> dict[str, np.ndarray]:
    """Knee bend and elbow bend (0 is straight) and the upper arm's angle from the side of the body, degrees."""
    return {k: between(a, b) for k, (a, b) in parts(p, side).items()}


def in_plane(cam: np.ndarray, side: str, most: float = OUT_OF_PLANE) -> dict[str, np.ndarray]:
    """Whether both parts of each angle lie close enough to the picture's plane, from camera-axes depth."""
    ok = lambda d: np.abs(d[..., 2]) <= most * np.maximum(np.linalg.norm(d, axis=-1), 1e-9)
    return {k: ok(a) & ok(b) for k, (a, b) in parts(cam, side).items()}


def trunk(p: np.ndarray) -> np.ndarray:
    mid = lambda n: (p[..., I[f"l_{n}"], :] + p[..., I[f"r_{n}"], :]) / 2
    return mid("shoulder") - mid("hip")


def lean(p: np.ndarray, forward: np.ndarray, up: np.ndarray) -> np.ndarray:
    """How far the trunk tips along `forward` (a level direction), degrees, forward positive."""
    t = trunk(p)
    return np.degrees(np.arctan2((t * forward).sum(-1), (t * up).sum(-1)))


def tilt(p: np.ndarray, up: np.ndarray) -> np.ndarray:
    """The trunk's angle from upright in any direction, degrees."""
    t = trunk(p)
    return between(t, np.broadcast_to(up, t.shape))


def separation(p: np.ndarray, up: np.ndarray) -> np.ndarray:
    """Shoulder line turned against the hip line, seen from above, degrees (signed)."""
    flat = lambda d: d - (d * up).sum(-1, keepdims=True) * up
    s = flat(p[..., I["l_shoulder"], :] - p[..., I["r_shoulder"], :])
    h = flat(p[..., I["l_hip"], :] - p[..., I["r_hip"], :])
    return np.degrees(np.arctan2((np.cross(h, s) * up).sum(-1), (h * s).sum(-1)))
