"""Whether the body hides a point from a camera: sight lines against capsules. Owner: aryan.

The body is a handful of capsules (body.CAPSULES): torso, head, arms and legs. A point is hidden
from a camera when the straight line from the lens to the point passes through one of them. It is
a simple model on purpose: it answers "is the hand behind the player from here", not more.
"""

from __future__ import annotations

import numpy as np

from twoview.body import CAPSULES, capsules
from twoview.camera import Camera

SIGHT_STOP_M = 0.03  # the sight line stops this far short of the point, so a point on a limb is not self-hidden


def segment_distance(p1: np.ndarray, q1: np.ndarray, p2: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Shortest distance between segments p1-q1 and p2-q2 (arrays of shape (..., 3), broadcast together)."""
    d1, d2, r = q1 - p1, q2 - p2, p1 - p2
    a = np.maximum(np.sum(d1 * d1, -1), 1e-12)
    e = np.maximum(np.sum(d2 * d2, -1), 1e-12)
    b, c, f = np.sum(d1 * d2, -1), np.sum(d1 * r, -1), np.sum(d2 * r, -1)
    den = a * e - b * b
    s = np.where(den > 1e-12, np.clip((b * f - c * e) / np.maximum(den, 1e-12), 0.0, 1.0), 0.0)
    t = np.clip((b * s + f) / e, 0.0, 1.0)
    s = np.clip((b * t - c) / a, 0.0, 1.0)
    return np.linalg.norm(p1 + d1 * s[..., None] - p2 - d2 * t[..., None], axis=-1)


def _gaps(cam_pos: np.ndarray, points: np.ndarray, joints: np.ndarray, skip: tuple[str, ...] = ()) -> np.ndarray:
    """The gap (m) between each sight line and each capsule's surface, (n, capsules). Skipped capsules are +inf."""
    A, B, rad = capsules(joints)
    P = np.asarray(points, float)
    to_cam = cam_pos - P
    dist = np.linalg.norm(to_cam, axis=1, keepdims=True)
    P_short = P + to_cam / np.maximum(dist, 1e-9) * SIGHT_STOP_M
    d = segment_distance(np.broadcast_to(cam_pos, P.shape)[:, None, :], P_short[:, None, :], A, B) - rad[None, :]
    use = np.array([name not in skip for name, *_ in CAPSULES])
    return np.where(use[None, :], d, np.inf)


def sight_clearance(cam_pos: np.ndarray, points: np.ndarray, joints: np.ndarray,
                    skip: tuple[str, ...] = ()) -> np.ndarray:
    """How far (m) each sight line from a lens at cam_pos to points (n, 3) passes from the body's surface.
    Negative means the line goes through the body (joints (n, 33, 3))."""
    return np.min(_gaps(cam_pos, points, joints, skip), axis=1)


def nearest_part(cam_pos: np.ndarray, point: np.ndarray, joints: np.ndarray,
                 skip: tuple[str, ...] = ()) -> tuple[float, str]:
    """One sight line (point (1, 3), joints (1, 33, 3)): its gap (m) to the body's surface, and the name of the
    capsule it passes closest to."""
    d = _gaps(cam_pos, point, joints, skip)[0]
    k = int(np.argmin(d))
    return float(d[k]), CAPSULES[k][0]


def hidden(cam_pos: np.ndarray, points: np.ndarray, joints: np.ndarray, skip: tuple[str, ...] = ()) -> np.ndarray:
    """True where the body (joints (n, 33, 3)) hides points (n, 3) from a lens at cam_pos."""
    return sight_clearance(cam_pos, points, joints, skip) < 0.0


def seen(cam: Camera, points: np.ndarray, joints: np.ndarray, skip: tuple[str, ...] = (),
         margin: float = 0.0) -> np.ndarray:
    """True where a point is inside the frame and not hidden by the body."""
    return cam.in_frame(points, margin) & ~hidden(cam.C, points, joints, skip)
