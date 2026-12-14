"""The renderer's pinhole camera with radial distortion, in OpenCV's conventions. Owner: aryan.

World points are in the court coordinates of physics/ball.py (x across from the left wall, y up, z from the front
wall towards the back wall, metres). The camera's own axes are OpenCV's: x right, y down, z forward. A point X
goes to the camera as Xc = R X + t, then to the image as

    x = Xc_x / Xc_z,  y = Xc_y / Xc_z,  d = 1 + k1 r^2 + k2 r^4 (r^2 = x^2 + y^2),  u = fx x d + cx,  v = fy y d + cy

which is OpenCV's model with no tangential terms. V1 checks `project` against cv2.projectPoints, OpenCV's own
code for the same model: it checks the conventions and the distortion, not whether the model fits an iPhone.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


class CameraError(ValueError):
    """A camera that can't be built or a point it can't project."""


@dataclass(frozen=True)
class Camera:
    fx: float
    fy: float
    cx: float
    cy: float
    R: np.ndarray  # (3, 3) world to camera
    t: np.ndarray  # (3,)
    k1: float = 0.0
    k2: float = 0.0
    width: int = 640
    height: int = 360

    @property
    def K(self) -> np.ndarray:
        return np.array([[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]])

    @property
    def dist(self) -> np.ndarray:
        """OpenCV's distortion vector (k1, k2, p1, p2, k3)."""
        return np.array([self.k1, self.k2, 0.0, 0.0, 0.0])

    @property
    def centre(self) -> np.ndarray:
        """The camera's position in the world."""
        return -self.R.T @ self.t

    def to_camera(self, X: np.ndarray) -> np.ndarray:
        """World points (..., 3) in the camera's axes (..., 3)."""
        return np.asarray(X, dtype=float) @ self.R.T + self.t

    def project_camera(self, Xc: np.ndarray) -> np.ndarray:
        """Camera-axis points (..., 3) with z > 0 to pixels (..., 2)."""
        Xc = np.asarray(Xc, dtype=float)
        z = Xc[..., 2]
        if np.any(z <= 1e-6):
            raise CameraError("a point is behind the camera or on its plane; clip it before projecting")
        x, y = Xc[..., 0] / z, Xc[..., 1] / z
        r2 = x * x + y * y
        d = 1.0 + self.k1 * r2 + self.k2 * r2 * r2
        return np.stack([self.fx * x * d + self.cx, self.fy * y * d + self.cy], axis=-1)

    def project(self, X: np.ndarray) -> np.ndarray:
        """World points (..., 3) to pixels (..., 2). The one projection the renderer draws with and records."""
        return self.project_camera(self.to_camera(X))

    def depth(self, X: np.ndarray) -> np.ndarray:
        """Each world point's depth along the camera's axis (...,)."""
        return self.to_camera(X)[..., 2]

    def rvec(self) -> np.ndarray:
        """R as an OpenCV rotation vector (for cv2.projectPoints)."""
        import cv2

        rv, _ = cv2.Rodrigues(np.ascontiguousarray(self.R, dtype=np.float64))
        return rv.reshape(3)


def look_at(eye: np.ndarray, target: np.ndarray, roll_rad: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """(R, t) of a camera at `eye` looking at `target`, with world y up and a roll about the line of sight."""
    eye, target = np.asarray(eye, dtype=float), np.asarray(target, dtype=float)
    fwd = target - eye
    n = np.linalg.norm(fwd)
    if n < 1e-9:
        raise CameraError("the camera's eye and target are the same point")
    fwd /= n
    right = np.cross(fwd, np.array([0.0, 1.0, 0.0]))
    if np.linalg.norm(right) < 1e-6:
        raise CameraError("the camera looks straight up or down; give it a target off the vertical")
    right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    R = np.stack([right, down, fwd])
    c, s = np.cos(roll_rad), np.sin(roll_rad)
    R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]) @ R
    return R, -R @ eye


def clip_plane(Xc: np.ndarray, normal: np.ndarray, offset: float = 0.0) -> np.ndarray:
    """A convex polygon (n, 3) cut to the side where normal . X >= offset (Sutherland-Hodgman on one plane)."""
    out: list[np.ndarray] = []
    n = len(Xc)
    for i in range(n):
        a, b = Xc[i], Xc[(i + 1) % n]
        da, db = float(normal @ a) - offset, float(normal @ b) - offset
        if da >= 0:
            out.append(a)
        if (da >= 0) != (db >= 0):
            out.append(a + (da / (da - db)) * (b - a))
    return np.array(out) if out else np.zeros((0, 3))


def clip_polygon(Xc: np.ndarray, near: float = 0.05) -> np.ndarray:
    """A convex polygon (n, 3) in camera axes cut to the part with z >= near."""
    return clip_plane(Xc, np.array([0.0, 0.0, 1.0]), near)


def clip_frustum(cam: Camera, Xc: np.ndarray, margin: float = 1.15, near: float = 0.05) -> np.ndarray:
    """A convex polygon in camera axes cut to a box a little wider than the image, so every vertex sits where
    the distortion is still one-to-one (beyond it OpenCV's radial model folds back)."""
    mx = margin * max(cam.cx, cam.width - cam.cx) / cam.fx
    my = margin * max(cam.cy, cam.height - cam.cy) / cam.fy
    P = clip_polygon(Xc, near)
    for nrm in (np.array([-1.0, 0.0, mx]), np.array([1.0, 0.0, mx]), np.array([0.0, -1.0, my]),
                np.array([0.0, 1.0, my])):
        if len(P) < 3:
            break
        P = clip_plane(P, nrm)
    return P


def subdivide(poly: np.ndarray, pieces: int, closed: bool = True) -> np.ndarray:
    """Points along a polyline's edges, `pieces` per edge, so straight edges bend with the distortion."""
    if len(poly) < 2:
        return poly
    pts = []
    m = len(poly) if closed else len(poly) - 1
    for i in range(m):
        a, b = poly[i], poly[(i + 1) % len(poly)]
        s = np.linspace(0.0, 1.0, pieces, endpoint=False)[:, None]
        pts.append(a + s * (b - a))
    if not closed:
        pts.append(poly[-1:])
    return np.concatenate(pts)


__all__ = ["Camera", "CameraError", "clip_frustum", "clip_plane", "clip_polygon", "look_at", "subdivide"]
