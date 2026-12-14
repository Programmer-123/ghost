"""A pinhole camera, the floor plane's homography and the rays bounce needs. Owner: aryan.

The projection follows services/autocal/camera.py and services/twoview/camera.py (copied, not imported, so the
frontier packages stay apart), without lens distortion: Xc = R (X - C), (u, v) = f (Xc_x, Xc_y) / Xc_z + (cx, cy).
The rows of R are the camera's right, down and forward directions in court coordinates; pixels are x right, y down,
as the video plays. aim() is autocal's (yaw right of facing the front wall, pitch up, roll clockwise).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

UP = np.array([0.0, 1.0, 0.0])


def focal_from_fov(width: int, height: int, fov_deg: float) -> float:
    """Focal length in pixels from the long side's horizontal field of view."""
    return 0.5 * max(width, height) / float(np.tan(np.radians(fov_deg) / 2.0))


def rodrigues(w: np.ndarray) -> np.ndarray:
    """The rotation matrix of a rotation vector (radians)."""
    w = np.asarray(w, float)
    th = float(np.linalg.norm(w))
    K = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]], float)
    if th < 1e-12:
        return np.eye(3) + K
    return np.eye(3) + np.sin(th) / th * K + (1 - np.cos(th)) / th ** 2 * K @ K


def aim(yaw_deg: float, pitch_deg: float, roll_deg: float = 0.0) -> np.ndarray:
    """R for a camera turned yaw degrees right of facing the front wall, pitched up, rolled clockwise."""
    yw, pt, rl = np.radians([yaw_deg, pitch_deg, roll_deg])
    fwd = np.array([np.sin(yw) * np.cos(pt), np.sin(pt), -np.cos(yw) * np.cos(pt)])
    right = np.cross(fwd, UP)
    right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    c, s = np.cos(rl), np.sin(rl)
    return np.stack([c * right + s * down, -s * right + c * down, fwd])


def look_at(position: np.ndarray, target: np.ndarray, roll_deg: float = 0.0) -> np.ndarray:
    d = np.asarray(target, float) - np.asarray(position, float)
    d /= np.linalg.norm(d)
    return aim(float(np.degrees(np.arctan2(d[0], -d[2]))), float(np.degrees(np.arcsin(np.clip(d[1], -1, 1)))),
               roll_deg)


@dataclass(frozen=True)
class Camera:
    f: float
    cx: float
    cy: float
    R: np.ndarray
    C: np.ndarray
    width: int
    height: int

    @property
    def M(self) -> np.ndarray:
        """3 x 3 K R."""
        K = np.array([[self.f, 0.0, self.cx], [0.0, self.f, self.cy], [0.0, 0.0, 1.0]])
        return K @ self.R

    @property
    def P(self) -> np.ndarray:
        """3 x 4 projection matrix."""
        M = self.M
        return np.c_[M, -M @ self.C]

    def depth(self, X: np.ndarray) -> np.ndarray:
        return (np.atleast_2d(np.asarray(X, float)) - self.C) @ self.R[2]

    def project(self, X: np.ndarray) -> np.ndarray:
        """Pixels (n, 2) of court points (n, 3); points behind the lens come out nan."""
        Xc = (np.atleast_2d(np.asarray(X, float)) - self.C) @ self.R.T
        z = Xc[:, 2]
        ok = z > 1e-6
        zs = np.where(ok, z, 1.0)
        uv = np.stack([self.f * Xc[:, 0] / zs + self.cx, self.f * Xc[:, 1] / zs + self.cy], axis=1)
        uv[~ok] = np.nan
        return uv

    def in_frame(self, X: np.ndarray, margin_px: float = 0.0) -> np.ndarray:
        uv = self.project(X)
        with np.errstate(invalid="ignore"):
            return ((self.depth(X) > 0.2) & (uv[:, 0] >= margin_px) & (uv[:, 0] <= self.width - 1 - margin_px)
                    & (uv[:, 1] >= margin_px) & (uv[:, 1] <= self.height - 1 - margin_px))

    def ray(self, uv: np.ndarray) -> np.ndarray:
        """Unit ray directions (n, 3) in court coordinates through pixels (n, 2)."""
        uv = np.atleast_2d(np.asarray(uv, float))
        d = np.c_[(uv[:, 0] - self.cx) / self.f, (uv[:, 1] - self.cy) / self.f, np.ones(len(uv))] @ self.R
        return d / np.linalg.norm(d, axis=1, keepdims=True)

    def on_plane(self, uv: np.ndarray, height_m: float = 0.0) -> np.ndarray:
        """Where the rays through pixels (n, 2) meet the level plane y = height_m (n, 3); nan when they never do."""
        d = self.ray(uv)
        with np.errstate(divide="ignore", invalid="ignore"):
            s = (height_m - self.C[1]) / d[:, 1]
        s = np.where(s > 0, s, np.nan)
        return self.C + d * s[:, None]

    def floor_homography(self, height_m: float = 0.0) -> np.ndarray:
        """3 x 3 H taking floor (x, z) at height y = height_m to pixels: [u, v, 1] ~ H [x, z, 1]."""
        P = self.P
        return np.c_[P[:, 0], P[:, 2], P[:, 1] * height_m + P[:, 3]]


def apply_h(h: np.ndarray, pts: np.ndarray) -> np.ndarray:
    p = np.atleast_2d(np.asarray(pts, float))
    q = np.c_[p, np.ones(len(p))] @ h.T
    return q[:, :2] / q[:, 2:3]
