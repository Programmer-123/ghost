"""A pinhole camera with two radial distortion terms, and the ways autocal points one. Owner: aryan.

The projection is copied (not imported) from services/twoview/camera.py, so the two packages stay apart:
Xc = R (X - C), (x, y) = (Xc_x, Xc_y) / Xc_z, d = 1 + k1 r^2 + k2 r^4, (u, v) = f d (x, y) + (cx, cy).
The rows of R are the camera's right, down and forward directions in court coordinates. Pixels are x right,
y down, as the video plays. The focal length from a field of view is twoview/calibrate.py's focal_from_fov:
f = (long side / 2) / tan(fov / 2), the GhostCapture sidecar's video.field_of_view_deg being the horizontal
field of view of the frame's long side.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

NOMINAL_FOV_DEG = 69.4  # the iPhone's field of view in the repo's example sidecar (capture/tests/fixtures). ASSUMED
UP = np.array([0.0, 1.0, 0.0])


def focal_from_fov(width: int, height: int, fov_deg: float) -> float:
    """Focal length in pixels from the long side's horizontal field of view."""
    return 0.5 * max(width, height) / np.tan(np.radians(fov_deg) / 2.0)


def rodrigues(w: np.ndarray) -> np.ndarray:
    """The rotation matrix of a rotation vector (radians)."""
    w = np.asarray(w, float)
    th = float(np.linalg.norm(w))
    K = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]], float)
    if th < 1e-12:
        return np.eye(3) + K
    return np.eye(3) + np.sin(th) / th * K + (1 - np.cos(th)) / th ** 2 * K @ K


@dataclass(frozen=True)
class Camera:
    """One camera. R is 3x3 (court to camera), C is the lens position in court coordinates (m)."""

    f: float
    cx: float
    cy: float
    R: np.ndarray
    C: np.ndarray
    width: int = 1920
    height: int = 1080
    k1: float = 0.0
    k2: float = 0.0

    def to_cam(self, X: np.ndarray) -> np.ndarray:
        return (np.atleast_2d(np.asarray(X, float)) - self.C) @ self.R.T

    def project(self, X: np.ndarray) -> np.ndarray:
        """Pixels (n, 2) of court points (n, 3). Points behind the lens come out at nan."""
        return self.project_cam(self.to_cam(X))

    def project_cam(self, Xc: np.ndarray) -> np.ndarray:
        z = Xc[:, 2]
        ok = z > 1e-6
        zs = np.where(ok, z, 1.0)
        x, y = Xc[:, 0] / zs, Xc[:, 1] / zs
        r2 = x * x + y * y
        d = 1.0 + self.k1 * r2 + self.k2 * r2 * r2
        uv = np.stack([self.f * d * x + self.cx, self.f * d * y + self.cy], axis=1)
        uv[~ok] = np.nan
        return uv

    def depth(self, X: np.ndarray) -> np.ndarray:
        return (np.atleast_2d(np.asarray(X, float)) - self.C) @ self.R[2]

    def in_frame(self, X: np.ndarray, margin_px: float = 0.0) -> np.ndarray:
        uv = self.project(X)
        with np.errstate(invalid="ignore"):
            return ((self.depth(X) > 0.2) & (uv[:, 0] >= margin_px) & (uv[:, 0] <= self.width - 1 - margin_px)
                    & (uv[:, 1] >= margin_px) & (uv[:, 1] <= self.height - 1 - margin_px))

    def scaled(self, s: float) -> Camera:
        """The same camera for a frame resized by s (s = 0.25 for a quarter-size frame)."""
        return replace(self, f=self.f * s, cx=(self.cx + 0.5) * s - 0.5, cy=(self.cy + 0.5) * s - 0.5,
                       width=int(round(self.width * s)), height=int(round(self.height * s)))


def aim(position: np.ndarray, yaw_deg: float, pitch_deg: float, roll_deg: float = 0.0) -> np.ndarray:
    """R for a camera at `position` turned yaw degrees to the right of facing the front wall, pitched up by
    pitch degrees and rolled clockwise by roll degrees."""
    yw, pt, rl = np.radians([yaw_deg, pitch_deg, roll_deg])
    fwd = np.array([np.sin(yw) * np.cos(pt), np.sin(pt), -np.cos(yw) * np.cos(pt)])
    right = np.cross(fwd, UP)
    right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    c, s = np.cos(rl), np.sin(rl)
    return np.stack([c * right + s * down, -s * right + c * down, fwd])


def look_at(position: np.ndarray, target: np.ndarray, roll_deg: float = 0.0) -> np.ndarray:
    """R for a camera at `position` looking at `target`, level apart from roll."""
    d = np.asarray(target, float) - np.asarray(position, float)
    d /= np.linalg.norm(d)
    yaw = np.degrees(np.arctan2(d[0], -d[2]))
    pitch = np.degrees(np.arcsin(np.clip(d[1], -1, 1)))
    return aim(position, yaw, pitch, roll_deg)


def angles(R: np.ndarray) -> tuple[float, float, float]:
    """(yaw, pitch, roll) in degrees of a rotation made by aim()."""
    fwd = R[2]
    yaw = float(np.degrees(np.arctan2(fwd[0], -fwd[2])))
    pitch = float(np.degrees(np.arcsin(np.clip(fwd[1], -1, 1))))
    level = aim(np.zeros(3), yaw, pitch, 0.0)
    c, s = float(R[0] @ level[0]), float(R[0] @ level[1])
    return yaw, pitch, float(np.degrees(np.arctan2(s, c)))


def rotation_gap_deg(Ra: np.ndarray, Rb: np.ndarray) -> float:
    """The angle of the rotation that takes Ra to Rb, degrees."""
    c = (np.trace(Ra @ Rb.T) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))
