"""A pinhole camera in court coordinates and the ways courtunit points one. Owner: aryan.

Copied (not imported, autocal refuses outside importers) from services/autocal/camera.py, without lens distortion:
Xc = R (X - C), (u, v) = f (Xc_x, Xc_y) / Xc_z + (cx, cy). The rows of R are the camera's right, down and forward
directions in court coordinates; pixels run x right and y down. The focal length from a field of view is
f = (long side / 2) / tan(fov / 2), as in twoview/calibrate.py. Lens distortion is ignored (ASSUMED small).
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

NOMINAL_FOV_DEG = 69.4  # the iPhone's main lens in the repo's example sidecar (as autocal). ASSUMED
UP = np.array([0.0, 1.0, 0.0])


def focal_from_fov(width: int, height: int, fov_deg: float) -> float:
    return 0.5 * max(width, height) / np.tan(np.radians(fov_deg) / 2.0)


def fov_from_focal(width: int, height: int, f: float) -> float:
    return float(np.degrees(2.0 * np.arctan(0.5 * max(width, height) / f)))


@dataclass(frozen=True)
class Camera:
    f: float
    cx: float
    cy: float
    R: np.ndarray
    C: np.ndarray
    width: int = 1920
    height: int = 1080

    def to_cam(self, X: np.ndarray) -> np.ndarray:
        return (np.atleast_2d(np.asarray(X, float)) - self.C) @ self.R.T

    def project(self, X: np.ndarray) -> np.ndarray:
        """Pixels (n, 2) of court points (n, 3); points behind the lens come out at nan."""
        Xc = self.to_cam(X)
        z = Xc[:, 2]
        ok = z > 1e-6
        zs = np.where(ok, z, 1.0)
        uv = np.stack([self.f * Xc[:, 0] / zs + self.cx, self.f * Xc[:, 1] / zs + self.cy], axis=1)
        uv[~ok] = np.nan
        return uv

    def depth(self, X: np.ndarray) -> np.ndarray:
        return (np.atleast_2d(np.asarray(X, float)) - self.C) @ self.R[2]

    def inside_px(self, X: np.ndarray) -> np.ndarray:
        """How far inside the frame each point is, in pixels (negative: outside by that much; -inf: behind)."""
        uv = self.project(X)
        d = np.min(np.stack([uv[:, 0], self.width - 1 - uv[:, 0], uv[:, 1], self.height - 1 - uv[:, 1]]), axis=0)
        return np.where(np.isfinite(d) & (self.depth(X) > 0.2), d, -np.inf)

    def scaled(self, s: float) -> Camera:
        return replace(self, f=self.f * s, cx=(self.cx + 0.5) * s - 0.5, cy=(self.cy + 0.5) * s - 0.5,
                       width=int(round(self.width * s)), height=int(round(self.height * s)))


def aim(yaw_deg: float, pitch_deg: float, roll_deg: float = 0.0) -> np.ndarray:
    """R for a camera turned yaw degrees right of facing the front wall, pitched up and rolled clockwise."""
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


def angles(R: np.ndarray) -> tuple[float, float, float]:
    """(yaw, pitch, roll) in degrees of a rotation made by aim()."""
    fwd = R[2]
    yaw = float(np.degrees(np.arctan2(fwd[0], -fwd[2])))
    pitch = float(np.degrees(np.arcsin(np.clip(fwd[1], -1, 1))))
    level = aim(yaw, pitch, 0.0)
    return yaw, pitch, float(np.degrees(np.arctan2(float(R[0] @ level[1]), float(R[0] @ level[0]))))


def make(width: int, height: int, fov_deg: float, position: tuple[float, float, float], yaw: float, pitch: float,
         roll: float = 0.0) -> Camera:
    return Camera(focal_from_fov(width, height, fov_deg), (width - 1) / 2.0, (height - 1) / 2.0,
                  aim(yaw, pitch, roll), np.asarray(position, float), width, height)
