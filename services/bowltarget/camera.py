"""A pinhole camera in pitch coordinates (z up), for the MOCK session and its drawn frames only. Owner: aryan.

Copied from services/serve/camera.py (which follows services/autocal/camera.py), with credit, because nothing outside
serve may import it: Xc = R (X - C), (u, v) = f (Xc_x, Xc_y) / Xc_z + (cx, cy); the rows of R are the camera's
right, down and forward directions; pixels are x right, y down; no lens distortion. Real sessions never use this
file: their pitching points come from the clicked crease corners through homography.py.

The MOCK phone (ASSUMED numbers, nothing measured): on the net frame behind the bowler, 4.0 m behind the bowler's
stumps, 3.0 m up and 0.3 m to the right of the middle-stump line, at 1x (69.4 degrees across, the iPhone main
camera in the repo's example sidecar), 1920 x 1080 at 240 frames a second, looking at a spot 8 m from the batter's
stumps. From there the batter's creases and the bowler's popping crease are in view; the bowler's own stumps are not.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from bowltarget import pitch as pt

UP = np.array([0.0, 0.0, 1.0])
NOMINAL_FOV_DEG = 69.4  # ASSUMED, as in serve/camera.py
MOCK_FPS = 240.0
MOCK_SIZE = (1920, 1080)


def focal_from_fov(width: int, height: int, fov_deg: float) -> float:
    return 0.5 * max(width, height) / np.tan(np.radians(fov_deg) / 2.0)


@dataclass(frozen=True)
class Camera:
    f: float
    cx: float
    cy: float
    R: np.ndarray  # 3x3, pitch to camera
    C: np.ndarray  # lens position in pitch coordinates, m
    width: int = MOCK_SIZE[0]
    height: int = MOCK_SIZE[1]

    def project(self, X: np.ndarray) -> np.ndarray:
        """Pixels (n, 2) of pitch points (n, 3); points behind the lens come out nan."""
        Xc = (np.atleast_2d(np.asarray(X, float)) - self.C) @ self.R.T
        z = Xc[:, 2]
        ok = z > 1e-6
        zs = np.where(ok, z, 1.0)
        uv = np.column_stack([self.f * Xc[:, 0] / zs + self.cx, self.f * Xc[:, 1] / zs + self.cy])
        uv[~ok] = np.nan
        return uv

    def scaled(self, scale: float) -> "Camera":
        return Camera(f=self.f * scale, cx=(self.cx + 0.5) * scale - 0.5, cy=(self.cy + 0.5) * scale - 0.5,
                      R=self.R, C=self.C, width=int(round(self.width * scale)),
                      height=int(round(self.height * scale)))


def look_at(position: np.ndarray, target: np.ndarray) -> np.ndarray:
    """R for a level camera at `position` looking at `target`. Pitch coordinates are left-handed (x to the bowler's
    right, y towards the bowler, z up), so the camera's right is up x forward and its down is right x forward."""
    fwd = np.asarray(target, float) - np.asarray(position, float)
    fwd /= np.linalg.norm(fwd)
    right = np.cross(UP, fwd)
    right /= np.linalg.norm(right)
    down = np.cross(right, fwd)
    return np.stack([right, down, fwd])


def mock_camera(width: int = MOCK_SIZE[0], height: int = MOCK_SIZE[1], fov_deg: float = NOMINAL_FOV_DEG,
                x_m: float = 0.3, behind_m: float = 4.0, height_m: float = 3.0, look_at_y: float = 8.0) -> Camera:
    """The MOCK phone behind the bowler (module doc)."""
    C = np.array([x_m, pt.PITCH_LENGTH_M + behind_m, height_m])
    R = look_at(C, np.array([0.0, look_at_y, 0.0]))
    return Camera(f=focal_from_fov(width, height, fov_deg), cx=(width - 1) / 2.0, cy=(height - 1) / 2.0, R=R, C=C,
                  width=width, height=height)


__all__ = ["Camera", "MOCK_FPS", "MOCK_SIZE", "look_at", "mock_camera"]
