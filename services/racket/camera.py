"""A small pinhole camera in court coordinates. Owner: aryan.

Court coordinates (services/physics/ball.py): x across (0 = left wall, 6.40 = right wall), y up, z back
from the front wall. Camera axes: x right, y down, z forwards along the lens. Pixels: u right, v down.

    u = f * xc / zc + cx,   v = f * yc / zc + cy,   [xc, yc, zc] = R (X - C)

No lens distortion and no rolling shutter (the twoview build models both). The focal length in pixels
comes from the horizontal field of view the GhostCapture sidecar records, or the ASSUMED default.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

# ASSUMED: the repo's own guess for a 1080p phone wide camera (pipeline/process.py uses 1400 px at 1920 wide).
# It is a horizontal field of view of about 69 degrees. A clip's sidecar (video.field_of_view_deg) replaces it.
DEFAULT_FOCAL_PX = 1400.0
DEFAULT_SIZE = (1920, 1080)
BACK_EXPOSURE_S = 1.0 / 1000.0  # the phone's shutter (GhostCapture locks 1/1000 s)
BACK_FPS = 240.0
# The second camera is an iPad Pro 11-inch running the same GhostCapture app as the phone: 1920x1080, 240 frames
# a second, shutter locked at 1/1000 s, the same sidecar. Its focal length is ASSUMED equal to the phone's
# until its sidecar's field of view says otherwise.
SECOND_EXPOSURE_S = 1.0 / 1000.0
SECOND_FPS = 240.0


class CameraError(ValueError):
    """A camera that cannot be built or a point it cannot see."""


def focal_from_fov(fov_deg: float, width_px: float) -> float:
    """Focal length in pixels from the horizontal field of view."""
    if not 5.0 < fov_deg < 170.0:
        raise CameraError(f"a horizontal field of view of {fov_deg} degrees is not a phone camera's")
    return 0.5 * width_px / math.tan(math.radians(fov_deg) / 2.0)


@dataclass(frozen=True)
class Camera:
    R: np.ndarray  # (3, 3) court axes -> camera axes
    C: np.ndarray  # (3,) the lens centre in court coordinates
    f: float = DEFAULT_FOCAL_PX
    cx: float = DEFAULT_SIZE[0] / 2.0
    cy: float = DEFAULT_SIZE[1] / 2.0
    size: tuple[int, int] = DEFAULT_SIZE
    exposure_s: float = BACK_EXPOSURE_S
    fps: float = BACK_FPS
    name: str = "back"
    label: str = field(default="ASSUMED", compare=False)

    @staticmethod
    def look_at(position: np.ndarray, target: np.ndarray, f: float = DEFAULT_FOCAL_PX,
                size: tuple[int, int] = DEFAULT_SIZE, exposure_s: float = BACK_EXPOSURE_S, fps: float = BACK_FPS,
                name: str = "back", up: np.ndarray | None = None) -> "Camera":
        """A level camera (no roll) at `position` whose lens points at `target`."""
        C = np.asarray(position, float)
        fwd = np.asarray(target, float) - C
        dist = np.linalg.norm(fwd)
        if dist < 1e-9:
            raise CameraError("the camera's position and its target are the same point")
        fwd = fwd / dist
        up = np.array([0.0, 1.0, 0.0]) if up is None else np.asarray(up, float)
        right = np.cross(fwd, up)
        if np.linalg.norm(right) < 1e-9:
            raise CameraError("the camera looks straight up or down: give another `up` direction")
        right = right / np.linalg.norm(right)
        down = np.cross(fwd, right)
        return Camera(R=np.stack([right, down, fwd]), C=C, f=float(f), cx=size[0] / 2.0, cy=size[1] / 2.0, size=size,
                      exposure_s=exposure_s, fps=fps, name=name)

    def to_camera(self, X: np.ndarray) -> np.ndarray:
        return (np.asarray(X, float) - self.C) @ self.R.T

    def project(self, X: np.ndarray) -> np.ndarray:
        """Court points (..., 3) -> pixels (..., 2)."""
        p = self.to_camera(X)
        return np.stack([self.f * p[..., 0] / p[..., 2] + self.cx, self.f * p[..., 1] / p[..., 2] + self.cy], axis=-1)

    def project_jac(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Pixels (..., 2) and their derivative with respect to the court point (..., 2, 3)."""
        p = self.to_camera(X)
        z = p[..., 2]
        uv = np.stack([self.f * p[..., 0] / z + self.cx, self.f * p[..., 1] / z + self.cy], axis=-1)
        Jc = np.zeros(p.shape[:-1] + (2, 3))
        Jc[..., 0, 0] = self.f / z
        Jc[..., 0, 2] = -self.f * p[..., 0] / (z * z)
        Jc[..., 1, 1] = self.f / z
        Jc[..., 1, 2] = -self.f * p[..., 1] / (z * z)
        return uv, Jc @ self.R

    def depth(self, X: np.ndarray) -> np.ndarray:
        return self.to_camera(X)[..., 2]

    def ray(self, uv: np.ndarray) -> np.ndarray:
        """Unit direction(s) in court coordinates of the ray through pixel(s) uv."""
        uv = np.asarray(uv, float)
        d = np.stack([(uv[..., 0] - self.cx) / self.f, (uv[..., 1] - self.cy) / self.f, np.ones(uv.shape[:-1])],
                     axis=-1)
        d = d @ self.R
        return d / np.linalg.norm(d, axis=-1, keepdims=True)

    def metres_per_pixel(self, X: np.ndarray) -> np.ndarray:
        """How much court one pixel covers at the point's depth."""
        return self.depth(X) / self.f


__all__ = ["BACK_EXPOSURE_S", "BACK_FPS", "Camera", "CameraError", "DEFAULT_FOCAL_PX", "DEFAULT_SIZE",
           "SECOND_EXPOSURE_S", "SECOND_FPS", "focal_from_fov"]
