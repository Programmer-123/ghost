"""A pinhole camera in court coordinates (z up), recovered from the ground homography, plus a MOCK one. Owner: aryan.

The projection follows services/autocal/camera.py (copied, not imported, so the frontier packages stay apart):
Xc = R (X - C), (u, v) = f (Xc_x, Xc_y) / Xc_z + (cx, cy). The rows of R are the camera's right, down and forward
directions in court coordinates; pixels are x right, y down. No lens distortion: an iPhone's main camera output is
already corrected for it, and the residuals of the calibration say how well that holds.

From the ground homography H (court (x, y, 1) to pixels), with square pixels and the principal point at the frame's
centre (ASSUMED), the focal length and the camera's pose follow (Zhang 2000): K^-1 H = s [r1 r2 t], where r1 and
r2 are orthonormal. Writing h1, h2 for H's first two columns after moving the principal point to the origin, both
r1 . r2 = 0 and |r1| = |r2| are linear in w = 1 / f^2:

    (h11 h12 + h21 h22) w + h31 h32 = 0
    (h11^2 + h21^2 - h12^2 - h22^2) w + h31^2 - h32^2 = 0

solved together by least squares. A camera looking straight down the court leaves h31 near 0, and then the second
equation carries it. The camera's height above the court is a check aryan can tape-measure.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

UP = np.array([0.0, 0.0, 1.0])
NOMINAL_FOV_DEG = 69.4  # the iPhone main camera's horizontal field of view in the repo's example sidecar. ASSUMED


def focal_from_fov(width: int, height: int, fov_deg: float) -> float:
    """Focal length in pixels from the long side's horizontal field of view."""
    return 0.5 * max(width, height) / np.tan(np.radians(fov_deg) / 2.0)


@dataclass(frozen=True)
class Camera:
    f: float
    cx: float
    cy: float
    R: np.ndarray  # 3x3, court to camera
    C: np.ndarray  # lens position in court coordinates, m
    width: int = 3840
    height: int = 2160

    def project(self, X: np.ndarray) -> np.ndarray:
        """Pixels (n, 2) of court points (n, 3); points behind the lens come out nan."""
        Xc = (np.atleast_2d(np.asarray(X, float)) - self.C) @ self.R.T
        z = Xc[:, 2]
        ok = z > 1e-6
        zs = np.where(ok, z, 1.0)
        uv = np.column_stack([self.f * Xc[:, 0] / zs + self.cx, self.f * Xc[:, 1] / zs + self.cy])
        uv[~ok] = np.nan
        return uv

    def ray(self, uv: np.ndarray) -> np.ndarray:
        """Unit directions (n, 3) in court coordinates of the rays through pixels uv."""
        p = np.atleast_2d(np.asarray(uv, float))
        d = np.column_stack([(p[:, 0] - self.cx) / self.f, (p[:, 1] - self.cy) / self.f, np.ones(len(p))]) @ self.R
        return d / np.linalg.norm(d, axis=1, keepdims=True)

    def homography(self) -> np.ndarray:
        """Court ground (x, y, 1) to pixels."""
        K = np.array([[self.f, 0, self.cx], [0, self.f, self.cy], [0, 0, 1.0]])
        t = -self.R @ self.C
        return K @ np.column_stack([self.R[:, 0], self.R[:, 1], t])


def look_at(position: np.ndarray, target: np.ndarray, roll_deg: float = 0.0) -> np.ndarray:
    """R for a camera at `position` looking at `target`, level apart from roll."""
    fwd = np.asarray(target, float) - np.asarray(position, float)
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, UP)
    right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    c, s = np.cos(np.radians(roll_deg)), np.sin(np.radians(roll_deg))
    return np.stack([c * right + s * down, -s * right + c * down, fwd])


def from_homography(H: np.ndarray, width: int, height: int) -> Camera:
    """The camera behind a ground homography (court to pixels), principal point at the frame's centre."""
    cx, cy = (width - 1) / 2.0, (height - 1) / 2.0
    T = np.array([[1, 0, -cx], [0, 1, -cy], [0, 0, 1.0]])
    G = T @ np.asarray(H, float)
    G = G / np.linalg.norm(G[:, :2])
    (h11, h12, _), (h21, h22, _), (h31, h32, _) = G
    a = np.array([h11 * h12 + h21 * h22, h11 ** 2 + h21 ** 2 - h12 ** 2 - h22 ** 2])
    b = np.array([h31 * h32, h31 ** 2 - h32 ** 2])
    w = -float(a @ b) / float(a @ a) if float(a @ a) > 0 else -1.0
    if not w > 0:
        raise ValueError("the focal length cannot be recovered from this homography (the court looks flat-on or "
                         "the clicks disagree): check the calibration clicks")
    f = 1.0 / np.sqrt(w)
    Kinv = np.diag([1.0 / f, 1.0 / f, 1.0])
    m = Kinv @ G
    s = 1.0 / np.sqrt(np.linalg.norm(m[:, 0]) * np.linalg.norm(m[:, 1]))
    for sign in (1.0, -1.0):
        r1, r2, t = sign * s * m[:, 0], sign * s * m[:, 1], sign * s * m[:, 2]
        R0 = np.column_stack([r1, r2, np.cross(r1, r2)])
        U, _, Vt = np.linalg.svd(R0)
        R = U @ Vt
        if np.linalg.det(R) < 0:
            continue
        C = -R.T @ t
        if C[2] > 0:  # the lens is above the court
            return Camera(f=float(f), cx=cx, cy=cy, R=R, C=C, width=int(width), height=int(height))
    raise ValueError("no camera above the court fits this homography: check the calibration clicks")


def on_plane_y(cam: Camera, uv: np.ndarray, y_plane: float) -> np.ndarray:
    """Court points (n, 3) where the rays through uv cross the vertical plane y = y_plane (across the court)."""
    d = cam.ray(uv)
    with np.errstate(divide="ignore", invalid="ignore"):
        s = (y_plane - cam.C[1]) / d[:, 1]
    out = cam.C + s[:, None] * d
    out[~(s > 0)] = np.nan
    return out


def mock_camera(width: int = 3840, height: int = 2160, fov_deg: float = NOMINAL_FOV_DEG, x_m: float = 1.0,
                behind_m: float = 5.5, height_m: float = 2.8, look_at_y: float = 15.0) -> Camera:
    """A phone on the back fence behind the server (ASSUMED numbers), looking at the far service boxes."""
    C = np.array([x_m, -behind_m, height_m])
    R = look_at(C, np.array([0.0, look_at_y, 0.0]))
    return Camera(f=focal_from_fov(width, height, fov_deg), cx=(width - 1) / 2.0, cy=(height - 1) / 2.0, R=R, C=C,
                  width=width, height=height)
