"""A pinhole phone camera on the court: aim, projection and how far inside the frame a point sits. Owner: aryan.

The same model and conventions as services/bounce/camera.py (copied, not imported, so nothing new imports bounce):
Xc = R (X - C), (u, v) = f (Xc_x, Xc_y) / Xc_z + (cx, cy), no lens distortion, square pixels, the principal point
at the frame's centre ((width - 1) / 2, (height - 1) / 2), as bounce.floor.solve_clicks assumes. The rows of R are
the camera's right, down and forward directions in court coordinates; pixels are x right, y down, as the video
plays. aim() is bounce's and autocal's: yaw right of facing the front wall, pitch up, roll clockwise.

Court coordinates: x across from the left wall (0) to the right wall (6.40), y up from the floor, z back from the
front wall (0) to the back wall (9.75) and beyond it behind the back wall glass, metres.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

UP = np.array([0.0, 1.0, 0.0])
MIN_DEPTH_M = 0.2  # a point nearer the lens than this (or behind it) is never in frame
OUTSIDE = -1.0e6  # the inset of a point behind the lens


def focal_from_hfov(width: int, height: int, hfov_deg: float) -> float:
    """Focal length in pixels from the horizontal (long side's) field of view, as bounce.camera.focal_from_fov."""
    if not 1.0 < hfov_deg < 179.0:
        raise ValueError(f"the lens field of view must be between 1 and 179 degrees, got {hfov_deg}")
    return 0.5 * max(width, height) / float(np.tan(np.radians(hfov_deg) / 2.0))


def vfov_deg(width: int, height: int, hfov_deg: float) -> float:
    """The vertical field of view of the same lens on a width x height frame (degrees)."""
    f = focal_from_hfov(width, height, hfov_deg)
    return float(np.degrees(2.0 * np.arctan(0.5 * min(width, height) / f)))


def aim(yaw_deg: float, pitch_deg: float, roll_deg: float = 0.0) -> np.ndarray:
    """R for a camera turned yaw degrees right of facing the front wall, pitched up, rolled clockwise."""
    yw, pt, rl = np.radians([yaw_deg, pitch_deg, roll_deg])
    fwd = np.array([np.sin(yw) * np.cos(pt), np.sin(pt), -np.cos(yw) * np.cos(pt)])
    right = np.cross(fwd, UP)
    right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    c, s = np.cos(rl), np.sin(rl)
    return np.stack([c * right + s * down, -s * right + c * down, fwd])


def aim_many(yaw_deg: np.ndarray, pitch_deg: np.ndarray) -> np.ndarray:
    """(n, 3, 3) rotations for n (yaw, pitch) pairs with no roll: aim() for each, at once."""
    yw, pt = np.radians(np.asarray(yaw_deg, float)), np.radians(np.asarray(pitch_deg, float))
    fwd = np.stack([np.sin(yw) * np.cos(pt), np.sin(pt), -np.cos(yw) * np.cos(pt)], axis=-1)
    right = np.stack([np.cos(yw), np.zeros_like(yw), np.sin(yw)], axis=-1)  # cross(fwd, UP), normalised
    down = np.cross(fwd, right)
    return np.stack([right, down, fwd], axis=-2)


@dataclass(frozen=True)
class Camera:
    f: float
    R: np.ndarray
    C: np.ndarray
    width: int
    height: int

    @property
    def cx(self) -> float:
        return (self.width - 1) / 2.0

    @property
    def cy(self) -> float:
        return (self.height - 1) / 2.0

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

    def inset(self, X: np.ndarray) -> np.ndarray:
        """How far inside the frame each point sits, in pixels: the distance to the nearest edge (negative when
        outside), OUTSIDE when behind the lens."""
        return insets(np.atleast_2d(np.asarray(X, float)) - self.C, self.R[None], self.f, self.width,
                      self.height)[0]

    def in_frame(self, X: np.ndarray, margin_px: float = 0.0) -> np.ndarray:
        return self.inset(X) >= margin_px

    def on_floor(self, uv: np.ndarray, height_m: float = 0.0) -> np.ndarray:
        """Where the rays through pixels (n, 2) meet the level plane y = height_m (n, 3); nan when they never do."""
        uv = np.atleast_2d(np.asarray(uv, float))
        d = np.c_[(uv[:, 0] - self.cx) / self.f, (uv[:, 1] - self.cy) / self.f, np.ones(len(uv))] @ self.R
        with np.errstate(divide="ignore", invalid="ignore"):
            s = (height_m - self.C[1]) / d[:, 1]
        s = np.where(s > 0, s, np.nan)
        return self.C + d * s[:, None]

    def floor_seen_to_z(self) -> float | None:
        """bounce.floor's floor_seen_from_z_m: z (from the front wall) of the floor at the bottom row's middle, or
        None when that row sees no floor. Floor nearer the phone than this is below the frame."""
        p = self.on_floor(np.array([[self.cx, self.height - 1.0]]))[0]
        return None if not np.all(np.isfinite(p)) else float(p[2])


def insets(d: np.ndarray, R: np.ndarray, f: float, width: int, height: int) -> np.ndarray:
    """(n_cams, n_pts) insets in pixels for points at offsets d (n_pts, 3) from the lens, seen through n_cams
    rotations R (n_cams, 3, 3): the distance from the point's pixel to the nearest frame edge (negative outside),
    OUTSIDE for a point nearer than MIN_DEPTH_M or behind the lens."""
    Xc = np.einsum("cij,pj->cpi", R, d)
    z = Xc[..., 2]
    ok = z > MIN_DEPTH_M
    zs = np.where(ok, z, 1.0)
    u = f * Xc[..., 0] / zs + (width - 1) / 2.0
    v = f * Xc[..., 1] / zs + (height - 1) / 2.0
    out = np.minimum(np.minimum(u, (width - 1) - u), np.minimum(v, (height - 1) - v))
    return np.where(ok, out, OUTSIDE)


def camera(position: np.ndarray, yaw_deg: float, pitch_deg: float, hfov_deg: float, width: int = 1920,
           height: int = 1080, roll_deg: float = 0.0) -> Camera:
    return Camera(focal_from_hfov(width, height, hfov_deg), aim(yaw_deg, pitch_deg, roll_deg),
                  np.asarray(position, float), int(width), int(height))
