"""A pinhole camera with two radial distortion terms and a rolling shutter. Owner: aryan.

A court point X goes to pixels by Xc = R (X - C), (x, y) = (Xc_x, Xc_y) / Xc_z,
d = 1 + k1 r^2 + k2 r^4, (u, v) = f d (x, y) + (cx, cy). The rows of R are the camera's right,
down and forward directions in court coordinates. A row v of a frame stamped t is exposed at
t + (v / height) x readout. Device numbers below are ASSUMED until a sidecar or a test replaces them.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

N_CAM_PARAMS = 11  # f, cx, cy, k1, k2, three small rotations, three position shifts


@dataclass(frozen=True)
class Device:
    """What a device's slow-motion mode gives. Every default is ASSUMED."""

    name: str
    width: int = 1920
    height: int = 1080
    fov_deg: float = 69.4  # horizontal field of view of the long side
    fps: float = 240.0
    readout_s: float = 0.0035  # time to read the sensor top to bottom
    exposure_s: float = 1.0 / 1000.0
    label: str = "ASSUMED"

    @property
    def focal_px(self) -> float:
        return 0.5 * max(self.width, self.height) / np.tan(np.radians(self.fov_deg) / 2.0)


# The iPhone's field of view is the one in the repo's example sidecar. The iPad's is ASSUMED.
PHONE = Device("iPhone, GhostCapture, 240 fps", fov_deg=69.4)
IPAD = Device("iPad, GhostCapture, 240 fps", fov_deg=62.0)


@dataclass(frozen=True)
class Camera:
    """One calibrated camera. R is 3x3 (court to camera), C is the lens position in court coordinates."""

    f: float
    cx: float
    cy: float
    k1: float
    k2: float
    R: np.ndarray
    C: np.ndarray
    width: int
    height: int
    fps: float = 240.0
    readout_s: float = 0.0
    exposure_s: float = 1.0 / 1000.0

    def project(self, X: np.ndarray) -> np.ndarray:
        """Pixels (n, 2) of court points (n, 3)."""
        return self.project_jac(X, False)[0]

    def depth(self, X: np.ndarray) -> np.ndarray:
        """Distance of each point along the camera's forward axis (m). Negative is behind the lens."""
        return (np.atleast_2d(X) - self.C) @ self.R[2]

    def project_jac(self, X: np.ndarray, want_cam: bool = True) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        """Pixels (n, 2), their derivative by the point (n, 2, 3) and by the camera's 11 numbers (n, 2, 11)."""
        X = np.atleast_2d(np.asarray(X, float))
        Xc = (X - self.C) @ self.R.T
        z = np.where(np.abs(Xc[:, 2]) < 1e-9, 1e-9, Xc[:, 2])
        x, y = Xc[:, 0] / z, Xc[:, 1] / z
        r2 = x * x + y * y
        d = 1.0 + self.k1 * r2 + self.k2 * r2 * r2
        uv = np.stack([self.f * d * x + self.cx, self.f * d * y + self.cy], axis=1)
        dd = 2.0 * self.k1 + 4.0 * self.k2 * r2  # derivative of d by r2, times 2
        Jn = np.empty((len(X), 2, 2))  # by the normalised image point
        Jn[:, 0, 0] = d + x * x * dd
        Jn[:, 0, 1] = Jn[:, 1, 0] = x * y * dd
        Jn[:, 1, 1] = d + y * y * dd
        Jn *= self.f
        Jc = np.zeros((len(X), 2, 3))  # normalised point by the camera-frame point
        Jc[:, 0, 0] = Jc[:, 1, 1] = 1.0 / z
        Jc[:, 0, 2], Jc[:, 1, 2] = -x / z, -y / z
        Jxc = Jn @ Jc
        JX = Jxc @ self.R
        if not want_cam:
            return uv, JX, None
        Jp = np.zeros((len(X), 2, N_CAM_PARAMS))
        Jp[:, 0, 0], Jp[:, 1, 0] = d * x, d * y
        Jp[:, 0, 1] = Jp[:, 1, 2] = 1.0
        Jp[:, 0, 3], Jp[:, 1, 3] = self.f * x * r2, self.f * y * r2
        Jp[:, 0, 4], Jp[:, 1, 4] = self.f * x * r2 * r2, self.f * y * r2 * r2
        skew = np.zeros((len(X), 3, 3))  # Xc changes by w x Xc for a small rotation w
        skew[:, 0, 1], skew[:, 0, 2] = Xc[:, 2], -Xc[:, 1]
        skew[:, 1, 0], skew[:, 1, 2] = -Xc[:, 2], Xc[:, 0]
        skew[:, 2, 0], skew[:, 2, 1] = Xc[:, 1], -Xc[:, 0]
        Jp[:, :, 5:8] = Jxc @ skew
        Jp[:, :, 8:11] = -JX
        return uv, JX, Jp

    def rays(self, uv: np.ndarray) -> np.ndarray:
        """Unit directions in court coordinates through pixels (n, 2), with the distortion removed."""
        uv = np.atleast_2d(np.asarray(uv, float))
        xd, yd = (uv[:, 0] - self.cx) / self.f, (uv[:, 1] - self.cy) / self.f
        x, y = xd.copy(), yd.copy()
        for _ in range(8):
            r2 = x * x + y * y
            d = 1.0 + self.k1 * r2 + self.k2 * r2 * r2
            x, y = xd / d, yd / d
        dirs = np.stack([x, y, np.ones_like(x)], axis=1) @ self.R
        return dirs / np.linalg.norm(dirs, axis=1, keepdims=True)

    def in_frame(self, X: np.ndarray, margin: float = 0.0) -> np.ndarray:
        """True where a point is in front of the lens and inside the frame, margin being a share of each side."""
        uv = self.project(X)
        mx, my = margin * self.width, margin * self.height
        return ((self.depth(X) > 0.2) & (uv[:, 0] >= mx) & (uv[:, 0] <= self.width - mx)
                & (uv[:, 1] >= my) & (uv[:, 1] <= self.height - my))

    def row_time(self, frame_t: np.ndarray, v: np.ndarray, readout_s: float | None = None) -> np.ndarray:
        """When row v of a frame stamped frame_t was exposed, on the camera's own clock."""
        r = self.readout_s if readout_s is None else readout_s
        return np.asarray(frame_t, float) + np.clip(np.asarray(v, float) / self.height, 0.0, 1.0) * r

    def params(self) -> np.ndarray:
        """The 11 numbers a calibration moves, the rotation and position parts being zero shifts from here."""
        return np.array([self.f, self.cx, self.cy, self.k1, self.k2, 0, 0, 0, 0, 0, 0], float)

    def shifted(self, step: np.ndarray) -> Camera:
        """This camera with a change in its 11 numbers (rotation as a small left turn in radians)."""
        step = np.asarray(step, float)
        return replace(self, f=self.f + step[0], cx=self.cx + step[1], cy=self.cy + step[2], k1=self.k1 + step[3],
                       k2=self.k2 + step[4], R=rodrigues(step[5:8]) @ self.R, C=self.C + step[8:11])


def rodrigues(w: np.ndarray) -> np.ndarray:
    """The rotation matrix of a rotation vector (radians)."""
    w = np.asarray(w, float)
    th = float(np.linalg.norm(w))
    K = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]], float)
    if th < 1e-9:
        return np.eye(3) + K + 0.5 * K @ K
    return np.eye(3) + np.sin(th) / th * K + (1 - np.cos(th)) / th ** 2 * K @ K


def look_at(position: np.ndarray, target: np.ndarray, device: Device = PHONE, portrait: bool = False,
            fps: float | None = None, exposure_s: float | None = None, readout_s: float | None = None) -> Camera:
    """A level camera at position looking at target. portrait turns the long side upright."""
    C, T = np.asarray(position, float), np.asarray(target, float)
    fwd = (T - C) / np.linalg.norm(T - C)
    right = np.cross(fwd, [0.0, 1.0, 0.0])
    if np.linalg.norm(right) < 1e-9:
        right = np.array([1.0, 0.0, 0.0])
    right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    w, h = (device.height, device.width) if portrait else (device.width, device.height)
    return Camera(f=device.focal_px, cx=w / 2.0, cy=h / 2.0, k1=0.0, k2=0.0, R=np.stack([right, down, fwd]), C=C,
                  width=w, height=h, fps=device.fps if fps is None else fps,
                  readout_s=device.readout_s if readout_s is None else readout_s,
                  exposure_s=device.exposure_s if exposure_s is None else exposure_s)
