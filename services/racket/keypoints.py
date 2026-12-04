"""The records every part passes around: 2D points, the watch's gyro, 3D points, one swing's inputs. Owner: aryan.

Every keypoint source (clicks, tape markers, a simulated detector) returns a Keypoints record: per frame,
named 2D points, a 2x2 covariance each and a seen flag. Two special names carry the body: "wrist" and
"elbow" (the racket arm's pose landmarks). All other names are racket model points (racket.model).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from racket.camera import Camera

BODY_NAMES = ("wrist", "elbow")


class DataError(ValueError):
    """Inputs whose shapes or contents do not fit together."""


@dataclass(frozen=True)
class Keypoints:
    times: np.ndarray  # (K,) seconds, the video's clock
    names: tuple[str, ...]  # P point names
    xy: np.ndarray  # (K, P, 2) pixels
    cov: np.ndarray  # (K, P, 2, 2) pixels^2
    seen: np.ndarray  # (K, P) bool
    source: str = "MOCK"

    def __post_init__(self) -> None:
        K, P = len(self.times), len(self.names)
        if self.xy.shape != (K, P, 2) or self.cov.shape != (K, P, 2, 2) or self.seen.shape != (K, P):
            raise DataError(f"keypoints do not fit together: {K} frames, {P} names, xy {self.xy.shape}, "
                            f"cov {self.cov.shape}, seen {self.seen.shape}")

    def column(self, name: str) -> int:
        if name not in self.names:
            raise DataError(f"this source has no point called {name!r}; it has {', '.join(self.names)}")
        return self.names.index(name)


@dataclass(frozen=True)
class GyroData:
    """The watch's turning rates, already moved onto the video's clock by the session's clock fit."""

    t: np.ndarray  # (N,) seconds
    omega: np.ndarray  # (N, 3) radians a second, watch axes
    full_scale: float = float(np.radians(2000.0))  # the sensor's range; samples at 98% of it count as clipped


@dataclass(frozen=True)
class Points3D:
    """3D racket points in court coordinates with a 3x3 covariance each (what a second camera gives)."""

    times: np.ndarray  # (n,)
    names: tuple[str, ...]  # n names, one per row
    xyz: np.ndarray  # (n, 3)
    cov: np.ndarray  # (n, 3, 3)


@dataclass(frozen=True)
class BallTrack:
    """The ball's image position in the back camera around contact, and the measured launch."""

    times: np.ndarray  # (n,)
    xy: np.ndarray  # (n, 2)
    cov: np.ndarray  # (n, 2, 2)
    seen: np.ndarray  # (n,) bool
    launch: np.ndarray | None = None  # speed (m/s), elevation (deg), direction (deg, + to the right wall)
    launch_sd: np.ndarray | None = None  # their standard deviations
    v_in: np.ndarray = field(default_factory=lambda: np.zeros(3))  # the incoming ball's velocity, court axes


@dataclass(frozen=True)
class SwingData:
    """Everything the swing-level estimator may use for one hit."""

    camera: Camera
    keypoints: Keypoints
    t_contact: float  # the sound-timed moment of contact, video clock
    gyro: GyroData | None = None
    points3d: Points3D | None = None
    ball: BallTrack | None = None
    hand: str = "right"
    block: int = 0
    hit_id: str = ""
    label: str = "MOCK"


def ray_points(cam: Camera, times: np.ndarray, names: tuple[str, ...], xy: np.ndarray, cov: np.ndarray,
               depth_m: float, along_sd_m: float = 3.0) -> Points3D:
    """Turn one camera's 2D points into 3D points that are sure across the line of sight and vague along it.

    This is how a single extra view enters the estimator without pairing frames. A two-view triangulation
    (the twoview build) gives proper 3D points instead; do not also use the views it was made from.
    """
    xy = np.asarray(xy, float)
    d = cam.ray(xy)
    xyz = cam.C + depth_m * d / (d @ cam.R[2])[:, None]
    right, down = cam.R[0], cam.R[1]
    B = np.stack([right, down], axis=1)  # (3, 2)
    scale = depth_m / cam.f
    c3 = scale * scale * np.einsum("ij,njk,lk->nil", B, np.asarray(cov, float), B)
    c3 = c3 + along_sd_m ** 2 * np.einsum("ni,nj->nij", d, d) + 1e-10 * np.eye(3)
    return Points3D(times=np.asarray(times, float), names=tuple(names), xyz=xyz, cov=c3)


__all__ = ["BODY_NAMES", "BallTrack", "DataError", "GyroData", "Keypoints", "Points3D", "SwingData", "ray_points"]
