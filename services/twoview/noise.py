"""The stated 2D noise model: detector noise plus motion blur. Owner: aryan.

For a point at distance Z along the lens axis, moving across the image at s pixels a second:

    sd across the motion = sigma = sqrt(floor_px^2 + (metric_m x f / Z)^2)
    sd along the motion  = sqrt(sigma^2 + (kappa x b)^2),   b = s x exposure  (the blur streak, in pixels)

floor_px is what a detector does on a sharp, large target. metric_m says the detector's error is a fixed
size on the body (pose networks work on a resized crop of the person, so their error in centimetres barely
changes with range). kappa = 1 / sqrt(12) is the sd of a point placed anywhere along the streak with equal
chance: honest for a pose network that never saw blur, cautious for a detector that finds the streak's
middle. Every number here is ASSUMED until a recording replaces it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

KAPPA_UNIFORM = 1.0 / np.sqrt(12.0)


@dataclass(frozen=True)
class NoiseModel:
    """2D noise of one kind of tracked point."""

    floor_px: float = 2.0
    metric_m: float = 0.0
    kappa: float = KAPPA_UNIFORM
    label: str = "ASSUMED"

    def sigma_px(self, focal_px: float, depth_m: np.ndarray) -> np.ndarray:
        """Detector sd in pixels at each depth."""
        z = np.maximum(np.asarray(depth_m, float), 0.2)
        return np.sqrt(self.floor_px ** 2 + (self.metric_m * focal_px / z) ** 2)

    def blur_px(self, image_velocity: np.ndarray, exposure_s: float) -> np.ndarray:
        """Length of the blur streak in pixels for image velocities (n, 2) in pixels a second."""
        return np.linalg.norm(image_velocity, axis=1) * exposure_s

    def whiten(self, focal_px: float, depth_m: np.ndarray, image_velocity: np.ndarray,
               exposure_s: float) -> np.ndarray:
        """Symmetric matrices L (n, 2, 2) with L L = inverse covariance, so L (uv - prediction) has unit sd."""
        sig = self.sigma_px(focal_px, depth_m)
        speed = np.linalg.norm(image_velocity, axis=1)
        u = image_velocity / np.maximum(speed, 1e-12)[:, None]
        b = self.kappa * speed * exposure_s
        rho = sig / np.sqrt(sig ** 2 + b ** 2)
        L = np.eye(2)[None] - (1.0 - rho)[:, None, None] * u[:, :, None] * u[:, None, :]
        return L / sig[:, None, None]

    def covariance(self, focal_px: float, depth_m: np.ndarray, image_velocity: np.ndarray,
                   exposure_s: float) -> np.ndarray:
        """Covariances (n, 2, 2) of the 2D noise."""
        sig = self.sigma_px(focal_px, depth_m)
        bv = self.kappa * exposure_s * image_velocity
        return sig[:, None, None] ** 2 * np.eye(2)[None] + bv[:, :, None] * bv[:, None, :]


# Defaults for the placement tool, all ASSUMED. T4 and T7 use exactly 2 px with no metric term.
JOINT_NOISE = NoiseModel(floor_px=1.5, metric_m=0.012)
HOOP_NOISE = NoiseModel(floor_px=1.5, metric_m=0.006)
BALL_NOISE = NoiseModel(floor_px=1.0, metric_m=0.004)
TWO_PX = NoiseModel(floor_px=2.0, metric_m=0.0)
