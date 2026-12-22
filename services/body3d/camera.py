"""A phone standing somewhere round the player: made-up cameras for real 3D bodies."""

from __future__ import annotations

import numpy as np


def stand(p: np.ndarray, forward: np.ndarray, azimuth: float, distance: float = 4.0, height: float = 1.2, roll: float = 0.0) -> np.ndarray:
    """World points (N, J, 3; metres, y up) as a camera sees them (x right, y down, z away).

    `azimuth` is round the player from directly behind the swing: 0 behind, 90 side on, 180 in front. `roll` tips the
    phone sideways, degrees. The camera is aimed at the hips.
    """
    up = np.array([0.0, 1.0, 0.0])
    f = forward / np.linalg.norm(forward, axis=-1, keepdims=True)
    side = np.cross(f, up)
    a = np.radians(azimuth)
    hip = (p[:, 6] + p[:, 7]) / 2
    ground = p[..., 1].min(axis=1)
    eye = hip + distance * (-np.cos(a) * f + np.sin(a) * side)
    eye[:, 1] = ground + height
    z = hip - eye
    z /= np.linalg.norm(z, axis=-1, keepdims=True)
    x = np.cross(z, up)
    x /= np.linalg.norm(x, axis=-1, keepdims=True)
    y = np.cross(z, x)
    r = np.radians(roll)
    x, y = np.cos(r) * x + np.sin(r) * y, -np.sin(r) * x + np.cos(r) * y
    d = p - eye[:, None]
    return np.stack([(d * v[:, None]).sum(-1) for v in (x, y, z)], -1)


def picture(cam: np.ndarray) -> np.ndarray:
    """Where the points land in the picture, as (x, y, 0) with y down: perspective, no lens error."""
    uv = cam[..., :2] / cam[..., 2:]
    return np.concatenate([uv, np.zeros_like(uv[..., :1])], -1)
