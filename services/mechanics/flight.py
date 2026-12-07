"""Many balls flown to the front wall at once, for the made-up sessions only. Owner: aryan.

The same flight as coach/rules_fix.fly_to_front_wall (physics/ball.py's gravity and drag, a fourth-order
Runge-Kutta step, a straight line across the step that reaches the wall), written on arrays so that a
simulation can fly tens of thousands of balls in one go. The real analysis never uses it: it calls the
repo's own function. A test checks the two agree.
"""

from __future__ import annotations

import numpy as np

from physics.ball import GRAVITY, _K_DRAG

DT_S = 0.0005  # fly_to_front_wall's own step
MAX_S = 2.0


def _accel(v: np.ndarray) -> np.ndarray:
    a = -_K_DRAG * np.sqrt((v * v).sum(axis=-1, keepdims=True)) * v
    a[..., 1] -= GRAVITY
    return a


def launch_directions(elev_deg: np.ndarray, az_deg: np.ndarray) -> np.ndarray:
    """(m, 3) unit vectors towards the front wall (physics.ball.launch_direction on arrays)."""
    el, az = np.radians(np.asarray(elev_deg, float)), np.radians(np.asarray(az_deg, float))
    return np.stack([np.sin(az) * np.cos(el), np.sin(el), -np.cos(az) * np.cos(el)], axis=-1)


def fly_many(p0: np.ndarray, speed: np.ndarray, elev_deg: np.ndarray, az_deg: np.ndarray,
             dt: float = DT_S) -> np.ndarray:
    """Where each ball reaches the front wall, (m, 3) court xyz. A ball that never gets there is NaN.

    p0: (m, 3) contact points. speed (m/s), elev_deg, az_deg: (m,) each ball's launch."""
    p = np.array(np.broadcast_to(np.asarray(p0, float), (len(np.atleast_1d(speed)), 3)), dtype=float)
    v = np.asarray(speed, float)[:, None] * launch_directions(elev_deg, az_deg)
    wall = np.full_like(p, np.nan)
    flying = np.ones(len(p), dtype=bool)
    for _ in range(int(round(MAX_S / dt))):
        if not flying.any():
            break
        k1v = _accel(v)
        k2p = v + 0.5 * dt * k1v
        k2v = _accel(k2p)
        k3p = v + 0.5 * dt * k2v
        k3v = _accel(k3p)
        k4p = v + dt * k3v
        k4v = _accel(k4p)
        p1 = p + dt / 6 * (v + 2 * k2p + 2 * k3p + k4p)
        v1 = v + dt / 6 * (k1v + 2 * k2v + 2 * k3v + k4v)
        hit = flying & (p1[:, 2] <= 0.0)
        if hit.any():
            gap = p[hit, 2] - p1[hit, 2]
            f = np.where(gap != 0, p[hit, 2] / np.where(gap != 0, gap, 1.0), 1.0)
            wall[hit] = p[hit] + f[:, None] * (p1[hit] - p[hit])
            flying = flying & ~hit
        p, v = p1, v1
    return wall


__all__ = ["DT_S", "fly_many", "launch_directions"]
