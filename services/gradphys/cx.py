"""The repo's impact rule and flight, written so that a complex number passes through them. Owner: aryan.

Complex step: for a real function f that is smooth near x, f(x + i h) = f(x) + i h f'(x) + O(h^2), so
Im f(x + i h) / h is f'(x) with no subtraction and no rounding loss, even for h = 1e-30. That only works when
every operation is the analytic one: sqrt(v . v) and not abs(v), arcsin and arctan and not atan2. The repo's
own functions use math.sin and np.linalg.norm, which drop the imaginary part, so they are written again here.
Tests check that each one equals the repo's function on real input to about 1e-12 or better.

    launch_direction   physics.ball.launch_direction (azimuth + = towards the right wall)
    strike             racket.ball.strike: the rigid impact along the face normal n, which for a square hit
                       on a ball at rest is physics.ball.ball_speed_from_racket exactly (1 + e = 1.3077)
    launch_of          racket.ball.launch_of: speed, elevation, direction
    fly_to_wall        coach.rules_fix.fly_to_front_wall on many balls at once: physics.ball's gravity and
                       drag, a fourth-order Runge-Kutta step of 0.5 ms, a straight line across the step that
                       reaches the wall (z = 0). A ball that has not reached it after 2 s is NaN.

Which step reaches the wall is decided on the real part only, so every complex copy of one ball stops on
the same step as the real ball. Inside one step the wall point is a smooth function of the launch; where the
crossing moves from one step to the next the wall point is continuous but its slope jumps very slightly (the
straight line across the step is not the curve). Central differences across such a jump are not a check of
anything, so sens.py shrinks its step until both sides land on the same step.
"""

from __future__ import annotations

import numpy as np

from physics.ball import BALL_MASS_KG, GRAVITY, RACKET_EFFECTIVE_MASS_KG, STRING_COR, _K_DRAG

DT_S = 0.0005  # coach.rules_fix.fly_to_front_wall's own step
MAX_S = 2.0  # and its own time limit
E_APPARENT = (STRING_COR * RACKET_EFFECTIVE_MASS_KG - BALL_MASS_KG) / (RACKET_EFFECTIVE_MASS_KG + BALL_MASS_KG)
K_TANGENT = 0.6  # racket.ball.K_TANGENT, ASSUMED there: the share of sliding speed the ball keeps
RAD = np.pi / 180.0  # degrees to radians, the constant np.radians and math.radians multiply by
DEG = 180.0 / np.pi


def dot(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Sum of a * b over the last axis, with no complex conjugate."""
    return (a * b).sum(axis=-1)


def size(a: np.ndarray) -> np.ndarray:
    """sqrt(a . a) over the last axis: the length for real input, its analytic continuation for complex."""
    return np.sqrt(dot(a, a))


def launch_direction(elev_deg: np.ndarray, az_deg: np.ndarray) -> np.ndarray:
    """(..., 3) unit vectors towards the front wall: physics.ball.launch_direction on arrays."""
    el, az = np.asarray(elev_deg) * RAD, np.asarray(az_deg) * RAD
    return np.stack([np.sin(az) * np.cos(el), np.sin(el), -np.cos(az) * np.cos(el)], axis=-1)


def launch_of(v: np.ndarray) -> np.ndarray:
    """(..., 3) speed (m/s), elevation (deg), direction (deg, + towards the right wall) of velocities v (..., 3)
    that head for the front wall (v_z < 0). racket.ball.launch_of uses atan2, which equals arctan here."""
    speed = size(v)
    return np.stack([speed, np.arcsin(v[..., 1] / speed) * DEG, np.arctan(v[..., 0] / -v[..., 2]) * DEG], axis=-1)


def strike(v_in: np.ndarray, v_cp: np.ndarray, n: np.ndarray, e: float = E_APPARENT, k: float = K_TANGENT
           ) -> np.ndarray:
    """The ball's velocity after the impact (racket.ball.strike on arrays). v_in: the ball before, v_cp: the
    racket point's velocity, n: the face normal (any length; it is made unit here)."""
    n = n / size(n)[..., None]
    rel = v_in - v_cp
    return v_cp + k * rel - (k + e) * dot(rel, n)[..., None] * n


def _accel(v: np.ndarray) -> np.ndarray:
    a = -_K_DRAG * size(v)[..., None] * v
    g = np.zeros(v.shape[-1], dtype=float)
    g[1] = GRAVITY
    return a - g


def fly_to_wall(p0: np.ndarray, v0: np.ndarray, dt: float = DT_S) -> np.ndarray:
    """(m, 3) where each ball reaches the front wall (z = 0), from contact points p0 and launch velocities v0,
    both (m, 3), real or complex. A ball that has not reached the wall after MAX_S is NaN.

    The arithmetic is coach.rules_fix.fly_to_front_wall's, step for step: the same Runge-Kutta stages as
    physics.ball._rk4, the same test p1_z <= 0 and the same straight line p + f (p1 - p) across the step."""
    p = np.array(p0, dtype=np.result_type(p0, v0, float), copy=True)
    v = np.array(v0, dtype=p.dtype, copy=True)
    m = len(p)
    wall = np.full((m, 3), np.nan, dtype=p.dtype)
    # Drag only slows a ball along its own path, so a ball launched away from the wall (v_z >= 0) never gets
    # there: the repo's function flies it for 2 s and then gives up; here it is NaN at once.
    flying = v[:, 2].real < 0.0
    t = 0.0
    while t < MAX_S and flying.any():
        k1v = _accel(v)
        k2p = v + 0.5 * dt * k1v
        k2v = _accel(k2p)
        k3p = v + 0.5 * dt * k2v
        k3v = _accel(k3p)
        k4p = v + dt * k3v
        k4v = _accel(k4p)
        p1 = p + dt / 6 * (v + 2 * k2p + 2 * k3p + k4p)
        v1 = v + dt / 6 * (k1v + 2 * k2v + 2 * k3v + k4v)
        hit = flying & (p1[:, 2].real <= 0.0)
        if hit.any():
            a, b = p[hit], p1[hit]
            same = a[:, 2].real == b[:, 2].real
            f = np.where(same, 1.0, a[:, 2] / np.where(same, 1.0, a[:, 2] - b[:, 2]))
            wall[hit] = a + f[:, None] * (b - a)
            flying = flying & ~hit
        p, v, t = p1, v1, t + dt
    return wall


def crossing_steps(p0: np.ndarray, v0: np.ndarray, dt: float = DT_S) -> np.ndarray:
    """(m,) the index of the step on which each (real) ball reaches the wall, -1 if it never does. Used to
    keep a finite-difference pair on one smooth piece."""
    p = np.array(p0, dtype=float, copy=True)
    v = np.array(v0, dtype=float, copy=True)
    step = np.full(len(p), -1)
    flying = v[:, 2] < 0.0
    i, t = 0, 0.0
    while t < MAX_S and flying.any():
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
        step[hit] = i
        flying &= ~hit
        p, v, t, i = p1, v1, t + dt, i + 1
    return step


__all__ = ["DEG", "DT_S", "E_APPARENT", "K_TANGENT", "MAX_S", "RAD", "crossing_steps", "dot", "fly_to_wall",
           "launch_direction",
           "launch_of", "size", "strike"]
