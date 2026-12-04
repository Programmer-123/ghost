"""Uniform cubic B-splines on a time window: basis rows, their slopes and the smoothness penalty. Owner: aryan.

A path is x(t) = sum_i B_i(t) c_i with control points c_i every `knot_s` seconds. The basis rows
this file returns are dense (n_times, n_control) arrays: the problems here have tens of control
points, so dense algebra is the fastest and the simplest.
"""

from __future__ import annotations

import numpy as np


def n_control(t0: float, t1: float, knot_s: float) -> int:
    """How many control points a window needs."""
    return int(np.ceil((t1 - t0) / knot_s - 1e-9)) + 3


def basis(t: np.ndarray, t0: float, knot_s: float, n: int, deriv: int = 0) -> np.ndarray:
    """Rows of B-spline weights (len(t), n) for positions (deriv 0) or velocities (deriv 1). Times outside the
    window use the end piece's polynomial, so a path can be read a little beyond its data."""
    t = np.atleast_1d(np.asarray(t, float))
    s = (t - t0) / knot_s
    i = np.clip(np.floor(s).astype(int), 0, n - 4)
    u = s - i
    if deriv == 0:
        w = np.stack([(1 - u) ** 3, 3 * u ** 3 - 6 * u ** 2 + 4, -3 * u ** 3 + 3 * u ** 2 + 3 * u + 1, u ** 3], 1) / 6.0
    elif deriv == 1:
        w = np.stack([-(1 - u) ** 2, 3 * u ** 2 - 4 * u, -3 * u ** 2 + 2 * u + 1, u ** 2], 1) / (2.0 * knot_s)
    else:
        raise ValueError("deriv must be 0 or 1")
    out = np.zeros((len(t), n))
    out[np.arange(len(t))[:, None], i[:, None] + np.arange(4)[None, :]] = w
    return out


def jerk_penalty(n: int, knot_s: float, q: float) -> np.ndarray:
    """The matrix P with c' P c = (1/q) x the integral of the squared third derivative of the path.

    On a cubic B-spline the third derivative is constant on each piece and equals the third difference of the
    control points over knot_s^3, so the integral is the sum of squared third differences over knot_s^5. q is
    the spectral density of a white-noise jerk (m^2 / s^5 for positions): the bigger, the weaker the penalty.
    """
    D = np.zeros((n - 3, n))
    for k, c in enumerate((-1.0, 3.0, -3.0, 1.0)):
        D[np.arange(n - 3), np.arange(n - 3) + k] = c
    return D.T @ D / (q * knot_s ** 5)


def fit_control(t: np.ndarray, y: np.ndarray, t0: float, knot_s: float, n: int, ridge: float = 1e-9) -> np.ndarray:
    """Control points (n, d) of the spline closest to samples y (len(t), d) in the least-squares sense."""
    B = basis(t, t0, knot_s, n)
    D = jerk_penalty(n, 1.0, 1.0)
    return np.linalg.solve(B.T @ B + ridge * D + 1e-12 * np.eye(n), B.T @ np.asarray(y, float))
