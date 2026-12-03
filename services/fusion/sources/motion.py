"""Smooth motion as a source: white noise on each joint's acceleration. Owner: aryan.

This is the continuous-time Gaussian-process prior of Barfoot's "exactly sparse GP regression". Between two
frames a gap dt apart, a joint with position p and velocity v has the residual

    r = [ p2 - p1 - dt v1 ;  v2 - v1 ]      with covariance  Q = q [[dt^3/3, dt^2/2], [dt^2/2, dt]]  (per axis)

so uneven frame gaps need no special care, and the state between two frames is a cubic (Hermite) curve with a
known covariance. q (m^2/s^3) says how hard the joint's velocity wanders; each joint has its own.

The residual is whitened here in closed form: with W^T W = Q^-1,
    W = (1 / sqrt q) [[2 sqrt3 dt^-1.5, -sqrt3 dt^-0.5], [0, dt^-0.5]].
"""

from __future__ import annotations

import numpy as np

from fusion.layout import Factor, FactorSource, Layout

N_SOLVED = 12
ROOT3 = np.sqrt(3.0)


def hermite(s: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The cubic Hermite weights at fraction s of a gap: position = h00 p1 + h10 dt v1 + h01 p2 + h11 dt v2."""
    s2, s3 = s * s, s * s * s
    return 2 * s3 - 3 * s2 + 1, s3 - 2 * s2 + s, -2 * s3 + 3 * s2, s3 - s2


def hermite_rate(s: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The same weights' slopes: velocity = (g00 p1 + g01 p2) / dt + g10 v1 + g11 v2."""
    s2 = s * s
    return 6 * s2 - 6 * s, 3 * s2 - 4 * s + 1, -6 * s2 + 6 * s, 3 * s2 - 2 * s


def bridge_covariance(tau: np.ndarray, dt: np.ndarray) -> np.ndarray:
    """The covariance (..., 2, 2) of (position, velocity) a time tau into a gap dt, given both ends, for q = 1.

    This is what the prior alone leaves unknown between two frames: zero at either end, largest in the middle."""
    tau, dt = np.broadcast_arrays(np.asarray(tau, dtype=float), np.asarray(dt, dtype=float))
    out = np.zeros(tau.shape + (2, 2))
    inside = (tau > 1e-9 * dt) & (dt - tau > 1e-9 * dt)
    a, b = tau[inside], (dt - tau)[inside]

    def info(t: np.ndarray) -> np.ndarray:
        return np.stack([np.stack([12 / t**3, -6 / t**2], -1), np.stack([-6 / t**2, 4 / t], -1)], -2)

    phi = np.zeros(b.shape + (2, 2))
    phi[..., 0, 0] = phi[..., 1, 1] = 1.0
    phi[..., 0, 1] = b
    out[inside] = np.linalg.inv(info(a) + np.swapaxes(phi, -1, -2) @ info(b) @ phi)
    return out


class MotionSource(FactorSource):
    """White noise on acceleration for the 12 solved joints."""

    name = "motion"

    def __init__(self, q: np.ndarray) -> None:
        """q: (12,) the strength for each solved joint, m^2/s^3."""
        self.q = np.asarray(q, dtype=float)

    def factors(self, layout: Layout) -> list[Factor]:
        K = layout.K
        dt = np.repeat(np.diff(layout.times), N_SOLVED)[:, None]
        q = np.tile(self.q, K - 1)[:, None]
        e1 = np.arange((K - 1) * N_SOLVED)
        e2 = e1 + N_SOLVED
        c1, c2, c3 = 2 * ROOT3 * dt**-1.5 / np.sqrt(q), ROOT3 * dt**-0.5 / np.sqrt(q), dt**-0.5 / np.sqrt(q)

        def residual(p1: np.ndarray, v1: np.ndarray, p2: np.ndarray, v2: np.ndarray) -> np.ndarray:
            rp, rv = p2 - p1 - dt * v1, v2 - v1
            return np.concatenate([c1 * rp - c2 * rv, c3 * rv], axis=1)

        eye = np.eye(3)
        zero = np.zeros((len(e1), 3, 3))

        def block(top: np.ndarray, bottom: np.ndarray) -> np.ndarray:
            return np.concatenate([top[:, :, None] * eye, bottom[:, :, None] * eye], axis=1)

        J = (block(-c1, 0 * c1), block(-c1 * dt + c2, -c3), block(c1, 0 * c1), block(-c2, c3))
        del zero
        return [Factor("motion", ("p", "v", "p", "v"), (e1, e1, e2, e2), residual=residual,
                       jacobian=lambda p1, v1, p2, v2: J, sd=1.0, linear=True)]
