"""Rotations in three dimensions: the exponential map, its inverse and their Jacobians. Owner: aryan.

A rotation is a 3 x 3 matrix R. A small turn is a 3-vector w (its direction is the axis, its length the
angle in radians), and Exp(w) is the rotation it makes (Rodrigues' formula). Log is the inverse, with an
angle in [0, pi]. Every function works on stacks: w has shape (..., 3) and R has shape (..., 3, 3).

The solver changes a rotation on the right, R <- R Exp(d), so the Jacobians here are the right-hand ones:

    Exp(w + d)        ~ Exp(w) Exp(Jr(w) d)
    Log(R Exp(d))     ~ Log(R) + Jr_inv(Log(R)) d

Written out here, not taken from scipy, so that the solver has no hidden conventions. The tests check every
function against scipy.spatial.transform.Rotation and against finite differences.
"""

from __future__ import annotations

import numpy as np

SMALL = 1e-6  # below this angle (radians) the series are used instead of the closed forms


def hat(w: np.ndarray) -> np.ndarray:
    """The cross-product matrix of w: hat(w) @ a = w x a. Shape (..., 3) -> (..., 3, 3)."""
    w = np.asarray(w, dtype=float)
    out = np.zeros(w.shape[:-1] + (3, 3))
    out[..., 0, 1], out[..., 0, 2] = -w[..., 2], w[..., 1]
    out[..., 1, 0], out[..., 1, 2] = w[..., 2], -w[..., 0]
    out[..., 2, 0], out[..., 2, 1] = -w[..., 1], w[..., 0]
    return out


def vee(M: np.ndarray) -> np.ndarray:
    """The 3-vector of the antisymmetric part of M (the inverse of hat for an antisymmetric matrix)."""
    M = np.asarray(M, dtype=float)
    return 0.5 * np.stack([M[..., 2, 1] - M[..., 1, 2], M[..., 0, 2] - M[..., 2, 0], M[..., 1, 0] - M[..., 0, 1]],
                          axis=-1)


def _coefficients(theta: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(sin t / t, (1 - cos t) / t^2, (t - sin t) / t^3) with their series near zero."""
    t2 = theta * theta
    small = theta < SMALL
    safe = np.where(small, 1.0, theta)
    a = np.where(small, 1.0 - t2 / 6.0, np.sin(safe) / safe)
    b = np.where(small, 0.5 - t2 / 24.0, (1.0 - np.cos(safe)) / (safe * safe))
    c = np.where(small, 1.0 / 6.0 - t2 / 120.0, (safe - np.sin(safe)) / (safe * safe * safe))
    return a, b, c


def exp(w: np.ndarray) -> np.ndarray:
    """Exp: turn vector (..., 3) -> rotation matrix (..., 3, 3)."""
    w = np.asarray(w, dtype=float)
    theta = np.linalg.norm(w, axis=-1)
    a, b, _ = _coefficients(theta)
    W = hat(w)
    return np.eye(3) + a[..., None, None] * W + b[..., None, None] * (W @ W)


def log(R: np.ndarray) -> np.ndarray:
    """Log: rotation matrix (..., 3, 3) -> turn vector (..., 3), angle in [0, pi]."""
    R = np.asarray(R, dtype=float)
    v = vee(R)  # sin(theta) * axis
    s = np.linalg.norm(v, axis=-1)
    c = 0.5 * (np.trace(R, axis1=-2, axis2=-1) - 1.0)
    theta = np.arctan2(s, c)
    small = theta < SMALL
    scale = np.where(small, 1.0 + theta * theta / 6.0, theta / np.where(s > 0, s, 1.0))
    out = scale[..., None] * v
    near_pi = (np.pi - theta) < 1e-4  # sin(theta) ~ 0: read the axis from the symmetric part instead
    if np.any(near_pi):
        Rn = R[near_pi]
        S = 0.5 * (Rn + np.swapaxes(Rn, -1, -2))
        diag = np.clip((np.diagonal(S, axis1=-2, axis2=-1) + 1.0) / 2.0, 0.0, None)
        k = np.argmax(diag, axis=-1)
        rows = np.arange(len(Rn))
        axis = S[rows, k] + np.eye(3)[k]
        axis /= np.linalg.norm(axis, axis=-1, keepdims=True)
        sign = np.sign(np.sum(axis * v[near_pi], axis=-1))
        sign[sign == 0] = 1.0
        out[near_pi] = (theta[near_pi] * sign)[:, None] * axis
    return out


def right_jacobian(w: np.ndarray) -> np.ndarray:
    """Jr(w): Exp(w + d) ~ Exp(w) Exp(Jr(w) d)."""
    w = np.asarray(w, dtype=float)
    theta = np.linalg.norm(w, axis=-1)
    _, b, c = _coefficients(theta)
    W = hat(w)
    return np.eye(3) - b[..., None, None] * W + c[..., None, None] * (W @ W)


def right_jacobian_inv(w: np.ndarray) -> np.ndarray:
    """Jr(w)^-1: Log(Exp(w) Exp(d)) ~ w + Jr_inv(w) d."""
    w = np.asarray(w, dtype=float)
    theta = np.linalg.norm(w, axis=-1)
    t2 = theta * theta
    small = theta < 1e-3
    safe = np.where(small, 1.0, theta)
    half = 0.5 * safe
    k = np.where(small, 1.0 / 12.0 + t2 / 720.0, (1.0 - half * np.cos(half) / np.sin(half)) / (safe * safe))
    W = hat(w)
    return np.eye(3) + 0.5 * W + k[..., None, None] * (W @ W)


def project(R: np.ndarray) -> np.ndarray:
    """The nearest rotation matrix to R (removes the rounding that builds up over many products)."""
    U, _, Vt = np.linalg.svd(np.asarray(R, dtype=float))
    det = np.linalg.det(U @ Vt)
    D = np.zeros(U.shape)
    D[..., 0, 0] = D[..., 1, 1] = 1.0
    D[..., 2, 2] = det
    return U @ D @ Vt


def angle_between(R1: np.ndarray, R2: np.ndarray) -> np.ndarray:
    """The angle (radians) of the turn that takes R1 to R2."""
    return np.linalg.norm(log(np.swapaxes(np.asarray(R1, dtype=float), -1, -2) @ np.asarray(R2, dtype=float)), axis=-1)


def align_vectors(a: np.ndarray, b: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
    """The rotation R that best turns the vectors a (n, 3) onto b (n, 3): min sum w |R a - b|^2 (Wahba's problem).

    With every a along one line the turn about that line is not fixed by the data; the answer is then the
    smallest such rotation the singular value decomposition returns."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    w = np.ones(len(a)) if weights is None else np.asarray(weights, dtype=float)
    B = (b * w[:, None]).T @ a
    U, _, Vt = np.linalg.svd(B)
    D = np.diag([1.0, 1.0, float(np.linalg.det(U) * np.linalg.det(Vt))])
    return U @ D @ Vt


__all__ = ["SMALL", "align_vectors", "angle_between", "exp", "hat", "log", "project", "right_jacobian",
           "right_jacobian_inv", "vee"]
