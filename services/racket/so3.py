"""Rotation maths on SO(3): exp, log and their Jacobians, for stacks of rotations. Owner: aryan.

Conventions used by the whole package:

- A rotation is a 3x3 matrix. Small changes are made on the right: R <- R exp(d), with d a 3-vector
  in the rotated (body) frame. So d(R v)/dd = -R hat(v).
- jr(phi) is the right Jacobian: exp(phi + d) ~ exp(phi) exp(jr(phi) d). jl(phi) = jr(-phi).
- log(R exp(d)) ~ log(R) + jr_inv(log R) d, and log(exp(d) R) ~ log(R) + jl_inv(log R) d.

Every function takes arrays with any leading shape (..., 3) or (..., 3, 3).
"""

from __future__ import annotations

import numpy as np

_SMALL = 1e-7
EYE3 = np.eye(3)


def hat(v: np.ndarray) -> np.ndarray:
    """The cross-product matrix: hat(v) @ x = v x x."""
    v = np.asarray(v, float)
    out = np.zeros(v.shape[:-1] + (3, 3))
    out[..., 0, 1], out[..., 0, 2] = -v[..., 2], v[..., 1]
    out[..., 1, 0], out[..., 1, 2] = v[..., 2], -v[..., 0]
    out[..., 2, 0], out[..., 2, 1] = -v[..., 1], v[..., 0]
    return out


def _coeffs(theta: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """sin(t)/t, (1 - cos t)/t^2 and (t - sin t)/t^3, with their series near zero."""
    t2 = theta * theta
    small = theta < 1e-4
    safe = np.where(small, 1.0, theta)
    a = np.where(small, 1.0 - t2 / 6.0, np.sin(safe) / safe)
    b = np.where(small, 0.5 - t2 / 24.0, (1.0 - np.cos(safe)) / (safe * safe))
    c = np.where(small, 1.0 / 6.0 - t2 / 120.0, (safe - np.sin(safe)) / (safe * safe * safe))
    return a, b, c


def exp(phi: np.ndarray) -> np.ndarray:
    """Rotation vector(s) to rotation matrix (Rodrigues)."""
    phi = np.asarray(phi, float)
    theta = np.linalg.norm(phi, axis=-1)
    a, b, _ = _coeffs(theta)
    K = hat(phi)
    return EYE3 + a[..., None, None] * K + b[..., None, None] * (K @ K)


def log(R: np.ndarray) -> np.ndarray:
    """Rotation matrix (or a stack) to rotation vector, angle in [0, pi]."""
    R = np.asarray(R, float)
    w = np.stack([R[..., 2, 1] - R[..., 1, 2], R[..., 0, 2] - R[..., 2, 0], R[..., 1, 0] - R[..., 0, 1]], axis=-1)
    cos = np.clip((np.trace(R, axis1=-2, axis2=-1) - 1.0) / 2.0, -1.0, 1.0)
    theta = np.arccos(cos)
    sin = np.linalg.norm(w, axis=-1) / 2.0
    small = theta < 1e-5
    scale = np.where(small, 0.5 + theta * theta / 12.0, theta / (2.0 * np.where(sin < 1e-12, 1.0, sin)))
    out = scale[..., None] * w
    near_pi = (np.pi - theta) < 1e-3
    if np.any(near_pi):  # the antisymmetric part vanishes at a half turn: read the axis from the diagonal
        Rn = R[near_pi]
        A = (Rn + EYE3) / 2.0
        idx = np.argmax(np.diagonal(A, axis1=-2, axis2=-1), axis=-1)
        axis = np.stack([A[i, :, k] for i, k in enumerate(idx)]) if Rn.ndim == 3 else A[:, idx]
        axis = axis / np.linalg.norm(axis, axis=-1, keepdims=True)
        sign = np.sign(np.sum(axis * w[near_pi], axis=-1))
        sign = np.where(sign == 0, 1.0, sign)
        out[near_pi] = (theta[near_pi] * sign)[..., None] * axis
    return out


def jr(phi: np.ndarray) -> np.ndarray:
    """Right Jacobian of SO(3)."""
    phi = np.asarray(phi, float)
    theta = np.linalg.norm(phi, axis=-1)
    _, b, c = _coeffs(theta)
    K = hat(phi)
    return EYE3 - b[..., None, None] * K + c[..., None, None] * (K @ K)


def jl(phi: np.ndarray) -> np.ndarray:
    """Left Jacobian of SO(3)."""
    return jr(-np.asarray(phi, float))


def jr_inv(phi: np.ndarray) -> np.ndarray:
    """Inverse of the right Jacobian."""
    phi = np.asarray(phi, float)
    theta = np.linalg.norm(phi, axis=-1)
    t2 = theta * theta
    small = theta < 1e-4
    safe = np.where(small, 1.0, theta)
    d = np.where(small, 1.0 / 12.0 + t2 / 720.0,
                 1.0 / (safe * safe) - (1.0 + np.cos(safe)) / (2.0 * safe * np.sin(safe)))
    K = hat(phi)
    return EYE3 + 0.5 * K + d[..., None, None] * (K @ K)


def jl_inv(phi: np.ndarray) -> np.ndarray:
    """Inverse of the left Jacobian."""
    return jr_inv(-np.asarray(phi, float))


def rot_x(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def rot_y(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def rot_z(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def angle_between(Ra: np.ndarray, Rb: np.ndarray) -> np.ndarray:
    """The angle (radians) of the rotation taking Ra to Rb."""
    return np.linalg.norm(log(np.swapaxes(Ra, -1, -2) @ Rb), axis=-1)


def swing_twist_x(R: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Split R = twist @ swing: twist a turn about x (returned as its angle), swing a turn about an axis
    at right angles to x (returned as its rotation vector, whose x part is zero).

    Used to fix the one freedom the sensors cannot see: where the forearm's roll is counted from.
    """
    R = np.asarray(R, float)
    # R = Rx(a) S. S takes g = S^T e_x ... equivalently R^T e_x = S^T Rx^T e_x = S^T e_x.
    g = R[..., 0, :]  # R^T e_x
    ex = np.zeros_like(g)
    ex[..., 0] = 1.0
    axis = np.cross(g, ex)  # S turns g back onto e_x
    s = np.linalg.norm(axis, axis=-1)
    ang = np.arctan2(s, g[..., 0])
    unit = axis / np.where(s < 1e-12, 1.0, s)[..., None]
    swing = ang[..., None] * unit
    T = R @ np.swapaxes(exp(swing), -1, -2)
    twist = np.arctan2(T[..., 2, 1], T[..., 1, 1])
    return twist, swing


__all__ = ["EYE3", "angle_between", "exp", "hat", "jl", "jl_inv", "jr", "jr_inv", "log", "rot_x", "rot_y", "rot_z",
           "swing_twist_x"]
