"""fusion.so3: Exp, Log and their Jacobians, against scipy's Rotation and finite differences. Owner: aryan."""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from fusion import so3


def turn_vectors(seed: int = 0) -> np.ndarray:
    """40 turn vectors: random axes, angles from nothing at all to just short of half a turn."""
    rng = np.random.default_rng(seed)
    axis = rng.normal(size=(40, 3))
    axis /= np.linalg.norm(axis, axis=1, keepdims=True)
    angle = np.concatenate([[0.0, 1e-12, 1e-9, 1e-6, 1e-4, 1e-2], np.linspace(0.05, np.pi - 1e-3, 30),
                            [3.0, 3.1, np.pi - 1e-4, np.pi - 1e-3]])
    return axis * angle[:, None]


def test_exp_matches_scipy() -> None:
    w = turn_vectors()
    assert np.allclose(so3.exp(w), Rotation.from_rotvec(w).as_matrix(), atol=1e-13)


def test_log_matches_scipy_and_undoes_exp() -> None:
    w = turn_vectors(1)
    R = Rotation.from_rotvec(w).as_matrix()
    assert np.allclose(so3.log(R), Rotation.from_matrix(R).as_rotvec(), atol=1e-9)
    assert np.allclose(so3.log(so3.exp(w)), w, atol=1e-9)


def test_log_near_half_a_turn_still_gives_the_same_rotation() -> None:
    rng = np.random.default_rng(2)
    axis = rng.normal(size=(20, 3))
    axis /= np.linalg.norm(axis, axis=1, keepdims=True)
    w = axis * (np.pi - np.logspace(-12, -5, 20))[:, None]
    R = so3.exp(w)
    back = so3.log(R)
    assert np.all(np.linalg.norm(back, axis=1) <= np.pi + 1e-12)
    assert np.allclose(so3.exp(back), R, atol=1e-7)


def test_exp_and_log_keep_the_shape_of_a_stack() -> None:
    w = np.zeros((2, 5, 3))
    w[..., 2] = 0.3
    assert so3.exp(w).shape == (2, 5, 3, 3)
    assert so3.log(so3.exp(w)).shape == (2, 5, 3)
    assert np.allclose(so3.exp(np.zeros(3)), np.eye(3))


def test_hat_and_vee() -> None:
    rng = np.random.default_rng(3)
    w, a = rng.normal(size=(7, 3)), rng.normal(size=(7, 3))
    assert np.allclose(np.einsum("nij,nj->ni", so3.hat(w), a), np.cross(w, a))
    assert np.allclose(so3.vee(so3.hat(w)), w)


def test_right_jacobian_against_differences() -> None:
    w = turn_vectors(4)[5:36]
    h = 1e-6
    numeric = np.zeros((len(w), 3, 3))
    for c in range(3):
        d = np.zeros(3)
        d[c] = h
        back = np.swapaxes(so3.exp(w), -1, -2)
        numeric[:, :, c] = (so3.log(back @ so3.exp(w + d)) - so3.log(back @ so3.exp(w - d))) / (2 * h)
    assert np.allclose(so3.right_jacobian(w), numeric, atol=1e-7)


def test_right_jacobian_inverse_is_the_inverse() -> None:
    w = turn_vectors(5)[:36]
    product = so3.right_jacobian(w) @ so3.right_jacobian_inv(w)
    assert np.allclose(product, np.eye(3), atol=1e-9)


def test_right_jacobian_inverse_against_differences() -> None:
    """Log(Exp(w) Exp(d)) ~ w + Jr_inv(w) d: the form the gyro factor uses."""
    w = turn_vectors(6)[6:34]
    h = 1e-6
    numeric = np.zeros((len(w), 3, 3))
    for c in range(3):
        d = np.zeros(3)
        d[c] = h
        numeric[:, :, c] = (so3.log(so3.exp(w) @ so3.exp(d)) - so3.log(so3.exp(w) @ so3.exp(-d))) / (2 * h)
    assert np.allclose(so3.right_jacobian_inv(w), numeric, atol=1e-6)


def test_project_gives_a_rotation() -> None:
    rng = np.random.default_rng(7)
    R = so3.exp(rng.normal(size=(9, 3))) + rng.normal(size=(9, 3, 3)) * 1e-5
    fixed = so3.project(R)
    assert np.allclose(fixed @ np.swapaxes(fixed, -1, -2), np.eye(3), atol=1e-12)
    assert np.allclose(np.linalg.det(fixed), 1.0)
    assert np.allclose(fixed, R, atol=1e-4)


def test_angle_between() -> None:
    R1 = so3.exp(np.array([0.2, -0.4, 0.9]))
    R2 = R1 @ so3.exp(np.array([0.0, 0.0, 0.7]))
    assert np.isclose(so3.angle_between(R1, R2), 0.7)
    assert np.isclose(so3.angle_between(R1, R1), 0.0, atol=1e-7)


def test_align_vectors_finds_a_known_rotation() -> None:
    rng = np.random.default_rng(8)
    R = so3.exp(np.array([0.5, -1.1, 0.3]))
    a = rng.normal(size=(12, 3))
    b = a @ R.T
    assert np.allclose(so3.align_vectors(a, b), R, atol=1e-12)
    assert np.allclose(so3.align_vectors(a, b, weights=rng.uniform(0.5, 2.0, size=12)), R, atol=1e-12)
