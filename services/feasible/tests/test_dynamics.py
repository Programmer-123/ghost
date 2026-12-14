"""Tests for feasible.dynamics against textbook formulas and conservation laws. Owner: aryan."""

from __future__ import annotations

import numpy as np
import pytest

from feasible import dynamics
from feasible.core import FeasibleError


def two_link_textbook(m1, m2, l1, c1, c2, I1, I2, q, qd, qdd):
    """The planar two-link arm's joint torques as printed in robotics textbooks (I about each centre of mass)."""
    q2, qd1, qd2 = q[:, 1], qd[:, 0], qd[:, 1]
    h = m2 * l1 * c2
    M11 = I1 + I2 + m1 * c1 ** 2 + m2 * (l1 ** 2 + c2 ** 2 + 2 * l1 * c2 * np.cos(q2))
    M12 = I2 + m2 * (c2 ** 2 + l1 * c2 * np.cos(q2))
    M22 = I2 + m2 * c2 ** 2
    t1 = M11 * qdd[:, 0] + M12 * qdd[:, 1] - h * np.sin(q2) * (2 * qd1 * qd2 + qd2 ** 2)
    t2 = M12 * qdd[:, 0] + M22 * qdd[:, 1] + h * np.sin(q2) * qd1 ** 2
    return np.stack([t1, t2], axis=1)


def test_inverse_dynamics_matches_the_textbook_two_link_arm():
    rng = np.random.default_rng(0)
    m1, m2, l1, c1, c2, I1, I2 = 2.0, 1.2, 0.3, 0.14, 0.12, 0.02, 0.011
    seg = dynamics.from_params(np.array([l1, 0.25, 0.1, 0.1]), np.array([m1, m2, 0.0, 0.0]),
                               np.array([c1, c2, 0.0, 0.0]), np.array([I1, I2, 0.0, 0.0]))
    q, qd, qdd = (np.c_[rng.normal(0, 1, (50, 2)), np.zeros((50, 2))] for _ in range(3))
    tau = dynamics.inverse(seg, q, qd, qdd)
    want = two_link_textbook(m1, m2, l1, c1, c2, I1, I2, q, qd, qdd)
    assert np.allclose(tau[:, :2], want, rtol=1e-10, atol=1e-10)
    assert np.allclose(tau[:, 2:], 0.0)


def _seg():
    return dynamics.build(np.array([0.19, 0.29, 0.26, 0.09]), 0.5, 70.0)


def test_with_no_torque_the_chain_keeps_its_kinetic_energy():
    seg = _seg()
    t = np.linspace(0.0, 0.3, 301)
    q, qd = dynamics.forward(seg, np.array([0.0, 2.0, 1.0, 0.5]), np.array([3.0, -2.0, 4.0, 1.0]),
                             lambda _t: np.zeros(4), t)
    th, thd = np.cumsum(q, axis=1), np.cumsum(qd, axis=1)
    diff = th[:, :, None] - th[:, None, :]
    T = 0.5 * np.einsum("nk,kl,nkl,nl->n", thd, seg.A, np.cos(diff), thd)
    assert np.ptp(T) < 1e-6 * T.mean()


def test_the_work_of_the_joint_powers_equals_the_change_in_kinetic_energy():
    seg = _seg()
    t = np.linspace(0.0, 0.3, 3001)

    def torque(x):
        return np.array([20.0, -5.0, -4.0, -0.5]) * np.exp(-0.5 * ((x - 0.15) / 0.04) ** 2)

    q, qd = dynamics.forward(seg, np.array([-0.8, 2.4, 1.4, 1.0]), np.zeros(4), torque, t)
    tau = np.stack([torque(x) for x in t])
    work = np.trapezoid(np.sum(tau * qd, axis=1), t)
    th, thd = np.cumsum(q, axis=1), np.cumsum(qd, axis=1)
    diff = th[-1][:, None] - th[-1][None, :]
    T_end = 0.5 * thd[-1] @ (seg.A * np.cos(diff)) @ thd[-1]
    assert work == pytest.approx(T_end, rel=1e-4)


def test_q_and_angles_go_back_and_forth():
    ang = {"shoulder_turn": np.array([10.0]), "shoulder": np.array([40.0]), "elbow": np.array([100.0]),
           "wrist": np.array([150.0])}
    back = dynamics.from_q(dynamics.to_q(ang))
    assert all(np.allclose(back[k], ang[k]) for k in ang)


def test_bad_segments_are_refused():
    with pytest.raises(FeasibleError):
        dynamics.build(np.array([0.19, -0.29, 0.26, 0.09]), 0.5, 70.0)
    with pytest.raises(FeasibleError):
        dynamics.build(np.array([0.19, 0.29, 0.26, 0.09]), 0.5, 5.0)
