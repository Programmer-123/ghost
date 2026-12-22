"""The flight equation, batched integration and the bounce's contact (SPEC 4.5). Owner: aryan."""

from __future__ import annotations

import numpy as np
import pytest

from rallytrack import flight as fl
from rallytrack import sport as sp

T = sp.TENNIS
KD, KL = T.k_drag, T.k_lift


def test_no_drag_and_no_lift_gives_the_parabola():
    p0, v0 = np.array([[0.0, 1.0, 1.0]]), np.array([[1.0, 20.0, 4.0]])
    b = fl.integrate(p0, v0, np.zeros((1, 2)), [0.0], [1.2], 0.0, 0.0)
    t = np.linspace(0.0, 1.2, 17)
    got = b.pos(np.zeros(len(t), int), t)
    want = p0 + v0 * t[:, None] + 0.5 * fl.G_VEC * (t * t)[:, None]
    assert np.max(np.abs(got - want)) < 1e-9


def test_halving_the_step_moves_the_path_by_under_a_tenth_of_a_millimetre():
    p0, v0, c = np.array([[0.5, 0.5, 1.0]]), np.array([[-2.0, 25.0, 5.0]]), np.array([[0.25, 0.05]])
    t = np.linspace(0.0, 2.0, 41)
    a = fl.integrate(p0, v0, c, [0.0], [2.0], KD, KL).pos(np.zeros(41, int), t)
    b = fl.integrate(p0, v0, c, [0.0], [2.0], KD, KL, h_max=fl.H_MAX / 2).pos(np.zeros(41, int), t)
    assert np.max(np.linalg.norm(a - b, axis=1)) < 1e-4


def test_batched_equals_one_by_one():
    rng = np.random.default_rng(7)
    p0 = rng.normal(0, 1, (5, 3)) + [0, 5, 1]
    v0 = rng.normal(0, 3, (5, 3)) + [0, 20, 3]
    c = rng.normal(0, 0.2, (5, 2))
    D = np.array([0.8, -0.5, 1.0, 0.6, 0.9])
    t0 = np.zeros(5)
    b = fl.integrate(p0, v0, c, t0, D, KD, KL)
    for i in range(5):
        one = fl.integrate(p0[i:i + 1], v0[i:i + 1], c[i:i + 1], t0[i:i + 1], D[i:i + 1], KD, KL,
                           h_max=abs(D[i]) / int(b.n[i]) + 1e-12)
        ts = np.linspace(0.0, D[i], 7)
        assert np.allclose(b.pos(np.full(7, i), ts), one.pos(np.zeros(7, int), ts), atol=1e-9)


def test_lift_is_at_right_angles_to_the_velocity():
    rng = np.random.default_rng(11)
    v = rng.normal(0, 10, (50, 3))
    c = rng.normal(0, 0.3, (50, 2))
    lift = fl.accel(v, c, 0.0, KL) - fl.accel(v, np.zeros_like(c), 0.0, KL)
    cosang = np.sum(lift * v, axis=1) / (np.linalg.norm(lift, axis=1) * np.linalg.norm(v, axis=1))
    assert np.max(np.abs(cosang)) < 1e-9


def test_touch_down_and_lift_off_are_at_height_r_and_tc_apart():
    r, tc = T.radius_m, 0.0045
    vin, vout = np.array([[0.5, 18.0, -6.0]]), np.array([[0.4, 14.0, 4.5]])
    lo = fl.lift_off(np.array([[1.0, 20.0]]), r, vin, vout, tc)
    assert lo[0, 2] == pytest.approx(r)
    # the centre slides at the mean horizontal speed for tc
    assert np.allclose(lo[0, :2], [1.0 + tc * 0.45, 20.0 + tc * 16.0])


def test_two_no_contact_arcs_cross_1_9_ms_late_and_12_mm_low():
    t, dz = fl.contact_bias(6.0, 0.75, 0.0045)
    assert t * 1e3 == pytest.approx(1.9, abs=0.05)
    assert dz * 1e3 == pytest.approx(12.0, abs=0.5)
