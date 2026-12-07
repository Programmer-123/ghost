"""The chain simulator's own truth: planted rates, an exact split and a MOCK swing file. Owner: aryan."""

from __future__ import annotations

import math

import numpy as np
import pytest

from mechanics import chain_sim as cs
from physics.skeleton import L_HIP, R_HIP


def test_a_course_peaks_where_and_as_high_as_planted():
    c = cs.Course(-30.0, 60.0, -0.05, 0.03)
    t = np.linspace(-0.2, 0.1, 30001)
    rate = c.rate(t)
    assert t[int(np.argmax(rate))] == pytest.approx(-0.05, abs=2e-5)
    assert math.degrees(rate.max()) == pytest.approx(c.peak_rate_dps, rel=1e-6)
    assert np.allclose(np.gradient(c.angle(t), t), rate, atol=1e-3)


def test_the_true_split_adds_up_and_uses_the_planted_turns():
    truth = cs.true_split(cs.RIGID)
    assert sum(truth["mps"].values()) == pytest.approx(truth["hand_speed_mps"], rel=1e-12)
    assert sum(truth["lever_percent"].values()) == pytest.approx(100.0, abs=1e-9)
    assert abs(truth["mps"]["rest"]) < 1e-6  # a rigid chain: no shoulder motion beyond the two turns
    w_p, _ = cs.true_rates(cs.RIGID, np.array([0.0]))
    assert w_p[0, 1] == pytest.approx(cs.RIGID.yaw.rate(np.array([0.0]))[0])


def test_the_velocities_match_a_finite_difference():
    t = np.array([-0.05])
    vel = cs.chain_velocities(cs.RIGID, t)
    h = 1e-6
    a, b = cs.chain_points(cs.RIGID, t - h), cs.chain_points(cs.RIGID, t + h)
    assert np.allclose(vel["wrist"], (b["wrist"] - a["wrist"]) / (2 * h), atol=1e-5)


def test_the_nominal_swing_runs_hips_out_to_the_hand():
    order = cs.true_order(cs.RIGID)
    assert order[:3] == ["pelvis_turn", "thorax_turn", "upper_arm_speed"]


def test_the_population_is_seeded():
    a, b = cs.population(7, 3), cs.population(7, 3)
    assert a == b and a != cs.population(8, 3)


def test_the_swing_file_is_mock_hip_centred_and_mirrors_back():
    t = cs.frame_times(240.0)
    swing = cs.swing_file(cs.RIGID, t, t_contact_s=1.5)
    assert swing["metadata"]["label"] == "MOCK" and swing["metadata"]["synthetic"] is True
    J = np.array(swing["frames"][10]["joints"])
    assert np.allclose((J[L_HIP] + J[R_HIP]) / 2, 0.0, atol=1e-12)
    assert swing["frames"][swing["contactFrame"]]["t"] == pytest.approx(1.5)
    left = cs.mirror_swing(swing)
    assert left["metadata"]["hand"] == "L" and swing["metadata"]["hand"] == "R"
    assert cs.mirror_swing(left) == swing


def test_noise_is_three_times_larger_in_depth():
    rng = np.random.default_rng(0)
    J = np.zeros((4000, 33, 3))
    sd = cs.add_noise(J, rng, sigma_m=0.005).std(axis=(0, 1))
    assert sd[2] / sd[0] == pytest.approx(3.0, rel=0.05)
