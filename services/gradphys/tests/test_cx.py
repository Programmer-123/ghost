"""The complex-safe copies equal the repo's own impact rule and flight on real input. Owner: aryan."""

from __future__ import annotations

import numpy as np
import pytest

from coach.rules_fix import fly_to_front_wall
from gradphys import cx
from mechanics.flight import fly_many
from physics.ball import ball_speed_from_racket, launch_direction
from racket.ball import launch_of, strike

LAUNCHES = [(33.0, 8.0, -1.5), (25.0, 3.0, 4.0), (40.0, 12.0, 0.0), (18.0, 20.0, -10.0)]
P0 = np.array([5.4, 0.6, 7.0])


@pytest.mark.parametrize("speed,elev,az", LAUNCHES)
def test_flight_equals_the_coachs_flight(speed, elev, az):
    ref = fly_to_front_wall(P0, speed, elev, az)
    got = cx.fly_to_wall(P0[None], speed * cx.launch_direction(np.array([elev]), np.array([az])))[0]
    assert np.max(np.abs(got - ref)) <= 1e-12


def test_flight_equals_mechanics_batched_flight():
    sp, el, az = (np.array(c) for c in zip(*LAUNCHES))
    ref = fly_many(np.repeat(P0[None], len(sp), 0), sp, el, az)
    got = cx.fly_to_wall(np.repeat(P0[None], len(sp), 0), sp[:, None] * cx.launch_direction(el, az))
    assert np.max(np.abs(got - ref)) <= 1e-12


def test_launch_direction_strike_and_launch_of_equal_the_repos():
    rng = np.random.default_rng(7)
    for _ in range(20):
        el, az = rng.uniform(-20, 40), rng.uniform(-30, 30)
        assert np.max(np.abs(cx.launch_direction(np.array(el), np.array(az)) - launch_direction(el, az))) <= 1e-15
        v_cp = np.array([rng.normal(0, 2), rng.normal(0, 2), -rng.uniform(15, 30)])
        n = np.array([rng.normal(0, 0.2), rng.normal(0, 0.2), -1.0])
        v_in = rng.normal(0, 1.5, 3)
        out = cx.strike(v_in, v_cp, n)
        assert np.max(np.abs(out - strike(v_in, v_cp, n))) <= 1e-12
        assert np.max(np.abs(cx.launch_of(out) - launch_of(out))) <= 1e-12


def test_a_square_hit_on_a_ball_at_rest_is_the_repos_speed_rule():
    v = np.array([0.4, 1.0, -24.0])
    out = cx.strike(np.zeros(3), v, v / np.linalg.norm(v))
    assert abs(np.linalg.norm(out) - ball_speed_from_racket(float(np.linalg.norm(v)))) <= 1e-12


def test_complex_step_through_the_flight_matches_a_central_difference():
    h = 1e-30
    v = 33.0 * cx.launch_direction(np.array([8.0 + 1j * h]), np.array([-1.5]))
    cs = cx.fly_to_wall(P0[None], v)[0].imag / h
    d = 1e-6
    fd = (fly_to_front_wall(P0, 33.0, 8.0 + d, -1.5) - fly_to_front_wall(P0, 33.0, 8.0 - d, -1.5)) / (2 * d)
    assert abs(cs[1] - fd[1]) <= 1e-7 * abs(fd[1])
    assert cs[1] > 0.05  # one degree up raises the wall point by several cm


def test_a_ball_launched_away_from_the_wall_never_arrives():
    got = cx.fly_to_wall(P0[None], np.array([[0.0, 2.0, 5.0]]))
    assert np.all(np.isnan(got))
    assert cx.crossing_steps(P0[None], np.array([[0.0, 2.0, 5.0]]))[0] == -1
