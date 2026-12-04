"""The simulator's many-ball flight against the repo's own, ball for ball. Owner: aryan."""

from __future__ import annotations

import numpy as np

from coach.rules_fix import fly_to_front_wall
from mechanics.flight import fly_many, launch_directions
from mechanics.scatter_sim import FLIGHT_DT_S
from physics.ball import launch_direction


def balls(m: int = 8):
    rng = np.random.default_rng(0)
    p0 = np.column_stack([rng.normal(5.4, 0.1, m), rng.normal(0.6, 0.05, m), rng.normal(5.0, 0.15, m)])
    return p0, rng.normal(42, 4, m), rng.normal(9, 2, m), rng.normal(1, 2, m)


def test_same_wall_point_as_the_repo_flight():
    p0, speed, elev, az = balls()
    ours = fly_many(p0, speed, elev, az)
    theirs = np.array([fly_to_front_wall(p0[i], speed[i], elev[i], az[i]) for i in range(len(p0))])
    assert np.abs(ours - theirs).max() < 1e-12


def test_the_simulator_step_moves_the_wall_point_by_microns():
    p0, speed, elev, az = balls()
    assert np.abs(fly_many(p0, speed, elev, az, dt=FLIGHT_DT_S) - fly_many(p0, speed, elev, az)).max() < 1e-4


def test_launch_directions_match_the_repo():
    assert np.allclose(launch_directions(np.array([9.0, -3.0]), np.array([1.5, -20.0])),
                       [launch_direction(9.0, 1.5), launch_direction(-3.0, -20.0)])


def test_a_ball_that_never_reaches_the_wall_is_nan():
    out = fly_many(np.array([[3.0, 0.5, 5.0]]), np.array([20.0]), np.array([0.0]), np.array([180.0]))
    assert np.isnan(out).all()
