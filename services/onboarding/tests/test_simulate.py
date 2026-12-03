"""The MOCK simulator: flight, determinism, aim and worlds. Owner: aryan."""

from __future__ import annotations

import numpy as np
import pytest

from coach.rules_fix import fly_to_front_wall
from onboarding import simulate
from onboarding.plan import wall_target


def test_flight_matches_the_repo_flight_within_a_millimetre():
    rng = np.random.default_rng(3)
    p0 = np.column_stack([rng.uniform(0.5, 2.0, 6), rng.uniform(0.4, 0.9, 6), rng.uniform(4.0, 6.0, 6)])
    speed, elev, az = rng.uniform(30, 50, 6), rng.uniform(4, 14, 6), rng.uniform(-5, 5, 6)
    many = simulate.fly_many(p0, speed, elev, az)
    for i in range(6):
        assert np.abs(many[i] - fly_to_front_wall(p0[i], speed[i], elev[i], az[i])).max() < 1e-3


def test_the_same_seed_gives_the_same_player_and_day():
    a = simulate.play_day(simulate.draw_player(4, seed=1))
    b = simulate.play_day(simulate.draw_player(4, seed=1))
    c = simulate.play_day(simulate.draw_player(5, seed=1))
    assert [r["wall_y_m"] for r in a.rows] == [r["wall_y_m"] for r in b.rows]
    assert [r["wall_y_m"] for r in a.rows] != [r["wall_y_m"] for r in c.rows]


def test_the_usual_swing_lands_on_the_target_plus_the_aim_bias():
    p = simulate.draw_player(2)
    day = simulate.play_day(p, per_block=40)
    tx, ty = wall_target(day.geometry)
    normal = [r for r in day.rows if r["block"] == "normal"]
    assert abs(np.mean([r["wall_y_m"] for r in normal]) - (ty + p.aim[1])) < 0.1
    assert abs(np.mean([r["wall_x_m"] for r in normal]) - (tx + p.aim[0])) < 0.1


def test_worlds_change_only_their_own_thing():
    std, noise = simulate.draw_player(1, world="standard"), simulate.draw_player(1, world="watch-noise")
    assert noise.slopes["elev_per_roll"] == 0.0 < std.slopes["elev_per_roll"]
    assert std.means == noise.means
    null, day = simulate.play_day(simulate.draw_player(1, world="null")), simulate.play_day(std)
    assert sorted(r["wall_y_m"] for r in null.rows) == sorted(r["wall_y_m"] for r in day.rows)
    assert [r["wall_y_m"] for r in null.rows] != [r["wall_y_m"] for r in day.rows]


def test_every_day_is_mock_and_two_days_are_two_sessions():
    _, d1, d2 = simulate.player_days(0)
    assert d1.mock and d2.mock and d1.session != d2.session
    with pytest.raises(simulate.SimulationError):
        simulate.draw_player(0, world="moon")
