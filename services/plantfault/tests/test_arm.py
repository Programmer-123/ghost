"""The arm and the faults: each fault costs score, its fix wins it back, an unneeded fix hurts. Owner: aryan."""

from __future__ import annotations

import numpy as np

from plantfault import arm, faults
from plantfault import params as P


def _players(n: int = 40):
    return arm.draw_players(np.random.default_rng(5), n)


def test_the_usual_swing_hits_its_own_target() -> None:
    pl = _players()
    heading, target = arm.usual(pl)
    out = arm.simulate(pl, heading)
    assert np.allclose(arm.shot_score(out, target), out["ball_speed_mps"])
    assert np.all((20 < out["ball_speed_mps"]) & (out["ball_speed_mps"] < 45))


def test_every_fault_costs_score_and_its_fix_wins_some_back() -> None:
    pl = _players()
    for j, f in enumerate(P.FAULTS):
        sev = np.zeros((40, len(P.FAULTS)))
        sev[:, j] = 1.0
        _, clean = faults.outcomes(pl, np.zeros_like(sev))
        _, bad = faults.outcomes(pl, sev)
        assert np.mean(clean - bad) > 1.0, f
        g = faults.gains(pl, sev)
        assert np.mean(g[:, P.FIXES.index(P.FIX_FOR[f])]) > 1.0, f
        assert np.all(g[:, P.FIXES.index(P.NO_CHANGE)] == 0.0)


def test_an_unneeded_fix_makes_a_good_swing_worse() -> None:
    g = faults.gains(_players(), np.zeros((40, len(P.FAULTS))))
    assert np.all(g[:, :-1].mean(axis=0) < 0)


def test_the_flight_matches_a_drag_free_projectile_when_drag_is_tiny() -> None:
    h, v, el = np.array([0.8]), np.array([10.0]), np.array([20.0])
    y, x = arm.fly(h, v, el, np.array([0.0]))
    t = P.WALL_DISTANCE_M / (10 * np.cos(np.radians(20)))
    no_drag = 0.8 + 10 * np.sin(np.radians(20)) * t - 0.5 * P.G * t * t
    assert abs(x[0]) < 1e-9 and y[0] < no_drag and no_drag - y[0] < 0.25
