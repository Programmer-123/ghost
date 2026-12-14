"""Leave one player out: the held-out player never touches their fold's fit; the curves and "worth N hits"."""

from __future__ import annotations

import math

import numpy as np
import pytest

from population import curves, model
from population import simulate as sim

GRID = (0, 3, 5, 10, 20, 40)


def _pop(world: sim.World, P: int, hits: int, seed: int) -> sim.Population:
    return sim.draw(world, P, hits, np.random.default_rng(seed))


def test_crossing_interpolates_and_never_extrapolates():
    grid = (0, 3, 10, 20)
    n, how = curves.crossing(np.array([np.nan, 1.0, 0.6, 0.4]), grid, 0.5)
    assert how == "interpolated" and n == pytest.approx(15.0)
    n, how = curves.crossing(np.array([np.nan, 0.4, 0.3, 0.2]), grid, 0.5)
    assert how == "at or before the first point" and n == 3.0
    n, how = curves.crossing(np.array([np.nan, 1.0, 0.9, 0.8]), grid, 0.5)
    assert how == "never" and math.isinf(n)
    n, _ = curves.crossing(np.array([np.nan, 1.0, 0.45, 0.55]), grid, 0.5)  # made non-increasing first
    assert n <= 10.0


def test_the_held_out_player_never_touches_their_fold():
    world = sim.body_world(0.6, metrics=2, seed=1)
    pop = _pop(world, 6, 50, seed=2)
    M = pop.Z[:, 1:]
    a = curves.lopo_arrays(pop.X, pop.y, M, GRID, test=10)
    y2, M2 = pop.y.copy(), M.copy()
    y2[0] += 5.0 * np.random.default_rng(9).normal(size=y2.shape[1])
    M2[0] = [9.0, -9.0]
    b = curves.lopo_arrays(pop.X, y2, M2, GRID, test=10)
    # fold 0 holds player 0 out: the same answer up to where the batched fit stops (all folds stop together)
    assert np.allclose(a.W[0], b.W[0], atol=1e-5) and np.allclose(a.tau2[0], b.tau2[0], atol=1e-5)
    assert not np.allclose(a.W[1], b.W[1], atol=1e-3)  # player 0 is in every other fold


def test_table_folds_fit_the_scaler_on_the_other_players_only():
    rng = np.random.default_rng(4)
    players = []
    for i in range(4):
        X = rng.normal(size=(40, 3)) + i
        y = X @ (np.array([1.0, -0.5, 0.3]) + 0.3 * rng.normal(size=3)) + 0.2 * rng.normal(size=40)
        players.append(curves.Player(f"p{i}", X, y, np.array([1.7 + 0.1 * i]), "MOCK"))
    cv, folds = curves.lopo_players(players, GRID, 0.25, np.random.default_rng(0))
    shifted = [curves.Player(p.name, p.X * (3.0 if i == 0 else 1.0), p.y, p.metrics, "MOCK")
               for i, p in enumerate(players)]
    cv2, _ = curves.lopo_players(shifted, GRID, 0.25, np.random.default_rng(0))
    assert np.allclose(cv.tau2[0], cv2.tau2[0]) and np.allclose(cv.W[0], cv2.W[0])  # fold 0 never saw player 0
    assert not np.allclose(cv.W[1], cv2.W[1], atol=1e-3)  # the other folds did
    assert folds[0]["train_players"] == 3 and not folds[0]["body_metrics_used"]
    assert cv.label == "MOCK" and np.isfinite(cv.err["own"][:, 1:5]).all()  # 30 pool hits: no answer at 40


def test_related_players_the_prior_helps_and_the_curves_meet():
    cv = curves.lopo_arrays(*_xy(sim.related_world(), 12, 70, 5), None, GRID, test=20)
    assert cv.median("prior_own")[0] < cv.median("own")[1]  # the prior alone beats 3 own hits
    assert cv.median("prior_own")[-1] == pytest.approx(cv.median("own")[-1], rel=0.15)
    w = curves.worth(cv, np.random.default_rng(1), bootstraps=50)
    assert w.how == "interpolated" and 3 < w.n < 40 and w.lo <= w.n <= w.hi
    assert cv.max_decrease <= 1e-9


def _xy(world: sim.World, P: int, hits: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    pop = _pop(world, P, hits, seed)
    return pop.X, pop.y


def test_u4_small_unrelated_players_the_prior_does_no_harm():
    cv = curves.lopo_arrays(*_xy(sim.unrelated_world(), 12, 70, 6), None, GRID, test=20)
    ratio = curves.nanmedian(cv.err["prior_own"] / cv.err["own"], axis=0)[1:]
    assert np.all(ratio <= 1.02)


def test_u3_small_predictive_interval_covers_about_80_percent():
    cv = curves.lopo_arrays(*_xy(sim.related_world(), 20, 80, 7), None, GRID, test=40)
    cov = np.nanmean(cv.coverage, axis=0)
    assert np.all((cov > 0.7) & (cov < 0.9))


def test_u9_small_noise_metrics_are_shrunk_towards_zero():
    world = sim.World(W=np.concatenate([sim.related_world().W, np.zeros((10, 3))], axis=1), tau=np.full(10, 0.15))
    pop = _pop(world, 15, 40, seed=8)
    Z = np.concatenate([np.ones((15, 1)), (pop.Z[:, 1:] - pop.Z[:, 1:].mean(0)) / pop.Z[:, 1:].std(0)], axis=1)
    st = sim.stats_of(pop)
    shrunk = model.fit(st, Z, shrink=True, accelerate=True, tol=1e-9, max_steps=2000)
    plain = model.fit(st, Z, shrink=False, accelerate=True, tol=1e-9, max_steps=2000)
    assert np.linalg.norm(shrunk.W[:, 1:]) < 0.5 * np.linalg.norm(plain.W[:, 1:])


def test_bad_grids_are_refused():
    X, y = _xy(sim.related_world(), 4, 12, 9)
    with pytest.raises(curves.CurvesError):
        curves.lopo_arrays(X, y, None, (3, 5), test=4)
    with pytest.raises(curves.CurvesError):
        curves.lopo_arrays(X[:2], y[:2], None, GRID, test=4)
