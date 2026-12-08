"""The January study's analysis: the rule, the curves' reading, and R."""

from __future__ import annotations

import math

import numpy as np
import pytest

from population import power, study
from population import simulate as sim


def test_the_rule_is_dated_7_december_and_reads_as_the_spec():
    assert study.DATE_FIXED == "2026-12-07"
    assert (study.GO_AT, study.NO_GO_AT, study.INTERVAL, study.THRESHOLD) == (0.5, 0.8, 0.8, 0.7)
    assert study.decide(0.5, 0.99) == study.GO
    assert study.decide(0.5, 1.0) == study.INCONCLUSIVE  # the interval must exclude 1
    assert study.decide(0.51, 0.6) == study.INCONCLUSIVE
    assert study.decide(0.8, 0.9) == study.NO_GO
    assert study.decide(1.4, math.inf) == study.NO_GO
    assert study.decide(math.nan, 0.1) == study.INCONCLUSIVE
    many = study.decide_many(np.array([0.3, 0.5, 0.6, 0.9, np.nan]), np.array([0.9, 1.2, 0.9, 1.5, 0.2]))
    assert many.tolist() == [0, 2, 2, 1, 2]
    assert "2026-12-07" in study.rule_text()


def test_isotonic_and_first_reach():
    y = np.array([0.1, 0.5, 0.4, 0.8, 0.75, 0.9])
    iso = study.isotonic(y)
    assert np.all(np.diff(iso) >= -1e-12)
    assert iso.mean() == pytest.approx(y.mean())
    grid = (0, 10, 20, 30)
    assert study.first_reach(np.array([0.0, 0.5, 0.9, 1.0]), grid) == pytest.approx(15.0)
    assert study.first_reach(np.array([0.8, 0.9, 0.9, 1.0]), grid) == 0.0
    assert math.isinf(study.first_reach(np.array([0.1, 0.2, 0.3, 0.4]), grid))


def test_ratio_bounds():
    r = study.ratio(np.array([10.0, 10.0, np.inf, np.inf]), np.array([20.0, np.inf, 20.0, np.inf]), 100.0)
    assert r[0] == pytest.approx(0.5) and r[1] == pytest.approx(0.1) and r[2] == pytest.approx(5.0)
    assert math.isnan(r[3])


def test_estimate_on_planted_curves_gives_go_and_no_go():
    grid = (0, 10, 20, 40)
    rng = np.random.default_rng(0)
    fast = np.tile([0.2, 0.8, 0.9, 0.95], (8, 1)) + 0.01 * rng.normal(size=(8, 4))
    slow = np.tile([0.0, 0.3, 0.75, 0.9], (8, 1)) + 0.01 * rng.normal(size=(8, 4))
    est = study.estimate(fast, slow, grid, rng, bootstraps=200)
    assert float(est.r) < 0.5 and study.words(est.decision) == study.GO
    est2 = study.estimate(slow, slow + 0.001, grid, rng, bootstraps=200)
    assert study.words(est2.decision) == study.NO_GO


def test_fold_priors_and_accuracy_curves_run_on_a_small_mock_study():
    a = sim.anchor()
    rng = np.random.default_rng(1)
    d = sim.draw_study(power.world_at(1.0, a), 2, 4, 60, rng)
    prior = study.fold_priors(study.sums_of_stack(d.X, d.Y))
    assert prior.m0.shape == (2, 4, 2, 10)
    grid = study.grid_for(50, (0, 3, 10, 30, 50))
    aw, ao = study.accuracy_curves(d.X, d.Y, d.block, d.codes, prior, grid, rng, reshuffles=2)
    assert aw.shape == ao.shape == (2, 4, len(grid))
    assert np.all((aw >= 0) & (aw <= 1)) and np.all(ao[..., 0] == 0)  # own data: no answer at 0 hits
    with pytest.raises(study.StudyError):
        study.fold_priors(study.sums_of_stack(d.X[:, :2], d.Y[:, :2]))


@pytest.mark.parametrize("h", [0.0, 0.3])
def test_held_out_players_hits_cannot_move_their_own_folds_prior(h):
    """Change only player 0's hits (a lot): fold 0's prior (fitted on players 1..) must not move at all, while
    other folds, which do see player 0, must. The old warm start from the all-players fit moved it by up to 14%
    of a prior sd at h <= 0.3."""
    a = sim.anchor()
    rng = np.random.default_rng([4242, int(h * 1000)])
    d = sim.draw_study(power.world_at(h, a), 1, 6, 60, rng)
    X, Y = d.X[0], d.Y[0]
    X2, Y2 = X.copy(), Y.copy()
    Y2[0] = Y2[0] + 0.5 * rng.normal(size=Y2[0].shape) + np.array([0.3, -0.4])
    X2[0] = X2[0][::-1]
    p1, p2 = study.fold_priors(study.sums_of_stack(X, Y)), study.fold_priors(study.sums_of_stack(X2, Y2))
    # the sums come in the whole study's units (player 0 included), re-standardised over the rest in each fold:
    # the same numbers up to rounding, which EM's steps carry to about 1e-8, so the bar is 1e-6, not 0
    sd = np.sqrt(np.diagonal(p1.S0[0], axis1=-2, axis2=-1))
    assert np.max(np.abs(p1.m0[0] - p2.m0[0]) / sd) < 1e-6
    assert np.max(np.abs(np.sqrt(np.diagonal(p2.S0[0], axis1=-2, axis2=-1)) / sd - 1.0)) < 1e-6
    assert np.max(np.abs(p1.m0[1:] - p2.m0[1:])) > 1e-4  # the folds that see player 0 do move
    assert p1.max_decrease <= 1e-9 and p1.unconverged == 0
