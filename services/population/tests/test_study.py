"""The January study's analysis: the rule, the curves' reading, and R."""

from __future__ import annotations

import math

import numpy as np
import pytest

from population import power, study
from population import simulate as sim


def test_the_rule_was_written_on_7_december_and_reads_as_the_spec():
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
