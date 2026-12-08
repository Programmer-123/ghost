"""Tests for causal.calib: the calibration slope, the permutation tests and the verdict. Owner: aryan."""

from __future__ import annotations

import numpy as np
import pytest

from causal import calib
from causal.core import CausalError


def test_slope_line_with_session_intercepts():
    pred = np.array([1.0, 2.0, 3.0, 10.0, 11.0, 12.0])
    obs = 0.5 * pred + np.array([0, 0, 0, 7.0, 7.0, 7.0]) + np.array([0.01, -0.02, 0.01, 0.01, -0.02, 0.01])
    line = calib.slope_line(pred, obs, np.array([0, 0, 0, 1, 1, 1]))
    assert line["slope"] == pytest.approx(0.5, abs=0.02) and line["dof"] == 3
    assert line["low"] < 0.5 < line["high"]
    assert calib.slope_line(pred[:2], obs[:2], np.zeros(2))["slope"] is None


def test_permutation_p_exact_and_monte_carlo():
    pred = np.arange(6.0)
    p, how = calib.permutation_p(pred, pred.copy(), np.zeros(6))
    assert p == pytest.approx(1.0 / 720.0) and "720" in how
    p_rev, _ = calib.permutation_p(pred, -pred, np.zeros(6))
    assert p_rev == pytest.approx(1.0)
    p_mc, how_mc = calib.permutation_p(np.arange(12.0), np.arange(12.0), np.repeat([0, 1], 6), draws=999)
    assert p_mc == pytest.approx(1.0 / 1000.0) and "999" in how_mc


def test_refit_p_counts_the_real_deal():
    pred, obs = np.arange(4.0), np.arange(4.0)
    deals = np.array([[3.0, 2.0, 1.0, 0.0], [0.0, 1.0, 2.0, 3.0], [1.0, 0.0, 3.0, 2.0]])
    p = calib.refit_p(pred, obs, np.zeros(4), np.tile(pred, (3, 1)), deals)
    assert p == pytest.approx((1 + 1) / 4)  # one of three deals is as correlated as the real one


def test_summarise_and_verdict_branches():
    pred = np.linspace(-1, 1, 8)
    good = calib.summarise(pred, pred + 0.01 * np.sin(np.arange(8)), np.zeros(8), draws=999, fitted=False)
    assert good["available"] and good["p_above_zero"] < 0.05 and good["verdict"].startswith("supported")
    weak = calib.summarise(pred, 0.1 * pred + 0.01 * np.cos(np.arange(8)), np.zeros(8), draws=999, fitted=False)
    assert weak["verdict"].startswith("not supported")
    flat = calib.summarise(pred, np.cos(3 * np.arange(8.0)), np.zeros(8), draws=999, fitted=False)
    assert flat["verdict"].startswith(("undecided", "not supported"))
    few = calib.summarise(pred[:2], pred[:2], np.zeros(2))
    assert not few["available"] and calib.verdict(few) == "no verdict"


def test_model_shifts_track_the_planted_shifts(causal_hits):
    hits, tr = causal_hits
    ms = calib.model_shifts(hits, "wall_y_m", ranges=True, deals=19, seed=0)
    assert len(ms.blocks) == 8 and not ms.skipped
    assert ms.predicted_deals.shape == (19, 8) and ms.observed_deals.shape == (19, 8)
    k = hits.outcomes.index("wall_y_m")
    truth = tr.outcome_shift[list(ms.blocks), k]
    big = np.abs(truth) > 0.1  # the open and closed blocks
    assert np.all(np.sign(ms.predicted[big]) == np.sign(truth[big]))
    assert np.all(ms.low <= ms.predicted) and np.all(ms.predicted <= ms.high)
    assert np.all(ms.high_balls - ms.low_balls >= ms.high - ms.low)
    line = calib.slope_line(ms.predicted, ms.observed, np.zeros(8))
    assert 0.6 < line["slope"] < 1.4


def test_require_blocks(causal_hits):
    hits, _ = causal_hits
    from dataclasses import replace
    with pytest.raises(CausalError):
        calib.require_blocks(replace(hits, kinds=tuple("normal" for _ in hits.kinds)))


def test_grid_edge_words():
    from model.learners import GP
    assert calib.grid_edge(GP.LENGTHS[2] * 3.0, GP.NOISES[2], 9) == ""
    assert calib.grid_edge(GP.LENGTHS[-1] * 3.0, GP.NOISES[0], 9) == "length at its ceiling, noise share at its floor"


def test_ranges_do_not_change_the_prediction(default_hits):
    hits, _ = default_hits
    a = calib.model_shifts(hits, "wall_x_m", ranges=True, deals=5, seed=1)
    b = calib.model_shifts(hits, "wall_x_m", ranges=False, deals=5, seed=1)
    np.testing.assert_allclose(a.predicted, b.predicted, rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(a.predicted_deals, b.predicted_deals, rtol=1e-12)
    assert np.all(np.isnan(b.low)) and np.all(np.isfinite(a.low))
