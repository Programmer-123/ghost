"""Tests for causal.stats: shifts, drift, the two slopes and the noise fix, on arrays with known answers. Owner: aryan."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import stats as st

from causal import stats as cs
from causal.core import CausalError


def _blocks(nb=5, each=10):
    return np.repeat(np.arange(nb), each)


def test_block_means_and_vars():
    block = np.array([0, 0, 1, 1, 1])
    V = np.array([1.0, 3.0, 2.0, 4.0, 6.0])
    means, counts = cs.block_means(V, block, 3)
    assert means[:2, 0].tolist() == [2.0, 4.0] and np.isnan(means[2, 0]) and counts.tolist() == [2, 3, 0]
    assert cs.block_vars(V, block, 3)[:2, 0].tolist() == [2.0, 4.0]


def test_shift_contrasts_remove_a_straight_drift_exactly():
    times = np.arange(5.0)
    counts = np.full(5, 10.0)
    means = 2.0 + 0.3 * times
    means[2] += 1.0  # only block 2 was moved
    C = cs.shift_contrasts(times, counts, [0, 4])
    np.testing.assert_allclose(C @ means, [0, 0, 1.0, 0, 0], atol=1e-12)
    flat = cs.shift_contrasts(times, counts, [0, 4], drift=False)
    np.testing.assert_allclose((flat @ means)[2], 1.0 + 0.3 * 2 - 0.3 * 2, atol=1e-12)
    with pytest.raises(CausalError):
        cs.baseline_weights(times, counts, [])


def test_hit_noise_se_matches_the_sum_formula():
    C = np.array([[1.0, -0.5, -0.5]])
    var = np.array([[4.0], [1.0], [9.0]])
    counts = np.array([4.0, 1.0, 9.0])
    assert cs.hit_noise_se(C, var, counts)[0, 0] == pytest.approx(np.sqrt(1.0 + 0.25 + 0.25))


def test_block_noise_reading_two_normals():
    means = np.array([[0.0], [5.0], [2.0]])
    counts = np.array([10.0, 10.0, 10.0])
    nr = cs.block_noise_reading(means, counts, np.array([0.0, 1.0, 2.0]), [0, 2])
    assert nr.dof == 1
    assert nr.shift[1, 0] == pytest.approx(4.0)
    se = np.sqrt(2.0 * 1.5)  # gap 2: block variance gap^2 / 2 = 2, times 1 + 1/2
    assert nr.se[1, 0] == pytest.approx(se)
    assert nr.half_width[1, 0] == pytest.approx(st.t.ppf(0.9, 1) * se)


def test_drift_reads_the_normal_gap():
    means = np.array([[1.0], [9.0], [3.0]])
    var = np.ones((3, 1))
    counts = np.array([4.0, 4.0, 4.0])
    d = cs.drift(means, var, counts, np.array([0.0, 1.0, 2.0]), [0, 2])
    assert d.available and d.change[0] == pytest.approx(2.0)
    assert d.se_hit[0] == pytest.approx(np.sqrt(0.25 + 0.25))
    assert not cs.drift(means, var, counts, np.array([0.0, 1.0, 2.0]), [0]).available


def test_within_slope_ignores_block_effects():
    rng = np.random.default_rng(0)
    block = _blocks(6, 40)
    X = rng.normal(size=(240, 2)) + rng.normal(size=6)[block, None] * 5
    y = 0.7 * X[:, 0] - 0.2 * X[:, 1] + 10.0 * rng.normal(size=6)[block] + 0.01 * rng.normal(size=240)
    fit = cs.within_fit(X, y, block, 6)
    np.testing.assert_allclose(fit.coef, [0.7, -0.2], atol=0.01)
    boot = cs.within_bootstrap(fit, 50, np.random.default_rng(1))
    assert boot.shape == (50, 2) and np.all(np.abs(boot - [0.7, -0.2]) < 0.05)
    with pytest.raises(CausalError):
        cs.within_fit(X[:6], y[:6], block[:6], 6)


def test_noise_corrected_undoes_the_flattening():
    rng = np.random.default_rng(2)
    block = _blocks(10, 400)
    x = rng.normal(size=4000)
    y = 2.0 * x + 0.1 * rng.normal(size=4000)
    xm = x + 0.7 * rng.normal(size=4000)
    fit = cs.within_fit(xm[:, None], y, block, 10)
    assert fit.coef[0] == pytest.approx(2.0 / 1.49, rel=0.05)
    assert cs.noise_corrected(fit, 4000, 10, np.array([0.7]))[0] == pytest.approx(2.0, rel=0.05)
    with pytest.raises(CausalError):
        cs.noise_corrected(fit, 4000, 10, np.array([5.0]))


def test_between_fit_and_difference():
    x = np.array([0.0, 1.0, 2.0, 3.0])
    y = 1.0 + 2.0 * x + np.array([0.1, -0.1, -0.1, 0.1])
    bt = cs.between_fit(x, y, np.full(4, 5.0))
    assert bt.slope == pytest.approx(2.0) and bt.dof == 2 and bt.low < 2.0 < bt.high
    d = cs.slope_difference(bt, 2.0, 0.0)
    assert d["difference"] == pytest.approx(0.0, abs=1e-12) and d["p_equal"] == pytest.approx(1.0)
    far = cs.slope_difference(bt, 0.0, 0.01)
    assert far["p_equal"] < 0.01
    with pytest.raises(CausalError):
        cs.between_fit(x[:2], y[:2], np.ones(2))
    with pytest.raises(CausalError):
        cs.between_fit(np.ones(4), y, np.ones(4))


def test_variance_share_and_bootstrap_shapes():
    block = _blocks(2, 3)
    x = np.array([0.0, 1.0, 2.0, 10.0, 11.0, 12.0])
    assert cs.variance_share_within(x, block, 2) == pytest.approx(4.0 / (4.0 + 150.0))
    draws = cs.bootstrap_block_means(x, block, 2, 7, np.random.default_rng(0))
    assert draws.shape == (7, 2, 1) and np.all((draws[:, 1] >= 10) & (draws[:, 1] <= 12))
    lo, hi = cs.percentile_interval(np.arange(101.0))
    assert (lo, hi) == (10.0, 90.0)
