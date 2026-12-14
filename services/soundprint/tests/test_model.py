"""Ridge, k-nearest neighbours, AUC and block-held-out scoring, with no leaks. Owner: aryan."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import mannwhitneyu

from soundprint import model as mdl
from soundprint import validate


def _data(seed: int, n_blocks: int = 6, per: int = 30, signal: float = 1.0):
    rng = np.random.default_rng(seed)
    n = n_blocks * per
    X = rng.normal(size=(n, 5))
    L = rng.normal(size=n)
    y = 0.03 + 0.01 * signal * X[:, 0] + 0.002 * rng.normal(size=n)
    groups = np.repeat(np.arange(n_blocks), per)
    return X, L, y, groups


def test_ridge_path_matches_the_closed_form():
    rng = np.random.default_rng(900400)
    Z = rng.normal(size=(50, 4))
    y = rng.normal(size=50)
    W, ybar = mdl.ridge_path(Z, y, (0.5, 7.0))
    for w, a in zip(W, (0.5, 7.0)):
        assert np.allclose(w, np.linalg.solve(Z.T @ Z + a * np.eye(4), Z.T @ (y - y.mean())))
    assert ybar == pytest.approx(y.mean())


def test_auc_counts_ties_half_and_matches_mann_whitney():
    assert mdl.auc(np.array([0, 0, 1, 1]), np.array([1, 2, 3, 4])) == 1.0
    assert mdl.auc(np.array([1, 1, 0, 0]), np.array([1, 2, 3, 4])) == 0.0
    assert mdl.auc(np.array([0, 1]), np.array([5, 5])) == 0.5
    rng = np.random.default_rng(900401)
    pos = rng.random(80) < 0.4
    score = np.round(rng.normal(size=80), 1)
    u = mannwhitneyu(score[pos], score[~pos]).statistic
    assert mdl.auc(pos, score) == pytest.approx(u / (pos.sum() * (~pos).sum()))
    assert np.isnan(mdl.auc(np.zeros(5, bool), np.arange(5.0)))


def test_a_planted_signal_is_recovered_and_noise_is_not():
    X, L, y, g = _data(900402)
    sc = mdl.cross_validate(X, L, y, g)
    assert sc.r2 > 0.8 and sc.auc > 0.9
    rng = np.random.default_rng(900403)
    null = mdl.cross_validate(X, L, rng.permutation(y), g)
    assert null.r2 < 0.05
    knn = mdl.cross_validate(X, L, y, g, "knn")
    assert knn.r2 > 0.3


def test_held_out_labels_never_reach_their_own_predictions():
    X, L, y, g = _data(900404)
    a = mdl.cross_validate(X, L, y, g)
    y2 = y.copy()
    y2[g == 2] = np.random.default_rng(900405).permutation(y2[g == 2]) + 0.05
    b = mdl.cross_validate(X, L, y2, g)
    assert np.array_equal(a.pred[g == 2], b.pred[g == 2])
    assert np.array_equal(a.offset[g == 2], b.offset[g == 2])
    assert not np.array_equal(a.pred[g == 0], b.pred[g == 0])  # block 2's labels do train the other folds


def test_loudness_is_removed_with_lines_fitted_on_training_rows_only():
    rng = np.random.default_rng(900406)
    L = rng.uniform(0, 20, 100)
    X = np.column_stack([0.3 * L + rng.normal(size=100), rng.normal(size=100)])
    prep = mdl.fit_prep(X[:80], L[:80])
    assert prep.b1[0] == pytest.approx(0.3, abs=0.05)
    moved = X.copy()
    moved[80:] += 100.0
    assert np.array_equal(mdl.fit_prep(moved[:80], L[:80]).b1, prep.b1)
    Z = prep.apply(X[:80], L[:80])
    assert abs(np.corrcoef(Z[:, 0], L[:80])[0, 1]) < 1e-6


def test_too_few_blocks_are_refused():
    X, L, y, g = _data(900407, n_blocks=2)
    with pytest.raises(mdl.ModelError, match="at least 3"):
        mdl.cross_validate(X, L, y, g)


def test_shuffling_within_blocks_keeps_each_blocks_labels():
    X, L, y, g = _data(900408)
    s = mdl.shuffle_within_blocks(y, g, np.random.default_rng(900409))
    for b in np.unique(g):
        assert sorted(s[g == b]) == sorted(y[g == b])
    assert not np.array_equal(s, y)


def test_a_bar_can_fail_and_a_close_pass_is_marked_marginal():
    assert validate.verdict(0.49, 0.5, True) == ("FAIL", "")
    assert validate.verdict(0.52, 0.5, True) == ("PASS", "MARGINAL")
    assert validate.verdict(0.70, 0.5, True) == ("PASS", "")
    assert validate.verdict(0.011, 0.01, False) == ("FAIL", "")
    assert validate.verdict(0.0095, 0.01, False) == ("PASS", "MARGINAL")
    assert validate.verdict(float("nan"), 0.5, True)[0] == "FAIL"
