"""MiniRocket against its definition: the slow reference (W5), the fold engine, determinism (W7). Owner: aryan."""

from __future__ import annotations

import math

import numpy as np
import pytest

from wristnet import minirocket as mr
from wristnet import slow


def _compare(X: np.ndarray, n_fit: int, num_features: int, seed: int) -> tuple[float, float]:
    model = mr.fit(X[:n_fit], num_features=num_features, seed=seed)
    sk = model.skeleton
    biases = slow.slow_biases(X[:n_fit], list(sk.dilations), list(sk.features_per_dilation), sk.channel_sets,
                              model.bias_windows)
    feats = slow.slow_transform(X, list(sk.dilations), list(sk.features_per_dilation), sk.channel_sets, model.biases)
    return (float(np.max(np.abs(np.array(biases) - model.biases))),
            float(np.max(np.abs(np.array(feats) - mr.transform(X, model)))))


def test_w5_fast_equals_slow_on_random_inputs():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(9, 6, 40)) * rng.uniform(0.1, 20.0, size=(1, 6, 1))
    bias_diff, feat_diff = _compare(X, 6, 336, seed=4)
    assert bias_diff <= 1e-9 and feat_diff <= 1e-9


def test_w5_fast_equals_slow_exactly_on_dyadic_inputs_with_ties():
    rng = np.random.default_rng(1)
    X = rng.integers(-64, 65, size=(8, 3, 25)) / 64.0  # every sum exact
    X[:, :, 4:10] = 0.5  # plateaus: outputs tie with biases
    bias_diff, feat_diff = _compare(X, 5, 1008, seed=9)
    assert bias_diff == 0.0 and feat_diff == 0.0


def test_dilations_match_the_slow_definition_and_the_window_length():
    for L in range(9, 260):
        for nf in (84, 1008, 10_000):
            d, f = mr.fit_dilations(L, nf)
            assert (list(d), list(f)) == slow.slow_dilations(L, nf)
            assert 8 * d.max() <= L - 1 and f.sum() == nf // 84
    d, f = mr.fit_dilations(71)
    assert d.tolist() == [1, 2, 3, 4, 5, 6, 7, 8] and f.tolist() == [38, 23, 15, 15, 7, 7, 7, 7]
    assert mr.fit_dilations(25)[0].max() == 3  # (L - 1) / 8 whole: round-off must not drop it


def test_kernels_levels_and_padding_rule():
    assert mr.KERNEL_WEIGHTS.shape == (84, 9)
    assert np.all(mr.KERNEL_WEIGHTS.sum(axis=1) == 0) and np.all((mr.KERNEL_WEIGHTS == 2).sum(axis=1) == 3)
    levels = mr.quantile_levels(5)
    phi = (1 + math.sqrt(5)) / 2
    assert np.allclose(levels, [(k * phi) % 1 for k in range(1, 6)], atol=0, rtol=0)
    assert mr.uses_padding(0, 0) and not mr.uses_padding(0, 1) and not mr.uses_padding(1, 0) and mr.uses_padding(1, 1)


def test_channel_counts_follow_the_published_distribution():
    sk = mr.make_skeleton(71, 6, 10_000, 32, np.random.default_rng(3))
    counts = np.bincount([len(c) for c in sk.channel_sets], minlength=7)[1:]
    expected = np.array([math.log2(k + 1) - math.log2(k) for k in range(1, 7)]) / math.log2(7) * sk.n_pairs
    chi2 = float(((counts - expected) ** 2 / expected).sum())
    assert chi2 < 20.5  # 5 degrees of freedom, p = 0.001
    assert all(len(set(c.tolist())) == len(c) for c in sk.channel_sets)  # no channel twice


def test_w5b_fold_engine_equals_plain_fit_and_transform_bit_for_bit():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(30, 6, 71))
    groups = np.repeat(np.arange(3), 10)
    prep = mr.Prepared(X, num_features=1008, seed=5)
    for g in range(3):
        train = np.flatnonzero(groups != g)
        a, b = prep.fit(train), mr.fit(X[train], num_features=1008, seed=5)
        assert np.array_equal(a.biases, b.biases)
        assert np.array_equal(prep.features(a), mr.transform(X, b))


def test_features_do_not_depend_on_the_batch():
    rng = np.random.default_rng(6)
    X = rng.normal(size=(12, 6, 71))
    model = mr.fit(X, num_features=1008, seed=1)
    full = mr.transform(X, model)
    assert np.array_equal(mr.transform(X[3:4], model), full[3:4])
    assert np.array_equal(mr.transform(X[::-1], model), full[::-1])
    assert np.all((full >= 0) & (full <= 1))


def test_w7_same_seed_same_features_other_seed_other_features():
    rng = np.random.default_rng(7)
    X = rng.normal(size=(10, 6, 71))
    a = mr.transform(X, mr.fit(X, num_features=1008, seed=3))
    b = mr.transform(X, mr.fit(X, num_features=1008, seed=3))
    c = mr.transform(X, mr.fit(X, num_features=1008, seed=4))
    assert np.array_equal(a, b) and not np.array_equal(a, c)


def test_bad_windows_are_refused_in_plain_words():
    with pytest.raises(mr.MiniRocketError, match="3-D"):
        mr.fit(np.zeros((4, 71)))
    X = np.zeros((3, 2, 20))
    X[0, 0, 0] = np.nan
    with pytest.raises(mr.MiniRocketError, match="NaN"):
        mr.fit(X)
    model = mr.fit(np.random.default_rng(0).normal(size=(3, 2, 20)), num_features=84)
    with pytest.raises(mr.MiniRocketError, match="channels"):
        mr.transform(np.zeros((1, 3, 20)), model)
