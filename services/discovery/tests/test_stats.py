"""The gate's arithmetic: residuals, the within-block shuffle, LORD++ and Holm. All data MOCK. Owner: aryan."""

from __future__ import annotations

import numpy as np
import pytest

from discovery import simulate, stats
from model import synthetic
from model.data import FEATURES, OUTCOMES, dataset
from model.evaluate import held_out_predictions, lobo


def _design(seed: int = 3, per_block: int = 19):
    day, outcomes = simulate.simulate_day(seed, 1, simulate.SimConfig(per_block=per_block))
    block, _ = stats.block_numbers(day.blocks)
    resid = stats.out_of_fold_residual(day.features, outcomes.column(simulate.OUTCOME), block)
    return day, block, stats.make_design(day.features, resid, block)


def test_the_out_of_fold_residual_is_the_repo_ridge_model_held_out_by_block() -> None:
    table = synthetic.session(seed=5)
    ds = dataset(table, FEATURES, OUTCOMES)
    pred = held_out_predictions(ds, lobo(ds), models=("ridge",))["ridge"]["mean"]
    block, _ = stats.block_numbers(ds.groups.tolist())
    got = stats.out_of_fold_residual(ds.X, ds.Y, block)
    assert np.allclose(got, ds.Y - pred, atol=1e-9)


def test_lord_plus_plus_spends_no_more_than_it_has() -> None:
    """The LORD++ invariant: the levels handed out up to any test sum to at most q times the rejections so far
    (at least one). It is what makes the false-discovery rate at most q for independent null p values."""
    rule = stats.OnlineRule(q=0.10, w0=0.05, horizon=20, exponent=1.6)
    total = sum(rule.gamma(t) for t in range(1, 200_001))
    assert total == pytest.approx(1.0, abs=2e-3)       # the tail beyond 200000 is about 1e-4 of the sum
    assert all(rule.gamma(t) >= rule.gamma(t + 1) for t in range(1, 500))
    rng = np.random.default_rng(0)
    for _ in range(200):
        rejected: list[int] = []
        spent = 0.0
        for t in range(1, 120):
            level = rule.level(t, rejected)
            assert 0.0 <= level <= rule.q
            spent += level
            assert spent <= rule.q * max(len(rejected), 1) + 1e-12
            if rng.random() < 0.1:
                rejected.append(t)
    assert rule.level(1, []) == pytest.approx(rule.gamma(1) * rule.w0)
    assert rule.level(5, [2]) == pytest.approx(rule.gamma(5) * 0.05 + (0.10 - 0.05) * rule.gamma(3))
    assert rule.level(9, [2, 4]) == pytest.approx(rule.gamma(9) * 0.05 + 0.05 * rule.gamma(7) + 0.10 * rule.gamma(5))


def test_holm_on_a_textbook_case() -> None:
    rejected, bars = stats.holm([0.01, 0.04, 0.03, 0.005], 0.05)
    assert bars == pytest.approx([0.05 / 3, 0.05 / 1, 0.05 / 2, 0.05 / 4])
    assert rejected == [True, False, False, True]      # 0.03 misses 0.025, so 0.04 is kept whatever its bar
    assert stats.holm([], 0.05) == ([], [])


def test_the_shuffle_p_value_is_uniform_for_a_worthless_instrument() -> None:
    """Under the null the share of p values at or below a level must be close to that level. 400 nulls with
    49 x 49 cells each; the bound is three binomial standard errors and fails for a broken test."""
    day, block, design = _design()
    rng = np.random.default_rng(11)
    ps = np.array([stats.shuffle_p(design, rng.standard_normal(day.n), 48, rng).p for _ in range(400)])
    for level in (0.05, 0.20, 0.50):
        se = np.sqrt(level * (1 - level) / len(ps))
        assert abs(np.mean(ps <= level) - level) <= 3 * se, (level, np.mean(ps <= level))
    assert ps.min() >= 1.0 / 49 ** 2


def test_a_worthless_instrument_that_repeats_a_feature_is_not_favoured() -> None:
    """The realistic null: an instrument that is half an existing feature plus noise, unrelated to the ball
    beyond the features. Its p values must not pile up near zero."""
    day, block, design = _design(seed=4)
    rng = np.random.default_rng(12)
    hand = (day.features[:, 0] - day.features[:, 0].mean()) / day.features[:, 0].std()
    ps = np.array([stats.shuffle_p(design, hand + rng.standard_normal(day.n), 48, rng).p for _ in range(300)])
    assert np.mean(ps <= 0.05) <= 0.05 + 3 * np.sqrt(0.05 * 0.95 / 300)


def test_a_planted_signal_gives_a_small_p_and_its_direction() -> None:
    day, block, design = _design()
    z = day.latent["h_lag"]
    shuffle = stats.shuffle_p(design, z, 100, np.random.default_rng(1))
    assert shuffle.statistic > 0 and shuffle.p < 1e-3 and shuffle.cells == 101 ** 2
    assert stats.shuffle_p(design, z, 100, np.random.default_rng(1), side=1).p < 1e-3
    assert stats.shuffle_p(design, z, 100, np.random.default_rng(1), side=-1).p > 0.99
    assert stats.statistic(design, z) == pytest.approx(shuffle.statistic)


def test_a_number_that_only_says_which_block_cannot_pass() -> None:
    day, block, design = _design()
    proxy = np.random.default_rng(2).standard_normal(design.n_blocks)[block]
    got = stats.shuffle_p(design, proxy, 50, np.random.default_rng(3))
    assert got.p == 1.0 and got.statistic == 0.0


def test_the_shuffle_never_moves_a_value_out_of_its_block() -> None:
    """Every half's permutation keys are the block's rank plus a number below 1, so sorting keeps blocks whole."""
    day, block, design = _design(per_block=5)
    for half in design.halves:
        keys = np.random.default_rng(0).random((20, len(half.rows))) + half.rank
        order = np.argsort(keys, axis=1)
        assert (block[half.rows][order] == block[half.rows][None, :]).all()


def test_imputation_fills_from_the_block_and_counts() -> None:
    block = np.array([0, 0, 0, 1, 1, 1])
    filled, missing = stats.impute_block_median(np.array([1.0, np.nan, 3.0, np.inf, 5.0, 7.0]), block)
    assert missing == 2 and filled.tolist() == [1.0, 2.0, 3.0, 6.0, 5.0, 7.0]


def test_share_left_and_strongest_match() -> None:
    rng = np.random.default_rng(0)
    block = np.repeat(np.arange(5), 20)
    X = rng.standard_normal((100, 3))
    assert stats.share_left(X @ np.array([1.0, -2.0, 0.5]), X, block, 5) < 1e-9
    assert stats.share_left(rng.standard_normal(100), X, block, 5) > 0.85
    z = X[:, 1] * 3 + 0.01 * rng.standard_normal(100)
    z[4] = np.nan
    k, r = stats.strongest_match(z, X, block, 5)
    assert k == 1 and r > 0.99
    assert stats.strongest_match(z, np.zeros((100, 0)), block, 5) == (-1, 0.0)
