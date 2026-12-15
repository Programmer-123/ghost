"""The statistics: intervals, ICC(A,1) against a separate hand computation, tiers and percentiles. Owner: aryan."""

from __future__ import annotations

import math

import numpy as np
import pytest

from combine import stats


def test_wilson_matches_the_textbook_value():
    lo, hi = stats.wilson(7, 10)
    assert lo == pytest.approx(0.3968, abs=1e-4) and hi == pytest.approx(0.8922, abs=1e-4)
    assert stats.wilson(0, 10)[0] == 0.0 and stats.wilson(10, 10)[1] == pytest.approx(1.0)


@pytest.mark.parametrize("kind,better,expect", [("median", "higher", 3.0), ("top3", "higher", 5.0),
                                                ("top3", "lower", 2.0),
                                                ("spread", "lower", np.std([1, 2, 3, 4, 5, 6], ddof=1))])
def test_summarise_each_kind(kind, better, expect):
    s = stats.summarise([1, 2, 3, 4, 5, 6][: 6 if kind != "median" else 5], kind, better, seed=1)
    assert s.value == pytest.approx(expect)
    assert s.lo <= s.value <= s.hi or kind == "top3"  # a top3 bootstrap sits below the sample's own best
    assert stats.summarise([1, 2, 3, 4, 5, 6], kind, better, seed=1) == stats.summarise([1, 2, 3, 4, 5, 6], kind,
                                                                                       better, seed=1)


def test_summarise_refuses_bad_input():
    with pytest.raises(ValueError):
        stats.summarise([0, 1, 2], "rate", "higher")
    with pytest.raises(ValueError):
        stats.summarise([], "median", "higher")
    with pytest.raises(ValueError):
        stats.summarise([1.0, math.nan], "median", "higher")
    with pytest.raises(ValueError):
        stats.summarise([1, 2], "mean", "higher")


def _icc_by_hand(y):
    """ICC(A,1) written out from the sums of squares, separately from stats.py."""
    n, k = len(y), len(y[0])
    grand = sum(sum(r) for r in y) / (n * k)
    rows = [sum(r) / k for r in y]
    cols = [sum(y[i][j] for i in range(n)) / n for j in range(k)]
    ssr = k * sum((r - grand) ** 2 for r in rows)
    ssc = n * sum((c - grand) ** 2 for c in cols)
    sst = sum((y[i][j] - grand) ** 2 for i in range(n) for j in range(k))
    sse = sst - ssr - ssc
    msr, msc, mse = ssr / (n - 1), ssc / (k - 1), sse / ((n - 1) * (k - 1))
    return (msr - mse) / (msr + (k - 1) * mse + k / n * (msc - mse))


def test_icc_matches_a_hand_computation_and_known_truth():
    y = [[9, 2, 5, 8], [6, 1, 3, 2], [8, 4, 6, 8], [7, 1, 2, 6], [10, 5, 6, 9], [6, 2, 4, 7]]
    assert stats.icc_a1(np.array(y)) == pytest.approx(_icc_by_hand(y))
    rng = np.random.default_rng(3)
    a = rng.normal(0, 1, 4000)
    two = np.stack([a + rng.normal(0, 0.5, 4000), a + rng.normal(0, 0.5, 4000)], axis=1)
    assert stats.icc_a1(two) == pytest.approx(1 / 1.25, abs=0.02)
    shifted = two + np.array([0.0, 1.0])  # a steady change between runs lowers absolute agreement
    assert stats.icc_a1(shifted) < stats.icc_a1(two) - 0.1


def test_icc_interval_covers_and_sem_mdc():
    rng = np.random.default_rng(4)
    a = rng.normal(0, 1, 60)
    y = np.stack([a + rng.normal(0, 0.5, 60), a + rng.normal(0, 0.5, 60)], axis=1)
    icc, lo, hi = stats.icc_interval(y, seed=0)
    assert lo < icc < hi and lo < 0.8 < hi
    sem, mdc = stats.sem_mdc(y, icc)
    assert sem == pytest.approx(np.std(y, ddof=1) * math.sqrt(1 - icc))
    assert mdc == pytest.approx(stats.Z95 * math.sqrt(2) * sem)


def test_tiers_split_only_where_intervals_clear_the_leader():
    t = stats.tiers([("a", 10, 9, 11), ("b", 9.5, 8, 10.5), ("c", 7, 6, 8), ("d", 6.9, 6, 7.5)], "higher")
    assert t == {"a": 1, "b": 1, "c": 2, "d": 2}
    t = stats.tiers([("a", 1.0, 0.9, 1.1), ("b", 2.0, 1.95, 2.05)], "lower")
    assert t == {"a": 1, "b": 2}
    assert stats.tiers([("x", 1, 0, 2), ("y", 1, 0, 2)], "higher") == {"x": 1, "y": 1}


def test_percentile_counts_ties_half_and_respects_direction():
    pool = [1, 2, 3, 4]
    assert stats.percentile(3, pool, "higher") == pytest.approx(62.5)
    assert stats.percentile(3, pool, "lower") == pytest.approx(37.5)
    assert stats.percentile(5, pool, "higher") == 100.0
