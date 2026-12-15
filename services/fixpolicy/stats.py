"""The statistics: effect size d with its interval, the shot-count gate, and the block permutation test. Owner: aryan.

The shot-count gate (fixed before any data):

    shots per group  n = ceil(15.7 / d^2)

15.7 = 2 (z_0.975 + z_0.80)^2 = 2 (1.960 + 0.842)^2: the per-group size for 80% power at 5% two-sided for a
standardised difference d between two groups. The drives needed are M = 2 n (the better half and the worse half).

Worth knowing: with d the observed difference, "n >= 15.7 / d^2" is the same as |d| / SE(d) >= 2.80 (SE(d) is
about sqrt(2 / n) for two halves of n), so the gate on the observed d works as a stricter significance bar
(about p < 0.005 two-sided) rather than a promise of 80% power. docs/frontier/FIXPOLICY.md shows its rates.
"""

from __future__ import annotations

import itertools
import math
from typing import Sequence

import numpy as np
from scipy import stats as sps

GATE_K = 15.7  # 2 * (z_0.975 + z_0.80)^2, rounded to 0.1 as written in the design
GATE_ALPHA = 0.05
GATE_POWER = 0.80
CI_LEVEL = 0.95
MAX_NEEDED = 100000  # per group: a d this close to zero needs more drives than anyone will play


def gate_k(alpha: float = GATE_ALPHA, power: float = GATE_POWER) -> float:
    """The unrounded constant: 2 (z_(1 - alpha / 2) + z_power)^2."""
    return 2.0 * (sps.norm.ppf(1 - alpha / 2) + sps.norm.ppf(power)) ** 2


def per_group_needed(d: float) -> int:
    """ceil(15.7 / d^2) shots per group, capped at MAX_NEEDED."""
    if not math.isfinite(d) or abs(d) < 1e-9:
        return MAX_NEEDED
    return min(MAX_NEEDED, math.ceil(GATE_K / (d * d)))


def cohens_d(a: Sequence[float], b: Sequence[float]) -> float:
    """(mean a - mean b) / pooled sd; NaN with fewer than 2 values in a group or no spread."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    n1, n2 = a.size, b.size
    if n1 < 2 or n2 < 2:
        return float("nan")
    sp = math.sqrt(((n1 - 1) * a.var(ddof=1) + (n2 - 1) * b.var(ddof=1)) / (n1 + n2 - 2))
    return float((a.mean() - b.mean()) / sp) if sp > 0 else float("nan")


def d_se(d: float, n1: int, n2: int) -> float:
    """The usual large-sample standard error of d (Hedges and Olkin)."""
    return math.sqrt((n1 + n2) / (n1 * n2) + d * d / (2.0 * (n1 + n2)))


def d_ci(d: float, n1: int, n2: int, level: float = CI_LEVEL) -> tuple[float, float]:
    z = sps.norm.ppf(0.5 + level / 2)
    se = d_se(d, n1, n2)
    return d - z * se, d + z * se


def welch_p(a: Sequence[float], b: Sequence[float]) -> float:
    """Two-sided Welch t-test p value (1.0 when either group has no spread)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.size < 2 or b.size < 2 or (a.var() == 0 and b.var() == 0):
        return 1.0
    return float(sps.ttest_ind(a, b, equal_var=False).pvalue)


def compare(better: Sequence[float], worse: Sequence[float]) -> dict:
    """d (better minus worse), its interval, its p value, and the shot-count gate for these two groups."""
    n1, n2 = len(better), len(worse)
    d = cohens_d(better, worse)
    if not math.isfinite(d):
        return {"d": None, "n_better": n1, "n_worse": n2, "ok": False}
    lo, hi = d_ci(d, n1, n2)
    need = per_group_needed(d)
    return {"d": d, "d_low": lo, "d_high": hi, "p": welch_p(better, worse), "n_better": n1, "n_worse": n2,
            "per_group_needed": need, "drives_needed": 2 * need, "enough": min(n1, n2) >= need, "ok": True}


def block_perm_p(arms: Sequence[str], means: Sequence[float], treated: str = "B", max_exact: int = 20000,
                 n_random: int = 10000, seed: int = 0) -> tuple[float, float, int]:
    """One-sided permutation p over blocks: (observed mean(treated) - mean(other), p, permutations used).

    Every way of naming as many blocks treated as were treated is a permutation, enumerated exactly when there are
    at most max_exact of them, else n_random seeded random ones. p = share of permutations at least as large as
    the observed difference, the observed one included, so p is never 0.
    """
    arms = list(arms)
    x = np.asarray(means, float)
    k = sum(1 for a in arms if a == treated)
    n = len(arms)
    if k == 0 or k == n:
        raise ValueError("both arms need at least one block")
    is_t = np.array([a == treated for a in arms])
    obs = float(x[is_t].mean() - x[~is_t].mean())
    total = math.comb(n, k)
    if total <= max_exact:
        diffs = []
        for idx in itertools.combinations(range(n), k):
            m = np.zeros(n, bool)
            m[list(idx)] = True
            diffs.append(x[m].mean() - x[~m].mean())
        diffs = np.asarray(diffs)
    else:
        rng = np.random.default_rng(seed)
        diffs = np.empty(n_random + 1)
        diffs[0] = obs
        for i in range(1, n_random + 1):
            m = np.zeros(n, bool)
            m[rng.choice(n, k, replace=False)] = True
            diffs[i] = x[m].mean() - x[~m].mean()
    p = float(np.mean(diffs >= obs - 1e-12))
    return obs, p, int(diffs.size)


__all__ = ["CI_LEVEL", "GATE_ALPHA", "GATE_K", "GATE_POWER", "MAX_NEEDED", "block_perm_p", "cohens_d", "compare",
           "d_ci", "d_se", "gate_k", "per_group_needed", "welch_p"]
