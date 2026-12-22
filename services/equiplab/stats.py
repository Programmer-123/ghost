"""The statistics: d with its interval, the shot-count gate, the block permutation test, and the noise floor.
Owner: aryan.

Copied from fixpolicy/stats.py (aryan's fix policy package), with credit, because fixpolicy's own isolation
test forbids any importer: GATE_K, CI_LEVEL, MAX_NEEDED, per_group_needed, cohens_d, d_se, d_ci and block_perm_p
are fixpolicy's, word for word (tests/test_stats.py checks each one against fixpolicy's text, so a change there
fails here). What this package adds:

- two_sided_p: the block test both ways. fixpolicy's test is one-sided (its tweak has a planned direction); a kit
  can be better or worse, so the two-sided p is twice the smaller one-sided p, at most 1. With 8 blocks (4 of
  each kit) there are 70 ways of naming the B blocks, so the smallest two-sided p is 2 / 70.
- noise_floor: the smallest difference between the kits' block means that the block test itself (two_sided_p,
  p <= 5%) would call 4 times in 5 (80% power), given the player's own block-to-block spread: c(k_A, k_B) x s_b,
  s_b the pooled SD of a block's mean about its kit's mean. c is found by simulation (floor_multiplier: seeded
  normal block means, the test's own permutations, bisection on the difference), because the block test over 4
  and 4 blocks is much coarser than the normal formula (z_0.975 + z_0.80) x sqrt(1 / k_A + 1 / k_B): with 4 and 4
  it calls a kit only when every block of it beats every block of the other. s_b is never taken below the shot
  noise alone (shot SD / sqrt(shots per block)): a block mean can't be steadier than its shots.
- median_ci (distribution-free, from the binomial), wilson (a share's interval), spread_ci (an SD's interval from
  the chi-square, approximate), and ols (a least-squares fit for the order checks).
"""

from __future__ import annotations

import functools
import itertools
import math
from typing import Sequence

import numpy as np
from scipy import stats as sps

# ---- copied from fixpolicy/stats.py (word for word) ------------------------------------------------------------
GATE_K = 15.7  # 2 * (z_0.975 + z_0.80)^2, rounded to 0.1 as written in the design
CI_LEVEL = 0.95
MAX_NEEDED = 100000  # per group: a d this close to zero needs more drives than anyone will play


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


# ---- this package's own ------------------------------------------------------------------------------------------
ALPHA = 0.05  # ASSUMED: two-sided, as fixpolicy's gate
POWER = 0.80  # ASSUMED: as fixpolicy's gate
FLOOR_K = math.sqrt(GATE_K / 2.0)  # 2.80: z_0.975 + z_0.80 as the gate writes it (the normal formula, for comparison)
FLOOR_SIMS = 4000  # seeded made-up sessions per power estimate in floor_multiplier
FLOOR_EXACT = 2000  # block labellings enumerated up to this many, else this many seeded random ones


def two_sided_p(arms: Sequence[str], means: Sequence[float], treated: str = "B",
                seed: int = 0) -> tuple[float, float, int]:
    """(observed mean(treated) - mean(other), two-sided p, permutations): twice the smaller one-sided p, at most 1."""
    obs, p_up, perms = block_perm_p(arms, means, treated, seed=seed)
    _, p_down, _ = block_perm_p(arms, [-float(v) for v in means], treated, seed=seed)
    return obs, min(1.0, 2.0 * min(p_up, p_down)), perms


def smallest_p(n_blocks: int, k_treated: int) -> float:
    """The smallest two-sided p the block test can give with these many blocks (exact enumeration)."""
    return min(1.0, 2.0 / math.comb(n_blocks, k_treated))


def pooled_sd(groups: Sequence[Sequence[float]]) -> float:
    """The SD of values about their own group's mean, pooled over groups; NaN with no degrees of freedom."""
    ss, df = 0.0, 0
    for g in groups:
        x = np.asarray(g, float)
        if x.size >= 2:
            ss += float(((x - x.mean()) ** 2).sum())
            df += x.size - 1
    return math.sqrt(ss / df) if df > 0 else float("nan")


def block_test_power(c: float, k_a: int, k_b: int, alpha: float = ALPHA, sims: int = FLOOR_SIMS,
                     seed: int = 0) -> float:
    """How often two_sided_p gives p <= alpha when B's block means sit c block SDs above A's (normal, SD 1)."""
    return _power_fn(k_a, k_b, alpha, sims, seed)(c)


@functools.lru_cache(maxsize=32)
def _power_fn(k_a: int, k_b: int, alpha: float, sims: int, seed: int):
    n = k_a + k_b
    if math.comb(n, k_b) <= FLOOR_EXACT:
        combos = list(itertools.combinations(range(n), k_b))
    else:
        r0 = np.random.default_rng(seed + 1)
        combos = [tuple(range(k_b))] + [tuple(r0.choice(n, k_b, replace=False)) for _ in range(FLOOR_EXACT)]
    member = np.zeros((n, len(combos)))
    for j, idx in enumerate(combos):
        member[list(idx), j] = 1.0
    z = np.random.default_rng(seed).standard_normal((sims, n))
    shift = np.r_[np.ones(k_b), np.zeros(k_a)]  # B's blocks first: the test does not care where they are

    def power(c: float) -> float:
        y = z + c * shift
        part = y @ member
        diffs = part / k_b - (y.sum(axis=1, keepdims=True) - part) / k_a
        obs = (y[:, :k_b].mean(axis=1) - y[:, k_b:].mean(axis=1))[:, None]
        p_up, p_down = (diffs >= obs - 1e-12).mean(axis=1), (diffs <= obs + 1e-12).mean(axis=1)
        return float((np.minimum(1.0, 2.0 * np.minimum(p_up, p_down)) <= alpha).mean())

    return power


@functools.lru_cache(maxsize=64)
def floor_multiplier(k_a: int, k_b: int, alpha: float = ALPHA, power: float = POWER) -> float:
    """c: the difference, in block SDs, the block test calls with probability `power` (module doc); inf when no
    difference reaches it (too few blocks for the test ever to beat alpha)."""
    if math.comb(k_a + k_b, k_b) <= FLOOR_EXACT and smallest_p(k_a + k_b, k_b) > alpha:
        return math.inf
    pw = _power_fn(k_a, k_b, alpha, FLOOR_SIMS, 0)
    lo, hi = 0.0, 40.0
    if pw(hi) < power:
        return math.inf
    for _ in range(36):
        mid = 0.5 * (lo + hi)
        lo, hi = (lo, mid) if pw(mid) >= power else (mid, hi)
    return hi


def noise_floor(block_means: dict[str, Sequence[float]], shot_sd: float, shots_per_block: float) -> dict[str, float]:
    """The smallest kit difference detectable at 80% power (module doc), with the parts it is made of."""
    a, b = list(block_means.get("A", [])), list(block_means.get("B", []))
    ka, kb = len(a), len(b)
    if ka < 2 or kb < 2:
        return {"ok": False}
    s_blocks = pooled_sd([a, b])
    s_shots = shot_sd / math.sqrt(max(shots_per_block, 1.0)) if math.isfinite(shot_sd) else float("nan")
    parts = [v for v in (s_blocks, s_shots) if math.isfinite(v)]
    if not parts:
        return {"ok": False}
    s_b = max(parts)
    c = floor_multiplier(ka, kb)
    if not math.isfinite(c):
        return {"ok": False}
    return {"ok": True, "floor": c * s_b, "multiplier": c, "s_b": s_b, "s_blocks": s_blocks, "s_shots": s_shots,
            "normal_floor": FLOOR_K * s_b * math.sqrt(1.0 / ka + 1.0 / kb),
            "shot_noise_only": bool(not math.isfinite(s_blocks) or s_shots >= s_blocks), "k_a": ka, "k_b": kb}


def median_ci(x: Sequence[float], level: float = CI_LEVEL) -> tuple[float, float, float]:
    """(median, low, high): the distribution-free interval from the order statistics (binomial, half)."""
    v = np.sort(np.asarray(x, float))
    n = v.size
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    med = float(np.median(v))
    if n < 6:
        return med, float(v[0]), float(v[-1])
    j = int(sps.binom.ppf((1 - level) / 2, n, 0.5))  # 0-based: the j-th smallest is the low end
    j = max(0, min(j, n - 1))
    return med, float(v[j]), float(v[n - 1 - j])


def wilson(k: int, n: int, level: float = CI_LEVEL) -> tuple[float, float, float]:
    """(share, low, high): the Wilson interval for k of n."""
    if n <= 0:
        return float("nan"), float("nan"), float("nan")
    z = sps.norm.ppf(0.5 + level / 2)
    p = k / n
    mid = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return p, max(0.0, mid - half), min(1.0, mid + half)


def spread_ci(ss: float, df: int, level: float = CI_LEVEL) -> tuple[float, float, float]:
    """(SD, low, high) of a 2-D point's spread: sqrt(ss / (df / 2)), its interval from the chi-square on df degrees
    of freedom (both axes; equal spread on each is ASSUMED, so the interval is approximate)."""
    if df <= 0 or ss <= 0:
        return float("nan"), float("nan"), float("nan")
    hi_q, lo_q = sps.chi2.ppf(0.5 + level / 2, df), sps.chi2.ppf(0.5 - level / 2, df)
    sd = math.sqrt(2.0 * ss / df)
    return sd, math.sqrt(2.0 * ss / hi_q), math.sqrt(2.0 * ss / lo_q)


def ols(y: Sequence[float], cols: Sequence[Sequence[float]]) -> list[float] | None:
    """Least-squares coefficients of y on an intercept and the columns, or None when they can't be told apart."""
    yv = np.asarray(y, float)
    X = np.column_stack([np.ones(yv.size)] + [np.asarray(c, float) for c in cols])
    if yv.size <= X.shape[1] or np.linalg.matrix_rank(X) < X.shape[1]:
        return None
    beta, *_ = np.linalg.lstsq(X, yv, rcond=None)
    return [float(b) for b in beta]


__all__ = ["ALPHA", "CI_LEVEL", "FLOOR_K", "GATE_K", "MAX_NEEDED", "POWER", "block_perm_p",
           "block_test_power", "cohens_d", "d_ci", "d_se", "floor_multiplier", "median_ci", "noise_floor",
           "ols", "per_group_needed", "pooled_sd", "smallest_p", "spread_ci", "two_sided_p", "wilson"]
