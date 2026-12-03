"""Bootstrap draws and intervals for the onboarding metrics. Owner: aryan.

Hit counts (M1, M2) are whole numbers that can be "never", so their intervals are order statistics of the
bootstrap draws, never averages between two counts, with "never" counted as infinitely many hits. Errors (M3)
are ordinary numbers and get percentile bands. Every interval is a 90% one (onboarding/plan.py INTERVAL).

Resampling units: the held-out trials are drawn with replacement within each fault (each draw keeps three
late, three early, three open and three closed trials when the day has three of each), and the held-out
day's blocks are drawn with replacement as whole blocks (a block bootstrap, because hits in one block share
its instruction and its moment in the session).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from onboarding.plan import DIRECTION_BAR, INTERVAL, Trial

NEVER = math.inf


@dataclass(frozen=True)
class Boot:
    """Bootstrap sizes and seed."""

    trials: int = 2000  # M2: resamples of the held-out trials
    blocks: int = 1000  # M3: resamples of the held-out day's blocks
    gate: int = 50  # M1: the whole gate (shuffle test included) run again on resampled held-out days
    seed: int = 20261205


def trial_draws(trials: list[Trial], draws: int, seed: int) -> np.ndarray:
    """(draws, trials) indices, each row a resample of the trials made within each fault."""
    rng = np.random.default_rng([int(seed), 21])
    by: dict[str, list[int]] = {}
    for i, t in enumerate(trials):
        by.setdefault(t.condition, []).append(i)
    cols = []
    for idx in by.values():
        pick = rng.integers(0, len(idx), size=(draws, len(idx)))
        cols.append(np.asarray(idx)[pick])
    return np.concatenate(cols, axis=1) if cols else np.zeros((draws, 0), dtype=int)


def block_counts(groups: np.ndarray, draws: int, seed: int) -> tuple[list[str], np.ndarray]:
    """(the held-out day's blocks, (draws, blocks) how often each block is picked in each resample)."""
    names = list(dict.fromkeys(str(g) for g in groups))
    rng = np.random.default_rng([int(seed), 22])
    pick = rng.integers(0, len(names), size=(draws, len(names)))
    counts = np.zeros((draws, len(names)), dtype=float)
    for j in range(len(names)):
        counts[:, j] = (pick == j).sum(axis=1)
    return names, counts


def resampled_rows(groups: np.ndarray, draws: int, seed: int) -> list[np.ndarray]:
    """Row indices of the held-out day for each block resample (the same draws as block_counts)."""
    names, counts = block_counts(groups, draws, seed)
    rows_of = {b: np.flatnonzero(groups == b) for b in names}
    out = []
    for c in counts:
        out.append(np.concatenate([np.tile(rows_of[b], int(k)) for b, k in zip(names, c) if k > 0]))
    return out


def first_n(flags: list[bool | None], ns: list[int]) -> float:
    """The first n whose flag is True, else NEVER."""
    for f, n in zip(flags, ns):
        if f:
            return float(n)
    return NEVER


def m2_draws(right: np.ndarray, ns: list[int], idx: np.ndarray, bar: float = DIRECTION_BAR) -> np.ndarray:
    """M2 for each trial resample: right is (steps, trials) bool, idx (draws, trials). NEVER when not reached."""
    if right.shape[1] == 0:
        return np.full(len(idx), NEVER)
    share = right[:, idx].mean(axis=2)  # (steps, draws)
    met = share >= bar - 1e-12
    out = np.full(idx.shape[0], NEVER)
    hit = met.any(axis=0)
    out[hit] = np.asarray(ns, float)[met.argmax(axis=0)[hit]]
    return out


def count_interval(draws: np.ndarray, level: float = INTERVAL) -> tuple[float, float]:
    """The lower and upper order statistics of whole-number draws (NEVER allowed)."""
    v = np.sort(np.asarray(draws, float))
    if len(v) == 0:
        return NEVER, NEVER
    lo_q, hi_q = (1.0 - level) / 2.0, 1.0 - (1.0 - level) / 2.0
    lo = v[max(0, int(math.floor(lo_q * (len(v) - 1))))]
    hi = v[min(len(v) - 1, int(math.ceil(hi_q * (len(v) - 1))))]
    return float(lo), float(hi)


def band(draws: np.ndarray, level: float = INTERVAL, axis: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Percentile band of real-valued draws along an axis."""
    lo_q, hi_q = 100 * (1.0 - level) / 2.0, 100 * (1.0 - (1.0 - level) / 2.0)
    return np.percentile(draws, lo_q, axis=axis), np.percentile(draws, hi_q, axis=axis)


def difference_interval(a: np.ndarray, b: np.ndarray, level: float = INTERVAL) -> tuple[float, float, int]:
    """Interval of a - b over paired draws, NEVER minus a count being +infinity and a count minus NEVER being
    -infinity; draws where both are NEVER have no difference and are left out (their number is returned)."""
    both_never = np.isinf(a) & np.isinf(b)
    d = a[~both_never] - b[~both_never]
    if len(d) == 0:
        return math.nan, math.nan, int(both_never.sum())
    lo, hi = count_interval(d, level)
    return lo, hi, int(both_never.sum())


__all__ = ["Boot", "NEVER", "band", "block_counts", "count_interval", "difference_interval", "first_n", "m2_draws",
           "resampled_rows", "trial_draws"]
