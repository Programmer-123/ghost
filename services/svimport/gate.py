"""The shot-count gate and the effect sizes svimport calls a difference with. Owner: aryan.

The gate is fixpolicy's (aryan's fix policy package), copied, not imported, because fixpolicy's isolation test
forbids any importer; tests/test_gate.py checks the copy against fixpolicy's text:

    shots per group  n = ceil(15.7 / d^2)

15.7 = 2 (z_0.975 + z_0.80)^2: 80% power at 5% two-sided for a standardised difference d between two groups.
svimport calls a difference only when both groups hold at least n shots for the d seen. With the observed d this
works as a strict significance bar (|d| / SE >= 2.80), not a promise of power.

- Speeds and depths: d is Cohen's d (pooled SD).
- Shares (in-rate, points won): d is Cohen's h = 2 asin(sqrt p1) - 2 asin(sqrt p2), the standardised difference
  of two proportions, so the same gate applies.
- A group is described whatever its size; MIN_D (ASSUMED 0.5) sets the size below which a group is called too
  small to compare: ceil(15.7 / 0.25) = 63 shots.
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np
from scipy import stats as sps

GATE_K = 15.7  # 2 * (z_0.975 + z_0.80)^2, rounded to 0.1 as written in the design
MAX_NEEDED = 100000  # per group: a d this close to zero needs more drives than anyone will play
MIN_D = 0.5  # ASSUMED: the smallest difference worth calling, in SDs
CI_LEVEL = 0.95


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


def cohens_h(p1: float, p2: float) -> float:
    """2 asin(sqrt p1) - 2 asin(sqrt p2); NaN for a share outside 0..1."""
    if not (0.0 <= p1 <= 1.0 and 0.0 <= p2 <= 1.0):
        return float("nan")
    return 2.0 * math.asin(math.sqrt(p1)) - 2.0 * math.asin(math.sqrt(p2))


def wilson(k: int, n: int, level: float = CI_LEVEL) -> tuple[float, float]:
    """The Wilson interval of a share k of n; (nan, nan) for n = 0."""
    if n <= 0:
        return float("nan"), float("nan")
    z = sps.norm.ppf(0.5 + level / 2)
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, mid - half), min(1.0, mid + half)


def compare(n1: int, n2: int, d: float) -> dict[str, object]:
    """The gate's verdict for two groups: called (both groups big enough for this d), or the shots each needs."""
    need = per_group_needed(d)
    return {"d": d, "need_per_group": need, "called": bool(math.isfinite(d) and need < MAX_NEEDED
                                                                and min(n1, n2) >= need),
            "n1": n1, "n2": n2}


SMALL_N = per_group_needed(MIN_D)

__all__ = ["CI_LEVEL", "GATE_K", "MIN_D", "SMALL_N", "cohens_d", "cohens_h", "compare", "per_group_needed",
           "wilson"]
