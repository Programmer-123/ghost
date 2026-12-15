"""The shot gate, the Wilson interval, the exact test and the Benjamini-Hochberg correction. Owner: aryan.

GATE_K, MAX_NEEDED and per_group_needed are fixpolicy's (aryan's fix policy package), copied word for word, not
imported, because fixpolicy's isolation test forbids any importer; tests/test_gate.py reads fixpolicy's file as text
and checks each copy, so a change there fails here:

    points per group  n = ceil(15.7 / d^2)

15.7 = 2 (z_0.975 + z_0.80)^2: 80% power at 5% two-sided for a standardised difference d between two groups. Here
the groups are points and the share is points won, so d is Cohen's h = 2 asin(sqrt p1) - 2 asin(sqrt p2), the
standardised difference of two proportions (as svimport does). With the observed h the gate works as a strict
significance bar, not a promise of power. A group is compared only when both it and the rest hold at least
max(MIN_PER_GROUP, n) points; otherwise it is described and never compared.

Many patterns are looked at in one set, so some would stand out by luck alone. Each comparison also gets a
two-sided Fisher exact p, and the p values of every comparison the report could make are corrected together by
Benjamini-Hochberg (false discovery rate 5%). A pattern is called only when it passes the gate and its corrected
q is at most 5%.
"""

from __future__ import annotations

import math
from typing import Sequence

from scipy import stats as sps

# ---- copied from fixpolicy/stats.py (word for word) ------------------------------------------------------------
GATE_K = 15.7  # 2 * (z_0.975 + z_0.80)^2, rounded to 0.1 as written in the design
MAX_NEEDED = 100000  # per group: a d this close to zero needs more drives than anyone will play


def per_group_needed(d: float) -> int:
    """ceil(15.7 / d^2) shots per group, capped at MAX_NEEDED."""
    if not math.isfinite(d) or abs(d) < 1e-9:
        return MAX_NEEDED
    return min(MAX_NEEDED, math.ceil(GATE_K / (d * d)))


# ---- this package's own -----------------------------------------------------------------------------------------
CI_LEVEL = 0.95
FDR = 0.05  # Benjamini-Hochberg false discovery rate
MIN_PER_GROUP = 8  # ASSUMED: as targetmode's and cricketpack's statistics, the fewest points a group is compared on


def cohens_h(p1: float, p2: float) -> float:
    """2 asin(sqrt p1) - 2 asin(sqrt p2); NaN for a share outside 0..1."""
    if not (0.0 <= p1 <= 1.0 and 0.0 <= p2 <= 1.0):
        return float("nan")
    return 2.0 * math.asin(math.sqrt(p1)) - 2.0 * math.asin(math.sqrt(p2))


def wilson(k: int, n: int, level: float = CI_LEVEL) -> tuple[float, float]:
    """The Wilson interval of a share k of n; (nan, nan) for n = 0."""
    if n <= 0:
        return float("nan"), float("nan")
    z = float(sps.norm.ppf(0.5 + level / 2))
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, mid - half), min(1.0, mid + half)


def fisher_p(k1: int, n1: int, k2: int, n2: int) -> float:
    """Two-sided Fisher exact p for k1 of n1 against k2 of n2."""
    if n1 <= 0 or n2 <= 0:
        return float("nan")
    return float(sps.fisher_exact([[k1, n1 - k1], [k2, n2 - k2]], alternative="two-sided")[1])


def bh(pvalues: Sequence[float]) -> list[float]:
    """Benjamini-Hochberg q values, in the input order (NaN stays NaN and is not counted)."""
    idx = [i for i, p in enumerate(pvalues) if p is not None and math.isfinite(p)]
    m = len(idx)
    q = [float("nan")] * len(pvalues)
    if m == 0:
        return q
    order = sorted(idx, key=lambda i: pvalues[i])
    running = 1.0
    for rank in range(m, 0, -1):
        i = order[rank - 1]
        running = min(running, pvalues[i] * m / rank)
        q[i] = min(1.0, running)
    return q


def compare(k1: int, n1: int, k2: int, n2: int) -> dict[str, object]:
    """A group (k1 of n1) against the rest (k2 of n2): h, the gate's points per group, p, and whether it may be
    compared at all. `called` is set later, once every p is known (bh)."""
    out: dict[str, object] = {"k1": k1, "n1": n1, "k2": k2, "n2": n2}
    if n1 <= 0 or n2 <= 0:
        out.update(h=None, need=MAX_NEEDED, p=None, passes_gate=False, why="nothing to compare with")
        return out
    h = cohens_h(k1 / n1, k2 / n2)
    need = max(MIN_PER_GROUP, per_group_needed(h))
    out.update(h=h, need=need, p=fisher_p(k1, n1, k2, n2))
    if min(n1, n2) >= need and need < MAX_NEEDED:
        out.update(passes_gate=True, why="passes the shot gate")
    else:
        out.update(passes_gate=False, why="below the shot gate: described, not compared")
    return out


__all__ = ["CI_LEVEL", "FDR", "GATE_K", "MAX_NEEDED", "MIN_PER_GROUP", "bh", "cohens_h", "compare", "fisher_p",
           "per_group_needed", "wilson"]
