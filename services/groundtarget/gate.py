"""The shot gate and the hit rate's interval. Owner: aryan.

The gate is fixpolicy's (services/fixpolicy/stats.py), copied with credit because fixpolicy keeps importers out:
`per_group_needed` and `cohens_d` are its text word for word, and GATE_K and MAX_NEEDED its values
(tests/test_gate.py checks them against fixpolicy's file). 15.7 = 2 (z_0.975 + z_0.80)^2: the per-group size for
80% power at 5% two-sided for a standardised difference d. With the observed d the gate also works as a stricter
significance bar (about p < 0.005 two-sided), so a gap that passes it is a lead to try, not a proven cause. A gap is
called only when both groups have at least MIN_PER_GROUP shots (ASSUMED, targetmode's 8) and at least the gate's
count for the d seen. The gate is applied to each measure on its own, with no further correction for testing
several: that is why a called gap is a lead and not a finding.

The hit rate's 95% interval is Wilson's score interval (it stays inside 0 to 100% and is sensible for small counts).
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np

GATE_K = 15.7  # 2 * (z_0.975 + z_0.80)^2, rounded to 0.1 as written in the design
MAX_NEEDED = 100000  # per group: a d this close to zero needs more drives than anyone will play
MIN_PER_GROUP = 8  # ASSUMED: targetmode's minimum
Z95 = 1.959963984540054  # the standard normal's 97.5th percentile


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


def compare(in_zone: Sequence[float], misses: Sequence[float]) -> dict[str, Any]:
    """d (in-zone minus misses), the gate's count for it, and whether the gap may be called."""
    g = [float(v) for v in in_zone if v is not None and math.isfinite(float(v))]
    o = [float(v) for v in misses if v is not None and math.isfinite(float(v))]
    d = cohens_d(g, o)
    out: dict[str, Any] = {"n_in": len(g), "n_miss": len(o), "d": d if math.isfinite(d) else None,
                           "mean_in": float(np.mean(g)) if g else None, "mean_miss": float(np.mean(o)) if o else None}
    need = max(MIN_PER_GROUP, per_group_needed(d))
    out["need"] = need
    if not math.isfinite(d):
        out.update(called=False, why="no spread or too few values: d is not defined")
    elif min(len(g), len(o)) < need:
        out.update(called=False, why="below the shot gate")
    else:
        out.update(called=True, why="passes the shot gate")
    return out


def wilson(k: int, n: int, z: float = Z95) -> tuple[float, float]:
    """Wilson's score interval for k of n (as shares, 0 to 1); (nan, nan) for n = 0."""
    if n <= 0:
        return float("nan"), float("nan")
    p = k / n
    den = 1.0 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, mid - half), min(1.0, mid + half)


__all__ = ["GATE_K", "MAX_NEEDED", "MIN_PER_GROUP", "Z95", "cohens_d", "compare", "per_group_needed", "wilson"]
