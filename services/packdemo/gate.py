"""The shot gate: ceil(15.7 / d^2) strikes per group before any gap is called. Owner: aryan.

Copied from fixpolicy/stats.py (with credit; tests/test_isolation.py checks fixpolicy still says 15.7), as
cricketpack does, because fixpolicy keeps importers out. 15.7 = 2 (z_0.975 + z_0.80)^2: the per-group size for
80% power at 5% two-sided for a standardised difference d. With the observed d the gate also works as a stricter
significance bar (about p < 0.005 two-sided), so a gap that passes it is a lead to try, not a proven cause.

A gap is called only when both groups have at least MIN_PER_GROUP values (ASSUMED, targetmode's 8) and at least
the gate's count for the d seen. With no spread in either group d is not defined and nothing is called.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np

GATE_K = 15.7  # 2 * (z_0.975 + z_0.80)^2, as fixpolicy writes it
GATE_ALPHA = 0.05
GATE_POWER = 0.80
MIN_PER_GROUP = 8  # ASSUMED: as targetmode's statistics
MAX_NEEDED = 100000


def per_group_needed(d: float) -> int:
    """ceil(15.7 / d^2), capped at MAX_NEEDED (and for a d of zero or not defined)."""
    if not math.isfinite(d) or abs(d) < 1e-9:
        return MAX_NEEDED
    return min(MAX_NEEDED, math.ceil(GATE_K / (d * d)))


def cohens_d(a: Sequence[float], b: Sequence[float]) -> float:
    """(mean a - mean b) / pooled SD; NaN with fewer than 2 values in a group or no spread."""
    x, y = np.asarray(a, float), np.asarray(b, float)
    n1, n2 = x.size, y.size
    if n1 < 2 or n2 < 2:
        return float("nan")
    sp = math.sqrt(((n1 - 1) * x.var(ddof=1) + (n2 - 1) * y.var(ddof=1)) / (n1 + n2 - 2))
    return float((x.mean() - y.mean()) / sp) if sp > 0 else float("nan")


def compare(good: Sequence[float], other: Sequence[float]) -> dict[str, Any]:
    """d (good minus other), the gate's count for it, and whether the gap may be called."""
    g = [float(v) for v in good if v is not None and math.isfinite(float(v))]
    o = [float(v) for v in other if v is not None and math.isfinite(float(v))]
    d = cohens_d(g, o)
    out: dict[str, Any] = {"n_good": len(g), "n_other": len(o), "d": d if math.isfinite(d) else None,
                           "median_good": float(np.median(g)) if g else None,
                           "median_other": float(np.median(o)) if o else None}
    need = max(MIN_PER_GROUP, per_group_needed(d))
    out["need"] = need
    if not math.isfinite(d):
        out.update(called=False, why="no spread or too few values: d is not defined")
    elif min(len(g), len(o)) < need:
        out.update(called=False, why="below the shot gate")
    else:
        out.update(called=True, why="passes the shot gate")
    return out


__all__ = ["GATE_ALPHA", "GATE_K", "GATE_POWER", "MAX_NEEDED", "MIN_PER_GROUP", "cohens_d", "compare",
           "per_group_needed"]
