"""The combine's statistics: intervals, repeatability, tiers and percentiles. Owner: aryan.

    summarise    one measure over a run's reps: a rate (Wilson 95% interval), a median, the mean of the best three
                 (top3) or the spread (SD), each of the last three with a seeded percentile bootstrap 95% interval
    icc_a1       repeatability across players who ran a drill twice: McGraw and Wong's ICC(A,1), two-way random
                 effects, absolute agreement, single run. The interval is a bootstrap over players.
    sem_mdc      the standard error of one run (SD x sqrt(1 - ICC)) and the smallest change bigger than noise
                 (MDC95 = 1.96 x sqrt 2 x SEM)
    tiers        players in order, a new tier only where a player's interval clears the tier leader's: players
                 whose intervals overlap the leader's share its tier, so a ranking never claims a gap it can't see
    percentile   where a value sits among the pool's values, 0 to 100, best = 100, ties counted half

Every function is plain arithmetic on the numbers given; none knows the sport.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

Z95 = 1.959963984540054
BOOT = 2000  # bootstrap draws
KINDS = ("rate", "median", "top3", "spread")
BETTER = ("higher", "lower")


@dataclass(frozen=True)
class Summary:
    """One measure over some reps: the value, its 95% interval and how many reps it rests on."""

    value: float
    lo: float
    hi: float
    n: int

    def as_dict(self, digits: int = 4) -> dict[str, float | int]:
        return {"value": round(self.value, digits), "lo": round(self.lo, digits), "hi": round(self.hi, digits),
                "n": self.n}


def wilson(k: int, n: int, z: float = Z95) -> tuple[float, float]:
    """Wilson score interval for k successes in n tries."""
    if n <= 0:
        raise ValueError("a rate needs at least one try")
    p = k / n
    den = 1.0 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, mid - half), min(1.0, mid + half)


def _many(kind: str, better: str, rows: np.ndarray) -> np.ndarray:
    """The statistic of each row of a (draws x n) array."""
    if kind == "median":
        return np.median(rows, axis=1)
    if kind == "top3":
        s = np.sort(rows, axis=1)
        return (s[:, -3:] if better == "higher" else s[:, :3]).mean(axis=1)
    return np.std(rows, axis=1, ddof=1)


def summarise(values: Sequence[float], kind: str, better: str, seed: int = 0, boot: int = BOOT) -> Summary:
    """The measure over these reps (finite numbers only; a rate's reps are 0 or 1)."""
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {', '.join(KINDS)}, not {kind!r}")
    if better not in BETTER:
        raise ValueError(f"better must be one of {', '.join(BETTER)}, not {better!r}")
    x = np.asarray([float(v) for v in values], dtype=float)
    if x.size == 0 or not np.isfinite(x).all():
        raise ValueError("summarise needs at least one value, all finite")
    n = int(x.size)
    if kind == "rate":
        if not np.isin(x, (0.0, 1.0)).all():
            raise ValueError("a rate's reps must each be 0 or 1")
        k = int(x.sum())
        lo, hi = wilson(k, n)
        return Summary(k / n, lo, hi, n)
    need = 3 if kind == "top3" else 2
    if n < need:
        raise ValueError(f"{kind} needs at least {need} values")
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n, size=(boot, n))
    lo, hi = np.percentile(_many(kind, better, x[draws]), [2.5, 97.5])
    return Summary(float(_many(kind, better, x[None, :])[0]), float(lo), float(hi), n)


def _icc_many(y: np.ndarray) -> np.ndarray:
    """ICC(A,1) of each (n x k) table in a (draws x n x k) stack; NaN where it is undefined."""
    _, n, k = y.shape
    grand = y.mean(axis=(1, 2))
    ss_rows = k * ((y.mean(axis=2) - grand[:, None]) ** 2).sum(axis=1)
    ss_cols = n * ((y.mean(axis=1) - grand[:, None]) ** 2).sum(axis=1)
    ss_err = ((y - grand[:, None, None]) ** 2).sum(axis=(1, 2)) - ss_rows - ss_cols
    msr = ss_rows / (n - 1)
    msc = ss_cols / (k - 1)
    mse = ss_err / ((n - 1) * (k - 1))
    den = msr + (k - 1) * mse + k * (msc - mse) / n
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(den > 0, (msr - mse) / den, np.nan)


def icc_a1(matrix: np.ndarray) -> float:
    """ICC(A,1) of an n-players x k-runs table (McGraw and Wong 1996, case 2A). NaN when it is undefined."""
    y = np.asarray(matrix, dtype=float)
    if y.ndim != 2 or y.shape[0] < 2 or y.shape[1] < 2 or not np.isfinite(y).all():
        raise ValueError("ICC needs a table of at least 2 players x 2 runs, all finite")
    return float(_icc_many(y[None])[0])


def icc_interval(matrix: np.ndarray, seed: int = 0, boot: int = BOOT) -> tuple[float, float, float]:
    """ICC(A,1) with a percentile bootstrap 95% interval over players (draws that are undefined are dropped)."""
    y = np.asarray(matrix, dtype=float)
    point = icc_a1(y)
    rng = np.random.default_rng(seed)
    n = y.shape[0]
    got = _icc_many(y[rng.integers(0, n, size=(boot, n))])
    got = got[np.isfinite(got)]
    if got.size < boot // 2:
        return point, float("nan"), float("nan")
    lo, hi = np.percentile(got, [2.5, 97.5])
    return point, float(lo), float(hi)


def sem_mdc(matrix: np.ndarray, icc: float) -> tuple[float, float]:
    """(SEM, MDC95) from the table's overall SD and the ICC."""
    y = np.asarray(matrix, dtype=float)
    sd = float(np.std(y, ddof=1))
    sem = sd * math.sqrt(max(0.0, 1.0 - icc)) if math.isfinite(icc) else float("nan")
    return sem, Z95 * math.sqrt(2.0) * sem


def tiers(items: Sequence[tuple[str, float, float, float]], better: str) -> dict[str, int]:
    """{key: tier} for (key, value, lo, hi) items, tier 1 the best. Ordered by value, best first (key breaks ties).

    A player starts a new tier only when their interval does not reach the current tier leader's interval."""
    if better not in BETTER:
        raise ValueError(f"better must be one of {', '.join(BETTER)}")
    sign = 1.0 if better == "higher" else -1.0
    order = sorted(items, key=lambda it: (-sign * it[1], it[0]))
    out: dict[str, int] = {}
    tier, leader = 0, None
    for key, _v, lo, hi in order:
        if leader is None:
            tier, leader = 1, (lo, hi)
        else:
            overlaps = hi >= leader[0] if better == "higher" else lo <= leader[1]
            if not overlaps:
                tier, leader = tier + 1, (lo, hi)
        out[key] = tier
    return out


def percentile(value: float, pool: Sequence[float], better: str) -> float:
    """Percent of the pool this value beats, ties counted half: 100 = better than everyone."""
    p = np.asarray(pool, dtype=float)
    if p.size == 0:
        raise ValueError("a percentile needs a pool")
    if better == "higher":
        below, equal = float((p < value).sum()), float((p == value).sum())
    else:
        below, equal = float((p > value).sum()), float((p == value).sum())
    return 100.0 * (below + 0.5 * equal) / p.size


__all__ = ["BETTER", "BOOT", "KINDS", "Summary", "Z95", "icc_a1", "icc_interval", "percentile", "sem_mdc",
           "summarise", "tiers", "wilson"]
