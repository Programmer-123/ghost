"""What a block's in-zone drives did differently from its misses, on body measures at contact. Owner: aryan.

The statistics are shotq contrast's (shotq/contrast.py, pre-registered 13 Dec 2026), copied here with credit
because nothing outside shotq may import it: Cohen's d of in-zone against missed drives, a two-sided within-block
permutation p (PERM shuffles, seeded; one block, so a plain shuffle), the percentile bootstrap drawn first for the
same random stream (display only, as in shotq), Bonferroni over the measures with enough values, and the
held-out check over HOLDOUT_K runs of drives in time order. A measure "separates" only when p <= ALPHA / m and
the held-out check passes; below MIN_PER_GROUP values in either group it is "not enough data". On shotq's
standard box the groups are shotq's good and bad under its wall rule, and tests/test_stats.py checks that this
copy gives shotq contrast's own d, p and verdicts, run as a subprocess on the same block.

Why a copy and not shotq contrast itself: a block's box may be another size than shotq's (targets:
half_width_m, half_height_m), and then the groups are the zone's, which shotq can't take. Drives too close to
call are in neither group.

Below the minimum, `leads` gives the largest gaps between the two groups' medians (at least LEAD_MIN drives in
each), ranked by |d|: untested, a place to look, never a finding. Report only.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.stats import norm

# shotq/contrast.py's constants, copied (tests/test_stats.py checks them against its text)
MEASURES = ("elbow_deg", "shoulder_turn_deg", "stance_deg", "contact_height_m", "hand_vs_front_foot_m",
            "peak_rot_dps", "forearm_roll_deg")
MIN_PER_GROUP = 8
ALPHA = 0.05
POWER = 0.80
BOOT = 2000
PERM = 2000
HOLDOUT_K = 3
MIN_FOLD_PER_GROUP = 2
AGREE_MIN = 2.0 / 3.0
LEAD_MIN = 4  # drives in each group before an untested gap is shown at all (this package's choice)
SEPARATES, NO_CLEAR, NOT_ENOUGH = "separates", "no clear difference", "not enough data"
# Each measure in plain words, and the unit it is shown in with the factor from its column's unit.
WORDS = {"elbow_deg": ("elbow angle at contact (bigger is straighter)", "deg", 1.0),
         "shoulder_turn_deg": ("shoulder turn", "deg", 1.0),
         "stance_deg": ("stance angle (bigger is more open)", "deg", 1.0),
         "contact_height_m": ("contact height", "cm", 100.0),
         "hand_vs_front_foot_m": ("hand in front of your front foot at contact", "cm", 100.0),
         "peak_rot_dps": ("peak racket-arm rotation (watch)", "deg/s", 1.0),
         "forearm_roll_deg": ("forearm roll at contact (watch)", "deg", 1.0)}


def cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    n1, n2 = a.size, b.size
    if n1 < 2 or n2 < 2:
        return float("nan")
    sp = math.sqrt(((n1 - 1) * a.var(ddof=1) + (n2 - 1) * b.var(ddof=1)) / (n1 + n2 - 2))
    return float((a.mean() - b.mean()) / sp) if sp > 0 else float("nan")


def boot_d(a: np.ndarray, b: np.ndarray, rng: np.random.Generator, n_boot: int, level: float) -> tuple[float, float]:
    a, b = np.asarray(a, float), np.asarray(b, float)
    n1, n2 = a.size, b.size
    ia = rng.integers(0, n1, size=(n_boot, n1))
    ib = rng.integers(0, n2, size=(n_boot, n2))
    xa, xb = a[ia], b[ib]
    va, vb = xa.var(axis=1, ddof=1), xb.var(axis=1, ddof=1)
    sp = np.sqrt(((n1 - 1) * va + (n2 - 1) * vb) / (n1 + n2 - 2))
    with np.errstate(divide="ignore", invalid="ignore"):
        d = (xa.mean(axis=1) - xb.mean(axis=1)) / sp
    d = d[np.isfinite(d)]
    if d.size < n_boot // 2:
        return float("nan"), float("nan")
    tail = (1.0 - level) / 2.0
    return float(np.quantile(d, tail)), float(np.quantile(d, 1.0 - tail))


def perm_p(values: np.ndarray, g: np.ndarray, rng: np.random.Generator, n_perm: int = PERM) -> float:
    """shotq's within-block permutation p with every drive in one block."""
    v = np.asarray(values, float)
    g = np.asarray(g, bool)
    codes = np.zeros(v.size, int)
    d_obs = cohens_d(v[g], v[~g])
    if not math.isfinite(d_obs):
        return float("nan")
    order = np.argsort(codes, kind="stable")
    shuffled = np.argsort(codes[order][None, :] + rng.random((n_perm, g.size)), axis=1)
    gp = np.empty((n_perm, g.size), bool)
    gp[:, order] = g[order][shuffled]
    n1 = gp.sum(axis=1)
    n2 = v.size - n1
    s1 = (gp * v).sum(axis=1)
    q1 = (gp * v * v).sum(axis=1)
    s_all, q_all = v.sum(), (v * v).sum()
    with np.errstate(divide="ignore", invalid="ignore"):
        m1, m2 = s1 / n1, (s_all - s1) / n2
        ss1, ss2 = q1 - n1 * m1 ** 2, (q_all - q1) - n2 * m2 ** 2
        sp = np.sqrt((ss1 + ss2) / (v.size - 2))
        dp = (m1 - m2) / sp
    hits = np.sum(np.abs(dp) >= abs(d_obs) - 1e-12)
    return float((1 + hits) / (n_perm + 1))


def detectable_d(n1: int, n2: int, alpha: float = ALPHA, power: float = POWER) -> float:
    if n1 < 2 or n2 < 2:
        return float("inf")
    return float((norm.ppf(1.0 - alpha / 2.0) + norm.ppf(power)) * math.sqrt(1.0 / n1 + 1.0 / n2))


def holdout(values: np.ndarray, g: np.ndarray, folds: np.ndarray) -> dict[str, Any]:
    out = []
    for k in np.unique(folds):
        te, tr = folds == k, folds != k
        g_te, b_te = values[te & g], values[te & ~g]
        g_tr, b_tr = values[tr & g], values[tr & ~g]
        if min(g_te.size, b_te.size, g_tr.size, b_tr.size) < MIN_FOLD_PER_GROUP:
            continue
        d_tr, d_te = cohens_d(g_tr, b_tr), cohens_d(g_te, b_te)
        if not (math.isfinite(d_tr) and math.isfinite(d_te)):
            continue
        out.append(bool(np.sign(d_tr) == np.sign(d_te)))
    n = len(out)
    share = sum(out) / n if n else float("nan")
    return {"counted": n, "agree_share": share, "passes": bool(n >= 2 and share >= AGREE_MIN)}


@dataclass
class Drive:
    """One drive of the block in hit order: in the zone (True) or a miss (False), and its body numbers."""
    hit_id: str
    in_zone: bool
    body: dict[str, float | None]


def _median(v: np.ndarray) -> float | None:
    return float(np.median(v)) if v.size else None


def contrast(drives: list[Drive], seed: int = 0, n_boot: int = BOOT, n_perm: int = PERM,
             measures: tuple[str, ...] = MEASURES) -> dict[str, Any]:
    """shotq contrast's report on one block's in-zone drives against its misses (module doc)."""
    rng = np.random.default_rng(seed)
    g = np.array([d.in_zone for d in drives], bool)
    n = g.size
    n_in, n_miss = int(g.sum()), int((~g).sum())
    folds = np.minimum((np.arange(n) * HOLDOUT_K) // max(n, 1), HOLDOUT_K - 1)
    body = {m: np.array([np.nan if d.body.get(m) is None else float(d.body[m]) for d in drives], float)
            for m in measures if any(m in d.body for d in drives)}
    usable = [m for m, v in body.items()
              if (np.isfinite(v) & g).sum() >= MIN_PER_GROUP and (np.isfinite(v) & ~g).sum() >= MIN_PER_GROUP]
    m_tests = max(len(usable), 1)
    level = 1.0 - ALPHA / m_tests
    rows = []
    for m in measures:
        if m not in body:
            rows.append({"measure": m, "verdict": NOT_ENOUGH, "why": "not in the hit table"})
            continue
        v = body[m]
        ok = np.isfinite(v)
        a, b = v[ok & g], v[ok & ~g]
        row: dict[str, Any] = {"measure": m, "n_in": int(a.size), "n_miss": int(b.size),
                               "median_in": _median(a), "median_miss": _median(b),
                               "d_descriptive": cohens_d(a, b)}
        if m not in usable:
            row.update(verdict=NOT_ENOUGH, why=f"fewer than {MIN_PER_GROUP} values in a group")
            rows.append(row)
            continue
        d = cohens_d(a, b)
        lo, hi = boot_d(a, b, rng, n_boot, level)
        ho = holdout(v[ok], g[ok], folds[ok])
        p = perm_p(v[ok], g[ok], rng, n_perm)
        sig = bool(math.isfinite(p) and p <= ALPHA / m_tests)
        verdict = SEPARATES if sig and ho["passes"] else NO_CLEAR
        row.update(mean_in=float(a.mean()), mean_miss=float(b.mean()), d=d, ci_low=lo, ci_high=hi, p_perm=p,
                   p_bar=ALPHA / m_tests, held_out=ho, verdict=verdict,
                   detectable_d=detectable_d(int(a.size), int(b.size), ALPHA / m_tests),
                   direction="" if verdict != SEPARATES else ("higher" if d > 0 else "lower"))
        rows.append(row)
    return {"status": "ok" if usable else NOT_ENOUGH, "n_in": n_in, "n_miss": n_miss,
            "measures_tested": len(usable), "min_per_group": MIN_PER_GROUP, "alpha": ALPHA,
            "test": f"shotq contrast's statistics (copied): within-block permutation, {n_perm} shuffles, "
                    f"Bonferroni over {m_tests}, held-out over {HOLDOUT_K} runs in time order",
            "measures": rows, "seed": seed}


def leads(result: dict[str, Any], k: int = 2) -> list[dict[str, Any]]:
    """Up to k untested gaps between the groups' medians, largest |d| first, each with LEAD_MIN drives a side."""
    rows = [r for r in result["measures"] if r.get("verdict") != SEPARATES and r.get("n_in", 0) >= LEAD_MIN
            and r.get("n_miss", 0) >= LEAD_MIN and math.isfinite(r.get("d_descriptive", float("nan")))
            and r.get("median_in") is not None and r.get("median_miss") is not None
            and r["median_in"] != r["median_miss"]]
    return sorted(rows, key=lambda r: (-abs(r["d_descriptive"]), r["measure"]))[:k]


def separating(result: dict[str, Any]) -> list[dict[str, Any]]:
    """The measures that separate, strongest first."""
    return sorted((r for r in result["measures"] if r.get("verdict") == SEPARATES),
                  key=lambda r: (r["p_perm"], -abs(r["d"]), r["measure"]))


__all__ = ["Drive", "LEAD_MIN", "MEASURES", "MIN_PER_GROUP", "WORDS", "contrast", "leads", "separating"]
