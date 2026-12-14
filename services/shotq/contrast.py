"""Good shots against bad ones on body measures: d, a within-block permutation test, held-out blocks. Owner: aryan.

Pre-registered (constants below, fixed before any real session was scored):

- Measures: MEASURES, the short list of body and watch numbers at contact. A measure absent from the table, or
  with fewer than MIN_PER_GROUP values in either group, is "not enough data".
- d = (mean_good - mean_bad) / pooled sd. Its p value (after review) is a within-block permutation test: the good
  and bad labels are shuffled within each session block PERM times (seeded), and
  p = (1 + #{|d_perm| >= |d_obs|}) / (PERM + 1), two-sided. The bootstrap interval (BOOT resamples, each group
  resampled within itself, at 1 - ALPHA / m) is shown for reading only: as the decision it ran at about twice its
  nominal false rate on MOCK sessions (the percentile bootstrap is too narrow this far into its tails with ~20 good
  shots), so it no longer decides anything.
- Held-out blocks: the session's blocks when at least MIN_BLOCKS of them hold both groups, else HOLDOUT_K
  contiguous runs of hits in time order (pseudo-blocks). Each block in turn is held out: d is worked out on the
  other blocks and on the held-out one; a fold counts when both sides have MIN_FOLD_PER_GROUP of each group.
- A measure "separates" only when p <= ALPHA / m (Bonferroni over the m measures with enough data) AND at least
  AGREE_MIN of at least two counted folds give the held-out d the training d's sign. Otherwise "no clear
  difference". The held-out rule is a stability check on the same session (the held-out blocks are inside the data
  the test used), not an out-of-sample confirmation; it almost never vetoes a small p.
- Detectable d (two-sided, ALPHA / m, POWER): (z_(1 - ALPHA / 2m) + z_POWER) * sqrt(1/n_good + 1/n_bad), about
  16 / d^2 shots per group at ALPHA = 0.05 for one measure.
- Confounders shown, never adjusted away: the hit's place in the session (block order and time), minutes since
  warm-up, the session's ball temperature, and d after removing each block's mean (block-centred d). A gap of
  CONFOUND_D or more in time order or minutes between good and bad shots raises a warning.

Report only: nothing here feeds the coach, the model, the measuring code or the trials.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.stats import norm

from shotq.rule import BAD, GOOD, finite

MEASURES = ("elbow_deg", "shoulder_turn_deg", "stance_deg", "contact_height_m", "hand_vs_front_foot_m",
            "peak_rot_dps", "forearm_roll_deg")
MIN_PER_GROUP = 8  # values per group before a measure is compared at all
ALPHA = 0.05
POWER = 0.80
BOOT = 2000
PERM = 2000  # within-block permutations for the p value (after review)
MIN_BLOCKS = 3  # real blocks holding both groups before they are the held-out units
HOLDOUT_K = 3  # otherwise this many contiguous runs of hits in time order
MIN_FOLD_PER_GROUP = 2
AGREE_MIN = 2.0 / 3.0
CONFOUND_D = 0.5

SEPARATES, NO_CLEAR, NOT_ENOUGH = "separates", "no clear difference", "not enough data"


class ContrastError(ValueError):
    """Inputs that cannot be contrasted (lengths that do not match)."""


def cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    """(mean a - mean b) / pooled sd; NaN when either group has fewer than 2 values or the pooled sd is 0."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    n1, n2 = a.size, b.size
    if n1 < 2 or n2 < 2:
        return float("nan")
    sp = math.sqrt(((n1 - 1) * a.var(ddof=1) + (n2 - 1) * b.var(ddof=1)) / (n1 + n2 - 2))
    return float((a.mean() - b.mean()) / sp) if sp > 0 else float("nan")


def boot_d(a: np.ndarray, b: np.ndarray, rng: np.random.Generator, n_boot: int, level: float) -> tuple[float, float]:
    """Percentile bootstrap interval of Cohen's d at this level, each group resampled within itself."""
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


def within_block_shuffles(g: np.ndarray, codes: np.ndarray, rng: np.random.Generator, n_perm: int) -> np.ndarray:
    """n_perm rows of the boolean labels g, each shuffled within the blocks given by integer codes."""
    order = np.argsort(codes, kind="stable")  # positions grouped by block
    shuffled = np.argsort(codes[order][None, :] + rng.random((n_perm, g.size)), axis=1)  # stays inside its block
    gp = np.empty((n_perm, g.size), bool)
    gp[:, order] = g[order][shuffled]
    return gp


def perm_p(values: np.ndarray, groups: np.ndarray, blocks: np.ndarray, rng: np.random.Generator,
           n_perm: int = PERM) -> float:
    """Two-sided within-block permutation p value of Cohen's d: good/bad labels shuffled within each block."""
    v = np.asarray(values, float)
    g = np.asarray(groups) == GOOD
    codes = np.unique(np.asarray(blocks, object).astype(str), return_inverse=True)[1]
    d_obs = cohens_d(v[g], v[~g])
    if not math.isfinite(d_obs):
        return float("nan")
    gp = within_block_shuffles(g, codes, rng, n_perm)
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
    """The smallest |d| a two-sided test at alpha finds with this power, for these group sizes."""
    if n1 < 2 or n2 < 2:
        return float("inf")
    return float((norm.ppf(1.0 - alpha / 2.0) + norm.ppf(power)) * math.sqrt(1.0 / n1 + 1.0 / n2))


def per_group_needed(d: float, alpha: float = ALPHA, power: float = POWER) -> int:
    """Shots per group needed to find |d| at alpha with this power (about 16 / d^2 at 0.05 and 0.8)."""
    return int(math.ceil(2.0 * (norm.ppf(1.0 - alpha / 2.0) + norm.ppf(power)) ** 2 / d ** 2))


def folds_for(blocks: list[str], groups: np.ndarray) -> tuple[np.ndarray, str]:
    """A fold number per shot: real blocks when MIN_BLOCKS of them hold both groups, else HOLDOUT_K runs in order."""
    names = list(dict.fromkeys(blocks))
    both = [n for n in names if any(g == GOOD for g, b in zip(groups, blocks) if b == n)
            and any(g == BAD for g, b in zip(groups, blocks) if b == n)]
    if len(both) >= MIN_BLOCKS:
        idx = {n: k for k, n in enumerate(names)}
        return np.array([idx[b] for b in blocks]), f"session blocks ({len(names)})"
    n = len(blocks)
    k = np.minimum((np.arange(n) * HOLDOUT_K) // max(n, 1), HOLDOUT_K - 1)
    return k, f"{HOLDOUT_K} runs of hits in time order (fewer than {MIN_BLOCKS} blocks hold both groups)"


def holdout(values: np.ndarray, groups: np.ndarray, folds: np.ndarray) -> dict[str, Any]:
    """Each fold held out in turn: training d's sign against held-out d's sign."""
    out = []
    for k in np.unique(folds):
        te, tr = folds == k, folds != k
        g_te, b_te = values[te & (groups == GOOD)], values[te & (groups == BAD)]
        g_tr, b_tr = values[tr & (groups == GOOD)], values[tr & (groups == BAD)]
        if min(g_te.size, b_te.size, g_tr.size, b_tr.size) < MIN_FOLD_PER_GROUP:
            continue
        d_tr, d_te = cohens_d(g_tr, b_tr), cohens_d(g_te, b_te)
        if not (math.isfinite(d_tr) and math.isfinite(d_te)):
            continue
        out.append({"fold": int(k), "d_train": d_tr, "d_held_out": d_te,
                    "agree": bool(np.sign(d_tr) == np.sign(d_te))})
    n = len(out)
    share = sum(f["agree"] for f in out) / n if n else float("nan")
    return {"folds": out, "counted": n, "agree_share": share, "passes": bool(n >= 2 and share >= AGREE_MIN)}


def _block_centred(values: np.ndarray, blocks: np.ndarray) -> np.ndarray:
    out = values.copy()
    for b in np.unique(blocks):
        m = blocks == b
        out[m] = values[m] - values[m].mean()
    return out


@dataclass
class ContrastInput:
    """Labelled shots only (good or bad), in hit order."""
    groups: np.ndarray  # GOOD or BAD per shot
    blocks: list[str]
    order: np.ndarray  # place in the session, 0 = first
    minutes: np.ndarray  # minutes since warm-up (NaN when unknown)
    body: dict[str, np.ndarray]  # measure -> values (NaN when missing)


def contrast(ci: ContrastInput, seed: int = 0, n_boot: int = BOOT,
             measures: tuple[str, ...] = MEASURES, n_perm: int = PERM) -> dict[str, Any]:
    """The report for one player's session (module doc). Pure: the same input and seed give the same report."""
    rng = np.random.default_rng(seed)
    g = np.asarray(ci.groups)
    n = g.size
    if any(len(v) != n for v in ci.body.values()) or len(ci.blocks) != n:
        raise ContrastError("every measure needs one value per labelled shot")
    n_good, n_bad = int((g == GOOD).sum()), int((g == BAD).sum())
    folds, fold_how = folds_for(ci.blocks, g)
    usable = []
    for m in measures:
        v = ci.body.get(m)
        if v is None:
            continue
        ok = np.isfinite(v)
        if (ok & (g == GOOD)).sum() >= MIN_PER_GROUP and (ok & (g == BAD)).sum() >= MIN_PER_GROUP:
            usable.append(m)
    m_tests = max(len(usable), 1)
    level = 1.0 - ALPHA / m_tests
    rows = []
    for m in measures:
        v = ci.body.get(m)
        if v is None:
            rows.append({"measure": m, "verdict": NOT_ENOUGH, "why": "not in the hit table"})
            continue
        ok = np.isfinite(v)
        a, b = v[ok & (g == GOOD)], v[ok & (g == BAD)]
        row: dict[str, Any] = {"measure": m, "n_good": int(a.size), "n_bad": int(b.size)}
        if m not in usable:
            row.update(verdict=NOT_ENOUGH, why=f"fewer than {MIN_PER_GROUP} values in a group")
            rows.append(row)
            continue
        d = cohens_d(a, b)
        lo, hi = boot_d(a, b, rng, n_boot, level)
        ho = holdout(v[ok], g[ok], folds[ok])
        bc = _block_centred(v[ok], np.asarray(ci.blocks, object)[ok])
        d_bc = cohens_d(bc[g[ok] == GOOD], bc[g[ok] == BAD])
        excl = bool(math.isfinite(lo) and math.isfinite(hi) and (lo > 0 or hi < 0))
        p = perm_p(v[ok], g[ok], np.asarray(ci.blocks, object)[ok], rng, n_perm)
        sig = bool(math.isfinite(p) and p <= ALPHA / m_tests)
        verdict = SEPARATES if sig and ho["passes"] else NO_CLEAR
        row.update(mean_good=float(a.mean()), mean_bad=float(b.mean()), sd_good=float(a.std(ddof=1)),
                   sd_bad=float(b.std(ddof=1)), d=d, ci_level=level, ci_low=lo, ci_high=hi, ci_excludes_0=excl,
                   ci_note="display only; the decision is the permutation p", p_perm=p, p_bar=ALPHA / m_tests,
                   d_block_centred=d_bc, held_out=ho,
                   detectable_d=detectable_d(int(a.size), int(b.size), ALPHA / m_tests), verdict=verdict,
                   direction=("" if verdict != SEPARATES else
                              "higher in good shots" if d > 0 else "lower in good shots"))
        rows.append(row)
    conf = confounders(ci, g)
    enough = n_good >= MIN_PER_GROUP and n_bad >= MIN_PER_GROUP and bool(usable)
    return {
        "status": "ok" if enough else NOT_ENOUGH,
        "n_good": n_good, "n_bad": n_bad, "measures_tested": len(usable), "ci_level": level,
        "holdout_units": fold_how,
        "detectable_d_all_labelled": detectable_d(n_good, n_bad, ALPHA / m_tests),
        "rule_of_thumb": "about 16 / d^2 shots per group find d at 0.05 with 80% power (one measure); "
                         f"d = 0.5 needs {per_group_needed(0.5)} per group, d = 1.0 needs {per_group_needed(1.0)}",
        "multiple_comparisons": "no measure had enough values in both groups, so nothing was tested" if not usable
        else f"{len(usable)} measures tested; a measure separates only when its within-block permutation p is at "
             f"most {ALPHA} / {m_tests} (Bonferroni) and the held-out stability check passes, so with no real link "
             f"the chance of any false 'separates' is about {ALPHA} or less (validate C2b). The bootstrap interval "
             "is shown for reading only. A 'separates' is a lead to test on court, not a cause.",
        "test": f"within-block permutation, {n_perm} shuffles, two-sided on |d|; bootstrap interval display only",
        "measures": rows, "confounders": conf, "seed": seed, "boot": n_boot,
    }


def confounders(ci: ContrastInput, g: np.ndarray) -> dict[str, Any]:
    out: dict[str, Any] = {}
    warn = []
    for name, v in (("place_in_session", ci.order.astype(float)), ("minutes_since_warmup", ci.minutes)):
        ok = np.isfinite(v)
        a, b = v[ok & (g == GOOD)], v[ok & (g == BAD)]
        d = cohens_d(a, b)
        out[name] = {"mean_good": float(a.mean()) if a.size else None,
                     "mean_bad": float(b.mean()) if b.size else None, "d": d if math.isfinite(d) else None}
        if math.isfinite(d) and abs(d) >= CONFOUND_D:
            warn.append(f"good and bad shots differ in {name.replace('_', ' ')} (d {d:+.2f}): a warming ball, "
                        "tiredness or practice could explain a body difference")
    blocks: dict[str, dict[str, int]] = {}
    for b, gg in zip(ci.blocks, g):
        blocks.setdefault(b, {GOOD: 0, BAD: 0})[str(gg)] += 1
    out["blocks"] = blocks
    out["warnings"] = warn
    return out


def build_input(labels: list[Any], infos: list[Any], measures: tuple[str, ...] = MEASURES) -> ContrastInput:
    """The labelled (good or bad) shots from shotq.rule's ShotLabels and shotq.outcomes' HitInfos."""
    keep = [(lab, inf) for lab, inf in zip(labels, infos) if lab.label in (GOOD, BAD)]
    body = {m: np.array([finite(inf.body.get(m)) if finite(inf.body.get(m)) is not None else np.nan
                         for _, inf in keep], float) for m in measures if any(m in inf.body for _, inf in keep)}
    return ContrastInput(groups=np.array([lab.label for lab, _ in keep], object),
                         blocks=[inf.block for _, inf in keep],
                         order=np.array([inf.order for _, inf in keep], float),
                         minutes=np.array([np.nan if inf.minutes_since_warmup is None else inf.minutes_since_warmup
                                           for _, inf in keep], float),
                         body=body)
