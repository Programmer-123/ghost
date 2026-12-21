"""Did the buzz change the swing? One comparison, one answer. Owner: aryan.

Early swings against silent swings, on the five numbers in plan.PRIMARY at once.

  1. Each number becomes a normal score: its rank among the recording's early and silent swings, spread over a bell
     curve. One wild swing then counts as "the largest", not as ten times the largest.
  2. T = (mean early - mean silent) / standard error, per number. The test's one figure is the largest |T| of the five.
  3. Its p value comes from the draw itself. Inside every group of ten the early and silent labels are shuffled again,
     PERMS times, and p is the share of shuffles with a largest |T| at least as big. Taking the largest of five each
     time is what pays for looking at five numbers.

The effect sizes are plain differences of means in the number's own unit, with a 95% interval (bootstrap within
recording and arm). "Smallest change this could catch" is the difference such a test finds 8 times in 10.

The late swings get the same test against silent. They can't change before contact unless the buzz shakes the sensor.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
from scipy import stats as st

from buzz.plan import AFTER, ALPHA, EARLY, LATE, MIN_SWINGS, OVERLAP_SHARE, PRIMARY, SILENT
from buzz.trials import PEAK_S, Swing

PERMS = 5000
BOOTS = 2000
POWER_Z = 0.8416  # 80% power
KEEP, DROP, WAIT, UNSURE = "KEEP", "DROP", "WAIT", "UNSURE"
SHAKE_S = (0.0, 0.6)  # with no bench check: the buzz may shake the sensor this long after the call (ASSUMED)


@dataclass
class Effect:
    name: str
    silent_mean: float
    silent_sd: float
    diff: float
    low: float
    high: float
    smallest: float  # the change this many swings would catch 8 times in 10, all five numbers paid for
    p: float  # corrected for the number of numbers tested together


@dataclass
class Result:
    verdict: str
    why: str
    counts: dict[str, int]  # arm -> swings with numbers
    missed: dict[str, tuple[int, int]]  # arm -> (racket back but no contact, all)
    p: float | None = None
    primary: list[Effect] = field(default_factory=list)
    late: list[Effect] = field(default_factory=list)
    late_p: float | None = None
    after: list[Effect] = field(default_factory=list)
    lead_ms: dict[str, tuple[float, float, float]] = field(default_factory=dict)  # arm -> 10th, 50th, 90th percentile
    overlap: float = 0.0  # share of early buzzes that may still shake the sensor in the 0.15 s before contact


def p_text(p: float) -> str:
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


def _stack(swings: Sequence[Swing], names: Sequence[str]) -> np.ndarray:
    return np.array([[s.values[n] for n in names] for s in swings], float).reshape(len(swings), len(names))


def _codes(keys: Sequence[object]) -> np.ndarray:
    order = {k: i for i, k in enumerate(dict.fromkeys(keys))}
    return np.array([order[k] for k in keys], int)


def _scores(V: np.ndarray, rec: np.ndarray) -> np.ndarray:
    out = np.zeros_like(V)
    for r in np.unique(rec):
        i = rec == r
        out[i] = st.norm.ppf((st.rankdata(V[i], axis=0) - 0.5) / i.sum())
    return out


def _t(Z: np.ndarray, on: np.ndarray) -> np.ndarray:
    """(..., numbers) T for every row of the boolean labels `on` (..., swings)."""
    n1 = on.sum(axis=-1, keepdims=True).astype(float)
    n0 = on.shape[-1] - n1
    s1 = on @ Z
    total, squares = Z.sum(axis=0), (Z ** 2).sum(axis=0)
    m1, m0 = s1 / n1, (total - s1) / n0
    pooled = (squares - n1 * m1 ** 2 - n0 * m0 ** 2) / (n1 + n0 - 2)
    return (m1 - m0) / np.sqrt(np.maximum(pooled, 1e-12) * (1 / n1 + 1 / n0))


def _shuffled(on: np.ndarray, strata: np.ndarray, perms: int, rng: np.random.Generator) -> np.ndarray:
    """(perms, swings) labels, reshuffled inside every stratum."""
    order = np.argsort(strata, kind="stable")
    keys = strata[order][None, :] + rng.random((perms, on.size))
    out = np.empty((perms, on.size))
    out[:, order] = on[order].astype(float)[np.argsort(keys, axis=1)]
    return out


def compare(a: Sequence[Swing], b: Sequence[Swing], names: Sequence[str], rng: np.random.Generator,
            perms: int = PERMS, boots: int = BOOTS) -> tuple[float, list[Effect]]:
    """(the one p value, each number's effect) for arm a against arm b."""
    both = list(a) + list(b)
    V = _stack(both, names)
    on = np.r_[np.ones(len(a)), np.zeros(len(b))].astype(bool)
    rec = _codes([s.recording for s in both])
    strata = _codes([(s.recording, s.group) for s in both])
    Z = _scores(V, rec)
    t = np.abs(_t(Z, on.astype(float)))
    null = np.abs(_t(Z, _shuffled(on, strata, perms, rng))).max(axis=1)
    p_each = (1 + (null[:, None] >= t[None, :] - 1e-9).sum(axis=0)) / (perms + 1)
    crit = float(np.quantile(null, 1 - ALPHA))

    centred = V.copy()
    for r in np.unique(rec):
        centred[rec == r] -= V[(rec == r)].mean(axis=0)
    D = np.empty((boots, len(names)))
    if boots:
        parts = [np.flatnonzero((rec == r) & (on == k)) for r in np.unique(rec) for k in (True, False)]
        picks = [p[rng.integers(0, p.size, (boots, p.size))] for p in parts if p.size]
        up = np.concatenate([x for x in picks if on[x[0, 0]]], axis=1)
        down = np.concatenate([x for x in picks if not on[x[0, 0]]], axis=1)
        D = centred[up].mean(axis=1) - centred[down].mean(axis=1)
    out = []
    for j, name in enumerate(names):
        x, y = centred[on, j], centred[~on, j]
        sd = float(np.sqrt((x.var(ddof=1) * (x.size - 1) + y.var(ddof=1) * (y.size - 1)) / (x.size + y.size - 2)))
        low, high = np.percentile(D[:, j], [2.5, 97.5]) if boots else (np.nan, np.nan)
        out.append(Effect(name, float(V[~on, j].mean()), float(y.std(ddof=1)), float(x.mean() - y.mean()), float(low),
                          float(high), (crit + POWER_Z) * sd * float(np.sqrt(1 / x.size + 1 / y.size)), float(p_each[j])))
    return float(p_each.min()), out


def overlap_share(early: Sequence[Swing], shake_s: tuple[float, float]) -> float:
    """Share of early buzzes whose shaking could reach into the window the numbers are read from."""
    if not early:
        return 0.0
    return float(np.mean([s.buzz_s + shake_s[1] > s.contact_s - PEAK_S and s.buzz_s + shake_s[0] < s.contact_s
                          for s in early]))


def analyse(swings: Sequence[Swing], shake_s: tuple[float, float] = SHAKE_S, seed: int = 0, perms: int = PERMS,
            boots: int = BOOTS, min_swings: int = MIN_SWINGS) -> Result:
    """The registered rule on every swing of the test, from all its recordings."""
    good = {a: [s for s in swings if s.arm == a and s.values] for a in (EARLY, SILENT, LATE)}
    counts = {a: len(v) for a, v in good.items()}
    missed = {a: (sum(1 for s in swings if s.arm == a and s.contact_s is None), sum(1 for s in swings if s.arm == a))
              for a in good}
    n = sum(counts.values())
    if n < min_swings:
        return Result(WAIT, f"{n} of {min_swings} swings. Nothing is compared until {min_swings}, so that an early peek "
                      "can't decide it.", counts, missed)
    rng = np.random.default_rng(seed)
    names = list(PRIMARY)
    p, primary = compare(good[EARLY], good[SILENT], names, rng, perms, boots)
    late_p, late = compare(good[LATE], good[SILENT], names, rng, perms, boots)
    _, after = compare(good[LATE], good[SILENT], list(AFTER), rng, perms, boots)
    lead = {a: tuple(np.percentile([1000 * (s.contact_s - s.buzz_s) for s in good[a]], [10, 50, 90]))
            for a in (EARLY, LATE)}
    over = overlap_share(good[EARLY], shake_s)
    out = Result(DROP, "", counts, missed, p, primary, late, late_p, after, lead, over)
    best = min(primary, key=lambda e: e.p)
    twin = next(e for e in late if e.name == best.name)
    if p >= ALPHA:
        out.why = (f"With {n} swings, a buzz in time to act on made no difference the test can see ({p_text(p)}).")
    elif over > OVERLAP_SHARE and twin.p < ALPHA and np.sign(twin.diff) == np.sign(best.diff):
        out.verdict = UNSURE
        out.why = (f"The numbers moved ({p_text(p)}), but they moved the same way when the buzz came too late to act on, "
                   f"and {100 * over:.0f}% of the early buzzes could still be shaking the watch at contact. This may be "
                   "the sensor, not the swing: check it on the video.")
    else:
        out.verdict = KEEP
        out.why = f"A buzz in time to act on changed the swing ({p_text(p)})."
    return out
