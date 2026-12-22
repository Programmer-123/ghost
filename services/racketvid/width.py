"""How wide the racket looks beside its length at the hit, and one set of swings against another.

No angle is claimed. A wider look means the face turned towards the phone. From a low phone in the front corner opposite
the hit, that is a more closed face. Two sets of swings compare only when the phone stood in the same spot.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from racketvid.find import Patch

MIN_SWINGS = 8  # readable swings needed in each set
MIN_CHANGE = 0.08  # two normal sets on different videos differed by 0.06
MAX_P = 0.01


@dataclass(frozen=True)
class Reading:
    ratio: float | None
    why_not: str | None = None


def read_swing(patches: list[tuple[float, Patch | None]], hit_s: float, court_px_per_m: float) -> Reading:
    """`patches`: (time, patch) for pictures around the hit. Refuses rather than guesses."""
    seen = [(t, p) for t, p in patches if p is not None and not p.touches_edge]
    if len(seen) < 2:
        return Reading(None, "racket not seen in two pictures")
    t, patch = min(seen, key=lambda s: abs(s[0] - hit_s))
    if abs(t - hit_s) > 0.009:
        return Reading(None, "no picture close enough to the hit")
    if not 0.17 < patch.length_px / court_px_per_m < 0.36:
        return Reading(None, "patch is the wrong size for a racket")
    t2, other = min((s for s in seen if s[0] != t), key=lambda s: abs(s[0] - t))
    moved = np.hypot(*np.subtract(patch.centre_px, other.centre_px)) / court_px_per_m
    if moved / abs(t2 - t) < 3.8:
        return Reading(None, "patch isn't moving like a racket")
    return Reading(float(patch.ratio))


@dataclass(frozen=True)
class Comparison:
    verdict: str  # "wider", "narrower", "no clear change" or "not enough swings"
    change: float | None
    p: float | None
    readable: tuple[int, int]


def compare(before: list[Reading], after: list[Reading], draws: int = 20000, seed: int = 0) -> Comparison:
    """Median against median, with a shuffle test. Says nothing below MIN_SWINGS, MIN_CHANGE or above MAX_P."""
    a = np.array([r.ratio for r in before if r.ratio is not None])
    b = np.array([r.ratio for r in after if r.ratio is not None])
    counts = (len(a), len(b))
    if min(counts) < MIN_SWINGS:
        return Comparison("not enough swings", None, None, counts)
    change = float(np.median(b) - np.median(a))
    rng, both = np.random.default_rng(seed), np.r_[a, b]
    order = rng.permuted(np.tile(both, (draws, 1)), axis=1)
    shuffled = np.median(order[:, len(a) :], axis=1) - np.median(order[:, : len(a)], axis=1)
    p = float((1 + np.sum(np.abs(shuffled) >= abs(change) - 1e-12)) / (draws + 1))
    clear = abs(change) >= MIN_CHANGE and p <= MAX_P
    return Comparison(("wider" if change > 0 else "narrower") if clear else "no clear change", change, p, counts)
