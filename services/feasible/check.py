"""One ghost against one envelope: FEASIBLE, STRETCH or INFEASIBLE, with the joint that binds. Owner: aryan.

Each check's excess is a share: for a peak, peak / limit - 1; for a range of motion, how far the ghost's lowest or
highest angle goes past the range, divided by the range's width. The verdict is FEASIBLE when no excess is above 0,
STRETCH when the largest is at most STRETCH_SHARE, INFEASIBLE above that. Bones: a ghost frame fails when a bone is
longer than the base swing's own longest for that bone, over its whole even run, plus BONE_TOL of its median (the
review's one-sided rule; physics/ghost.py says its edits never lengthen a bone). A ghost that fails it is INFEASIBLE
whatever its joints do. The registered rule (any bone changing by more than BONE_TOL of its median, frame by frame
inside the window) is kept as bone_change_registered so validate can print what it gave.
The proximal-to-distal order of peak speeds (shoulder turn, shoulder, elbow, wrist) is a REPORT only.
"""

from __future__ import annotations

import numpy as np

from feasible.core import (BONE_TOL, CHAIN, FEASIBLE, INFEASIBLE, STRETCH, STRETCH_SHARE, UNUSABLE, Excess, Signals,
                           Verdict)
from feasible.envelope import POPULATION, Envelope, peaks


def excesses(sig: Signals, env: Envelope) -> list[Excess]:
    """Every check the envelope has a limit for and the ghost has a number for."""
    out = []
    for key, val in peaks(sig).items():
        lim = env.limits.get(key)
        if lim is None:
            continue
        j, q = key
        if q == "rom":
            lo, hi = val  # type: ignore[misc]
            width = max(lim.high - float(lim.low), 1e-9)
            over, under = hi - lim.high, float(lim.low) - lo
            if over >= under:
                out.append(Excess(j, q, hi, lim.high, over / width))
            else:
                out.append(Excess(j, q, lo, float(lim.low), under / width))
        else:
            out.append(Excess(j, q, float(val), lim.high, float(val) / max(lim.high, 1e-12) - 1.0))  # type: ignore
    return out


def _bones(sig: Signals, window_only: bool) -> np.ndarray:
    b = np.asarray(sig.bones, dtype=float)
    if window_only and sig.win is not None:
        b = b[sig.win[0]:sig.win[1]]
    return b


def bone_change(ghost: Signals, base: Signals) -> float:
    """The review's one-sided rule: how far the ghost's longest frame of any bone goes past the base swing's own
    longest for that bone (over its whole even run), as a share of the bone's median. Above BONE_TOL fails."""
    g, b = _bones(ghost, False), _bones(base, False)
    if g.ndim != 2 or b.ndim != 2 or g.shape[1] != b.shape[1]:
        raise ValueError(f"the ghost has {g.shape} bone lengths and its base swing {b.shape}: they must hold the same "
                         "bones")
    ok = np.isfinite(b).any(axis=0)  # a bone never seen (no racket in the file) is left out
    if not ok.any():
        return 0.0
    g, b = g[:, ok], b[:, ok]
    with np.errstate(invalid="ignore", divide="ignore"):
        rel = (g - np.nanmax(b, axis=0)) / np.nanmedian(b, axis=0)
    return float(np.nanmax(rel)) if np.isfinite(rel).any() else 0.0


def bone_change_registered(ghost: Signals, base: Signals) -> float:
    """The registered rule, before the review's fix: the largest change of any bone between ghost and base, frame
    by frame inside the window, as a share of the base's median."""
    g, b = _bones(ghost, True), _bones(base, True)
    if g.shape != b.shape:
        raise ValueError(f"the ghost has {g.shape} bone lengths and its base swing {b.shape}: they must match frame "
                         "for frame")
    ok = np.isfinite(b).any(axis=0)
    if not ok.any():
        return 0.0
    g, b = g[:, ok], b[:, ok]
    with np.errstate(invalid="ignore", divide="ignore"):
        rel = np.abs(g - b) / np.nanmedian(b, axis=0)
    return float(np.nanmax(rel)) if np.isfinite(rel).any() else 0.0


def chain_order(sig: Signals) -> tuple[str, ...] | None:
    if not all(j in sig.peak_time for j in CHAIN):
        return None
    return tuple(sorted(CHAIN, key=lambda j: (sig.peak_time[j], CHAIN.index(j))))


def order_kept(ghost: Signals, base: Signals | None) -> bool | None:
    """REPORT only: the ghost's order of peak speeds is the base swing's (or, with no base, hips out to hand)."""
    g = chain_order(ghost)
    if g is None:
        return None
    want = chain_order(base) if base is not None else CHAIN
    return None if want is None else g == want


def verdict(ghost: Signals, env: Envelope, base: Signals | None = None,
            stretch_share: float = STRETCH_SHARE, bone_rule: str = "fixed",
            skip: frozenset | set = frozenset(), decide: tuple[str, ...] | None = None,
            unusable_when_empty: bool = False) -> Verdict:
    """skip: (joint, quantity) checks left out (the base swing itself breaks them); decide: the quantities that
    decide (the others are kept as REPORT checks); unusable_when_empty: UNUSABLE when no deciding check is left."""
    if bone_rule not in ("fixed", "registered"):
        raise ValueError(f"bone_rule must be 'fixed' or 'registered', got {bone_rule!r}")
    every = excesses(ghost, env)
    dropped = tuple(e for e in every if (e.joint, e.quantity) in skip)
    kept = [e for e in every if (e.joint, e.quantity) not in skip]
    ex = kept if decide is None else [e for e in kept if e.quantity in decide]
    report = () if decide is None else tuple(e for e in kept if e.quantity not in decide)
    bones_ok, change = None, None
    if base is not None:
        change = bone_change(ghost, base) if bone_rule == "fixed" else bone_change_registered(ghost, base)
        bones_ok = change <= BONE_TOL
    worst = max(ex, key=lambda e: e.share) if ex else None
    share = worst.share if worst else 0.0
    if bones_ok is False:  # the bone's change past what is allowed, as a share of the bone
        v, joint, qty, pct = INFEASIBLE, "bones", "length", 100.0 * (float(change) - BONE_TOL)
    elif worst is None and unusable_when_empty:
        v, joint, qty, pct = UNUSABLE, None, None, 0.0
    elif worst is None or share <= 0:
        v, joint, qty, pct = FEASIBLE, (worst.joint if worst else None), (worst.quantity if worst else None), \
            100.0 * share
    else:
        v = STRETCH if share <= stretch_share else INFEASIBLE
        joint, qty, pct = worst.joint, worst.quantity, 100.0 * share
    return Verdict(verdict=v, binding_joint=joint, binding_quantity=qty, excess_pct=float(pct), checks=tuple(ex),
                   bones_ok=bones_ok, bone_change=change, order_kept=order_kept(ghost, base),
                   population_only=env.source == POPULATION, n_checks=len(ex), dropped=dropped,
                   report_checks=report, bone_rule=bone_rule)


def joint_excess(sig: Signals, env: Envelope) -> dict[str, float]:
    """joint -> its largest excess share over every quantity the envelope has for it."""
    out: dict[str, float] = {}
    for e in excesses(sig, env):
        out[e.joint] = max(out.get(e.joint, -np.inf), e.share)
    return out


__all__ = ["bone_change", "bone_change_registered", "chain_order", "excesses", "joint_excess", "order_kept",
           "verdict"]
