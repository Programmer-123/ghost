"""One ghost against one envelope: FEASIBLE, STRETCH or INFEASIBLE, with the joint that binds. Owner: aryan.

Each check's excess is a share: for a peak, peak / limit - 1; for a range of motion, how far the ghost's lowest or
highest angle goes past the range, divided by the range's width. The verdict is FEASIBLE when no excess is above 0,
STRETCH when the largest is at most STRETCH_SHARE, INFEASIBLE above that. Bones must keep their length (BONE_TOL of
the base swing's median length, frame by frame); a ghost that stretches a bone is INFEASIBLE whatever its joints do.
The proximal-to-distal order of peak speeds (shoulder turn, shoulder, elbow, wrist) is a REPORT only.
"""

from __future__ import annotations

import numpy as np

from feasible.core import (BONE_TOL, CHAIN, FEASIBLE, INFEASIBLE, STRETCH, STRETCH_SHARE, Excess, Signals, Verdict)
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


def bone_change(ghost: Signals, base: Signals) -> float:
    """The largest change of any bone between ghost and base, frame by frame, as a share of the base's median."""
    g, b = np.asarray(ghost.bones, dtype=float), np.asarray(base.bones, dtype=float)
    if g.shape != b.shape:
        raise ValueError(f"the ghost has {g.shape} bone lengths and its base swing {b.shape}: they must match frame "
                         "for frame")
    ok = np.isfinite(b).any(axis=0)  # a bone never seen (no racket in the file) is left out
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
            stretch_share: float = STRETCH_SHARE) -> Verdict:
    ex = excesses(ghost, env)
    bones_ok, change = None, None
    if base is not None:
        change = bone_change(ghost, base)
        bones_ok = change <= BONE_TOL
    worst = max(ex, key=lambda e: e.share) if ex else None
    share = worst.share if worst else 0.0
    if bones_ok is False:
        v, joint, qty, pct = INFEASIBLE, "bones", "length", 100.0 * (float(change) / BONE_TOL - 1.0)
    elif worst is None or share <= 0:
        v, joint, qty, pct = FEASIBLE, (worst.joint if worst else None), (worst.quantity if worst else None), \
            100.0 * share
    else:
        v = STRETCH if share <= stretch_share else INFEASIBLE
        joint, qty, pct = worst.joint, worst.quantity, 100.0 * share
    return Verdict(verdict=v, binding_joint=joint, binding_quantity=qty, excess_pct=float(pct), checks=tuple(ex),
                   bones_ok=bones_ok, bone_change=change, order_kept=order_kept(ghost, base),
                   population_only=env.source == POPULATION)


def joint_excess(sig: Signals, env: Envelope) -> dict[str, float]:
    """joint -> its largest excess share over every quantity the envelope has for it."""
    out: dict[str, float] = {}
    for e in excesses(sig, env):
        out[e.joint] = max(out.get(e.joint, -np.inf), e.share)
    return out


__all__ = ["bone_change", "chain_order", "excesses", "joint_excess", "order_kept", "verdict"]
