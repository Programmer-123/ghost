"""A player's capacity envelope from their own swings, or the ASSUMED population ranges of motion. Owner: aryan.

For each joint: the range of motion (the QUANTILE of the swings' highest angles and the 1 - QUANTILE of their
lowest, widened on both sides by MARGIN of its width), and the peak angular speed, peak angular acceleration and
(for the chain joints) peak joint power (the QUANTILE of the swings' peaks, times 1 + MARGIN). A joint seen in
fewer than MIN_SWINGS swings gets no player limit. With fewer than MIN_SWINGS swings in all, only the ASSUMED
population ranges of motion (core.POP_ROM) can be used, and every row that uses them says so.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from feasible.core import (CHAIN, JOINTS, MARGIN, MIN_SWINGS, POP_ROM, POP_ROM_REGISTERED, QUANTILE, FeasibleError,
                           Limit, Signals)

PLAYER = "player"
POPULATION = "population (ASSUMED)"
PLANTED = "planted (MOCK)"


@dataclass(frozen=True)
class Envelope:
    """Limits by (joint, quantity)."""

    limits: dict[tuple[str, str], Limit]
    n_swings: int
    source: str  # PLAYER, POPULATION or PLANTED

    def get(self, joint: str, quantity: str) -> Limit | None:
        return self.limits.get((joint, quantity))


def peaks(sig: Signals) -> dict[tuple[str, str], float | tuple[float, float]]:
    """One swing's numbers: (lowest, highest) angle for rom, the largest absolute value for the rest."""
    out: dict[tuple[str, str], float | tuple[float, float]] = {}
    for j in JOINTS:
        a = sig.angle.get(j)
        if a is None:
            continue
        out[(j, "rom")] = (float(np.min(a)), float(np.max(a)))
        out[(j, "speed")] = float(np.max(np.abs(sig.speed[j])))
        out[(j, "accel")] = float(np.max(np.abs(sig.accel[j])))
        p = sig.power.get(j) if j in CHAIN else None
        if p is not None and np.isfinite(p).all():
            out[(j, "power")] = float(np.max(np.abs(p)))
    return out


def learn(signals: list[Signals], quantile: float = QUANTILE, margin: float = MARGIN,
          min_swings: int = MIN_SWINGS) -> Envelope:
    """The player envelope from their own swings (never a ghost, never a held-out swing)."""
    if not 0.5 <= quantile <= 1.0 or margin < 0:
        raise FeasibleError(f"quantile must be within 0.5 to 1 and margin at least 0, got {quantile}, {margin}")
    each = [peaks(s) for s in signals]
    keys = sorted({k for p in each for k in p})
    limits: dict[tuple[str, str], Limit] = {}
    for key in keys:
        vals = [p[key] for p in each if key in p]
        if len(vals) < min_swings:
            continue
        j, q = key
        if q == "rom":
            lo = float(np.quantile([v[0] for v in vals], 1.0 - quantile))
            hi = float(np.quantile([v[1] for v in vals], quantile))
            pad = margin * max(hi - lo, 1e-9)
            limits[key] = Limit(j, q, lo - pad, hi + pad, PLAYER, len(vals))
        else:
            limits[key] = Limit(j, q, None, float(np.quantile(vals, quantile)) * (1.0 + margin), PLAYER, len(vals))
    return Envelope(limits=limits, n_swings=len(signals), source=PLAYER)


def population(registered: bool = False) -> Envelope:
    """The ASSUMED population ranges of motion only (core.POP_ROM, without the wrist; registered=True gives the
    table as first registered, with it): no speed, acceleration or power limit."""
    table = POP_ROM_REGISTERED if registered else POP_ROM
    return Envelope(limits={(j, "rom"): Limit(j, "rom", lo, hi, POPULATION, 0) for j, (lo, hi) in table.items()},
                    n_swings=0, source=POPULATION)


def support(signals: list[Signals]) -> Envelope:
    """The extremes of many noise-free MOCK swings, with no quantile and no margin: the planted envelope."""
    each = [peaks(s) for s in signals]
    keys = sorted({k for p in each for k in p})
    limits = {}
    for (j, q) in keys:
        vals = [p[(j, q)] for p in each if (j, q) in p]
        if q == "rom":
            limits[(j, q)] = Limit(j, q, min(v[0] for v in vals), max(v[1] for v in vals), PLANTED, len(vals))
        else:
            limits[(j, q)] = Limit(j, q, None, max(vals), PLANTED, len(vals))
    return Envelope(limits=limits, n_swings=len(signals), source=PLANTED)


def has_player_envelope(env: Envelope) -> bool:
    return env.source == PLAYER and env.n_swings >= MIN_SWINGS and bool(env.limits)


__all__ = ["Envelope", "PLANTED", "PLAYER", "POPULATION", "has_player_envelope", "learn", "peaks", "population",
           "support"]
