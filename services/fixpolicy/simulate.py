"""Simulated players for the validation (MOCK): made-up drives with a known effect planted in them. Owner: aryan.

Every column is drawn from a normal distribution with a made-up mean and spread (BASE). One column may carry an
effect: the drive's score (higher is better) is rho * sign * z + sqrt(1 - rho^2) * noise, z the column's
standardised value. rho is chosen so the planted effect is d between the better and the worse half split at the
median score: d = 1.596 rho / sqrt(1 - 0.637 rho^2) (2 sqrt(2 / pi) = 1.596 and 2 / pi = 0.637 for a normal split
at its median), so rho^2 = d^2 / (2.546 + 0.637 d^2). Nothing here is a measurement.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

# column: (mean, sd), all MOCK
BASE: dict[str, tuple[float, float]] = {
    "hand_vs_front_foot_m": (0.20, 0.06),
    "contact_height_m": (0.60, 0.06),
    "forearm_roll_deg": (130.0, 8.0),
    "shoulder_turn_deg": (30.0, 8.0),
    "stance_deg": (30.0, 8.0),
    "elbow_deg": (145.0, 8.0),
    "hand_speed_mps": (10.0, 0.8),
    "heading_change_deg": (100.0, 10.0),
    "roll_rate_dps": (1500.0, 200.0),
    "speed_launch_mps": (40.0, 2.0),
    "wall_y_m": (1.6, 0.25),
}
SCORE_MEAN_CM, SCORE_SD_CM = -50.0, 20.0  # score = minus the miss in cm, MOCK


def rho_for(d: float) -> float:
    return math.sqrt(d * d / (2.546 + 0.637 * d * d))


@dataclass
class Player:
    name: str
    effect_column: str | None = None
    effect_d: float = 0.0
    effect_sign: float = 1.0  # +1: a higher value of the column gives a better score
    base: dict[str, tuple[float, float]] = field(default_factory=lambda: dict(BASE))


def drives(player: Player, n: int, rng: np.random.Generator, session: str = "mock-sim",
           block: str = "normal") -> list[tuple[str, dict[str, Any], float]]:
    """n made-up drives as (session, row, score), rows in the hit table's shape for the columns used."""
    cols = {c: rng.normal(mu, sd, n) for c, (mu, sd) in player.base.items()}
    e = rng.normal(0, 1, n)
    if player.effect_column:
        mu, sd = player.base[player.effect_column]
        z = (cols[player.effect_column] - mu) / sd
        r = rho_for(player.effect_d)
        s = r * player.effect_sign * z + math.sqrt(1 - r * r) * e
    else:
        s = e
    score = SCORE_MEAN_CM + SCORE_SD_CM * s
    out = []
    for i in range(n):
        row: dict[str, Any] = {c: float(v[i]) for c, v in cols.items()}
        row.update(hit_id=f"{session}-{i + 1:04d}", session=session, block=block, event="drive", clean=True,
                   miss_m=max(0.0, -score[i] / 100.0))
        out.append((session, row, float(score[i])))
    return out


def big_break() -> Player:
    """Contact behind the front foot (a clearly broken shared rule), and the misses track it strongly."""
    b = dict(BASE)
    b["hand_vs_front_foot_m"] = (-0.10, 0.07)
    return Player("big shared-rule break", "hand_vs_front_foot_m", 1.0, +1.0, b)


def unusual_style() -> Player:
    """Very little shoulder turn, and the player's best drives turn even less (a norm would say turn more)."""
    b = dict(BASE)
    b["shoulder_turn_deg"] = (8.0, 5.0)
    return Player("unusual style", "shoulder_turn_deg", 0.8, -1.0, b)


def subtle() -> Player:
    """A subtle personal effect: a slightly straighter arm goes with better drives, d = 0.3."""
    return Player("subtle d=0.3", "elbow_deg", 0.3, +1.0)


def no_effect() -> Player:
    return Player("no effect")


def advanced() -> Player:
    """A tight contact and no effect: the data should call this player advanced."""
    b = dict(BASE)
    b["hand_vs_front_foot_m"] = (0.20, 0.03)
    b["contact_height_m"] = (0.60, 0.03)
    return Player("advanced", base=b)


def ab_session(effect_sd: float, rng: np.random.Generator, blocks: int = 4, per_block: int = 15,
               start: str = "A") -> list[dict[str, Any]]:
    """A made-up A/B session: alternating blocks, the B blocks' score shifted by effect_sd score sds."""
    arms = [("A" if (k % 2 == 0) == (start == "A") else "B") for k in range(2 * blocks)]
    rows = []
    count = {"A": 0, "B": 0}
    for arm in arms:
        count[arm] += 1
        name = f"{arm}{count[arm]}"
        for _ in range(per_block):
            s = rng.normal(0, 1) + (effect_sd if arm == "B" else 0.0)
            rows.append({"block": name, "event": "drive", "clean": True, "score": SCORE_MEAN_CM + SCORE_SD_CM * s})
    return rows


__all__ = ["BASE", "Player", "ab_session", "advanced", "big_break", "drives", "no_effect", "rho_for", "subtle",
           "unusual_style"]
