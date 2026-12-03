"""Known-answer tables: made-up days built so that M1 and M2 are known before anything is fitted. Owner: aryan.

Both walls are an exact function of two features plus 5 mm of noise (MOCK):

    wall sideways = target + WALL_X_PER_HAND * (hand position - 0.20 m)
    wall height   = target + WALL_Y_PER_HAND * (hand position - 0.20 m) + WALL_Y_PER_ROLL * (forearm roll - 130 deg)

On the training day (the plan's ten blocks, 19 clean drives each) every other feature varies as in model/synthetic.py,
but the hand position is held at 0.20 m, with no spread at all, until block `hand_from`, and spread widely from
then on; the forearm roll likewise is held at 130 degrees until block `roll_from`. Until a feature varies, no model
can learn anything about it. The held-out day plays the plan with model/synthetic.py's shifts for its fault blocks.

So, by construction (None: the feature never varies):
- M1 is the clean hits up to and including block `hand_from`: from then on both walls follow the hand position,
  before it nothing about either wall can be learned (the gate can still pass by chance, about 1 in 1,600 per block).
- M2 is the clean hits up to and including block `roll_from` (when it is at or after `hand_from`): the late and
  early trials (6 of 12) can be named once the hand's effect is seen, the open and closed ones only once the
  roll's is, and 6 of 12 is below the 9 the bar needs.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from coach.hits import HitTable
from model.synthetic import BASE, BLOCKS, INFO
from onboarding.boot import NEVER
from onboarding.plan import PLAN, wall_target
from onboarding.simulate import ball_fields, base_rows, geometry_for

WALL_X_PER_HAND = -4.0  # m of wall sideways per m of hand position
WALL_Y_PER_HAND = 2.0  # m of wall height per m of hand position
WALL_Y_PER_ROLL = -0.02  # m of wall height per degree of forearm roll
NOISE_M = 0.005
HAND_SPAN = 0.25  # once it varies, the hand position is uniform within 0.20 m +/- this
ROLL_SPAN = 25.0  # and the roll within 130 deg +/- this


@dataclass(frozen=True)
class KnownCase:
    """One known-answer construction and the answers it must give."""

    name: str
    hand_from: int | None  # the first block (1 = the warm-up) in which the hand position varies
    roll_from: int | None
    per_block: int = 19

    def n_through(self, block: int | None) -> float:
        return NEVER if block is None else float(block * self.per_block)

    @property
    def m1(self) -> float:
        return self.n_through(self.hand_from)

    @property
    def m2(self) -> float:
        if self.hand_from is None or self.roll_from is None:
            return NEVER
        return self.n_through(max(self.hand_from, self.roll_from))


CASES: tuple[KnownCase, ...] = (
    KnownCase("hand from block 3, roll from block 6", 3, 6),
    KnownCase("hand from block 2, roll never", 2, None),
    KnownCase("neither ever varies", None, None),
)


def _walls(hand: np.ndarray, roll: np.ndarray, geo, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    tx, ty = wall_target(geo)
    wx = tx + WALL_X_PER_HAND * (hand - 0.20) + rng.normal(0.0, NOISE_M, len(hand))
    wy = ty + WALL_Y_PER_HAND * (hand - 0.20) + WALL_Y_PER_ROLL * (roll - 130.0) + rng.normal(0.0, NOISE_M, len(hand))
    return wx, wy


def _table(name: str, block_of: list[str], feats: dict[str, np.ndarray], rng: np.random.Generator) -> HitTable:
    geo = geometry_for(name)
    n = len(block_of)
    spot = INFO["hitting_spot"]
    rows = base_rows(name, block_of, feats, np.full(n, spot["from_forehand_wall_m"]),
                     np.full(n, spot["from_front_wall_m"]))
    wx, wy = _walls(feats["hand_vs_front_foot_m"], feats["forearm_roll_deg"], geo, rng)
    for i, row in enumerate(rows):
        row.update(ball_fields(40.0, 9.0, 1.0, wx[i], wy[i], geo), t_wall_s=row["t_contact_s"] + 0.12)
    return HitTable(session=name, rows=rows, source="onboarding/known.py (MOCK)", mock=True, geometry=geo,
                    geometry_label="MOCK", player="player1")


def known_days(case: KnownCase, seed: int = 0) -> tuple[HitTable, HitTable]:
    """The training day and the held-out day for one known-answer case. Both MOCK."""
    rng = np.random.default_rng([int(seed), 77])
    block_of = [b for b in PLAN for _ in range(case.per_block)]
    n = len(block_of)
    which = np.repeat(np.arange(1, len(PLAN) + 1), case.per_block)
    train = {c: rng.normal(m, s, n) for c, (m, s) in BASE.items()}
    hand_on = np.zeros(n, bool) if case.hand_from is None else which >= case.hand_from
    roll_on = np.zeros(n, bool) if case.roll_from is None else which >= case.roll_from
    train["hand_vs_front_foot_m"] = np.where(hand_on, rng.uniform(0.20 - HAND_SPAN, 0.20 + HAND_SPAN, n), 0.20)
    train["forearm_roll_deg"] = np.where(roll_on, rng.uniform(130.0 - ROLL_SPAN, 130.0 + ROLL_SPAN, n), 130.0)
    test = {c: rng.normal(m, s, n) for c, (m, s) in BASE.items()}
    for i, b in enumerate(block_of):
        for c, shift in BLOCKS[b].items():
            test[c][i] += shift
    tag = f"mock-known-{case.hand_from}-{case.roll_from}"
    return _table(f"{tag}-day1", block_of, train, rng), _table(f"{tag}-day2", block_of, test, rng)


__all__ = ["CASES", "KnownCase", "known_days"]
