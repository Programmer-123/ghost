"""RULES' interventional calibration: what the hand-written rules say an instruction did to the ball. Owner: aryan.

RULES (coach/rules_fix.py) holds three ASSUMED slopes: forearm roll tilts the launch angle (ELEV_MODELS), and
shoulder turn and the contact point turn the launch direction (AIM_MODELS). Nothing in it is fitted. For an
instructed block it is asked the same question as the learned model: given how far the block's features sit
from normal, where should the wall point move?

    For every normal-block hit with a measured launch: fly the ball as hit (rules_fix.fly_to_front_wall from
    rules_fix.contact_point), then fly it again with the launch angle and direction changed by
    k * (the block's shift of that feature from normal), summed over RULES' three features. The predicted
    shift is the mean change of the wall point over those hits. Its stated range flies it with every k
    scaled by 1 - AIM_K_SPREAD and 1 + AIM_K_SPREAD (0.5 and 1.5), as RULES does for its own range.

RULES predicts no change in ball speed, so only wall height and wall sideways are scored. The flight uses a
2 ms step (the coach uses 0.5 ms): the wall point moves by under a millimetre, and a test checks it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from coach.hits import HitTable, finite
from coach.rules_fix import AIM_K_SPREAD, FixError, ball_model, contact_point, fly_to_front_wall, side_of

from causal.core import Hits

OUTCOMES = ("wall_y_m", "wall_x_m")
LAUNCH = ("speed_launch_mps", "launch_elev_deg", "launch_dir_deg")
STEP_S = 0.002
SCALES = (1.0 - AIM_K_SPREAD, 1.0, 1.0 + AIM_K_SPREAD)


@dataclass(frozen=True)
class RulesShifts:
    available: bool
    why: str
    blocks: tuple[int, ...]
    predicted: dict[str, np.ndarray]  # outcome -> (blocks,) at RULES' own k
    low: dict[str, np.ndarray]  # the lower and upper end over the k sweep
    high: dict[str, np.ndarray]
    hits_flown: int
    columns: tuple[str, ...]  # the features RULES has a ball model for


def rule_columns(features: tuple[str, ...]) -> dict[str, tuple[float, float]]:
    """{feature: (degrees of aim per unit, degrees of launch angle per unit)} for the features RULES models."""
    out = {}
    for f in features:
        m = ball_model(f)
        if m is not None:
            out[f] = (float(m[0]), float(m[1]))
    return out


def rules_shifts(table: HitTable, rows: list[dict[str, Any]], hits: Hits, feature_shift: np.ndarray,
                 step_s: float = STEP_S) -> RulesShifts:
    """RULES' PREDICTED shift of the wall point for every instructed block. `rows` are the hit table's rows in
    the order of `hits`; feature_shift is (blocks, features), each block's shift from its normal baseline."""
    ks = rule_columns(hits.features)
    blocks = tuple(hits.instructed_blocks())
    empty = {o: np.full(len(blocks), np.nan) for o in OUTCOMES}

    def none(why: str) -> RulesShifts:
        return RulesShifts(False, why, blocks, empty, empty, empty, 0, tuple(ks))

    if not ks:
        return none("none of RULES' three features (forearm roll, shoulder turn, contact point) is in the data")
    normal = set(hits.normal_blocks())
    flown = []
    for i, r in enumerate(rows):
        if hits.block[i] in normal:
            launch = [finite(r.get(c)) for c in LAUNCH]
            if all(v is not None for v in launch) and launch[0] > 0:
                flown.append((r, launch))
    if not flown:
        return none("no normal-block hit has a measured launch speed and angles to fly the ball from")
    side = side_of(table)
    cols = [hits.features.index(f) for f in ks]
    k_aim = np.array([ks[f][0] for f in ks])
    k_elev = np.array([ks[f][1] for f in ks])
    total = {o: np.zeros((len(blocks), len(SCALES))) for o in OUTCOMES}
    used = 0
    for r, (speed, elev, az) in flown:
        p0 = contact_point(table, r)
        try:
            base = fly_to_front_wall(p0, speed, elev, az, step_s)
            moved = np.zeros((len(blocks), len(SCALES), 2))
            for bi, b in enumerate(blocks):
                d = feature_shift[b, cols]
                for si, scale in enumerate(SCALES):
                    wall = fly_to_front_wall(p0, speed, elev + scale * float(k_elev @ d),
                                             az + side * scale * float(k_aim @ d), step_s)
                    moved[bi, si] = (wall[1] - base[1],
                                     table.geometry.forehand_x(float(wall[0])) - table.geometry.forehand_x(float(base[0])))
        except FixError:
            continue  # this ball, or a changed one, never reached the front wall: it is left out
        used += 1
        total["wall_y_m"] += moved[:, :, 0]
        total["wall_x_m"] += moved[:, :, 1]
    if not used:
        return none("no normal-block hit could be flown to the front wall")
    mean = {o: total[o] / used for o in OUTCOMES}
    return RulesShifts(True, "", blocks, {o: mean[o][:, 1] for o in OUTCOMES},
                       {o: mean[o].min(axis=1) for o in OUTCOMES}, {o: mean[o].max(axis=1) for o in OUTCOMES}, used,
                       tuple(ks))


__all__ = ["LAUNCH", "OUTCOMES", "RulesShifts", "SCALES", "STEP_S", "rule_columns", "rules_shifts"]
