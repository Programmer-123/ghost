"""The golf iron pack: five club numbers at impact, four ball numbers, on a toy world (MOCK). Owner: aryan.

    features   club speed, club path, face angle, attack angle (a launch monitor's) and impact point on the face
               (+ toward the toe); all five are changeable, each with a cue and a safe range
    outcomes   carry, offline (+ right of the target line), launch angle and spin
    target     how far from the aim point the ball lands: the distance between (carry, offline) and the aim's
    gates      none: a launch monitor's export carries no quality flag this pack relies on
    blocks     ten blocks of deliberate variation, one feature each (golf_iron_world.py's BLOCKS)
    world      golf_iron_world.py: the D-plane with made-up constants (MOCK)

Real data comes in through the kernel's column map (strike/kernel/columns.py) from a CSV export, with a map the
user writes for their own launch monitor. No vendor's map ships here: no export format is known for certain.
The safe ranges and steps below are MOCK too: plausible bounds for a toy, not coaching advice.
"""

from __future__ import annotations

import numpy as np

from strike.kernel.pack import Block, Feature, Outcome, SportPack, Target
from strike.packs.golf_iron_world import BLOCKS as SHIFTS
from strike.packs.golf_iron_world import GolfWorld

MONITOR = "launch monitor"
IMPACT = "impact tape or the launch monitor's impact location"


def landing_target(carry_m: float, offline_m: float = 0.0) -> Target:
    """How far from the aim point (carry_m, offline_m) the ball lands, in metres."""
    def loss(v: dict[str, np.ndarray]) -> np.ndarray:
        return np.hypot(v["carry_m"] - carry_m, v["offline_m"] - offline_m)
    return Target(name="landing distance from the aim point", unit="m", outcomes=("carry_m", "offline_m"), loss=loss,
                  aim={"carry_m": carry_m, "offline_m": offline_m},
                  description="the distance between where the ball lands and the aim point")


FEATURES = (
    Feature("club_speed_mps", "m/s", MONITOR, True, "Swing a little smoother and slower.",
            "Swing a little faster through the ball.", (20.0, 55.0), max_step=5.0, min_step=0.2),
    Feature("club_path_deg", "deg", MONITOR, True, "Swing a little more across the ball, out to in.",
            "Swing a little more out to the right, in to out.", (-10.0, 10.0), max_step=6.0, min_step=0.2),
    Feature("face_angle_deg", "deg", MONITOR, True, "Close the face a little at impact.",
            "Open the face a little at impact.", (-10.0, 10.0), max_step=6.0, min_step=0.2),
    Feature("attack_angle_deg", "deg", MONITOR, True, "Hit down on the ball a little more steeply.",
            "Hit down on the ball a little less steeply.", (-10.0, 5.0), max_step=5.0, min_step=0.2),
    Feature("impact_x_mm", "mm", IMPACT, True, "Strike the ball a little nearer the heel.",
            "Strike the ball a little nearer the toe.", (-30.0, 30.0), max_step=25.0, min_step=1.0),
)
OUTCOMES = (
    Outcome("carry_m", "m", MONITOR, "closer to the target"),
    Outcome("offline_m", "m", MONITOR, "closer to the target"),
    Outcome("launch_deg", "deg", MONITOR, "not scored"),
    Outcome("spin_rpm", "rpm", MONITOR, "not scored"),
)
INSTRUCTIONS = {
    "normal": "Hit your usual iron at the flag.",
    "faster": "Swing faster than usual.",
    "slower": "Swing slower than usual.",
    "face-open": "Hold the face open through impact.",
    "face-closed": "Turn the face closed through impact.",
    "in-to-out": "Swing out to the right, from inside the line.",
    "out-to-in": "Swing across the ball, out to in.",
    "steeper": "Hit down on the ball more steeply.",
    "toe": "Strike the ball nearer the toe.",
    "heel": "Strike the ball nearer the heel.",
}
BLOCKS = tuple(Block(name, INSTRUCTIONS[name], tuple(shift)) for name, shift in SHIFTS.items())

PACK = SportPack(name="golf_iron", title="Golf iron shot (toy world, MOCK)", features=FEATURES, outcomes=OUTCOMES,
                 target=landing_target(150.0, 0.0), gates=(), blocks=BLOCKS, world=GolfWorld(target=landing_target))

__all__ = ["FEATURES", "OUTCOMES", "PACK", "landing_target"]
