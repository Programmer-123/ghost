"""The javelin pack: six numbers at release, three about the throw, on a toy world (MOCK). Owner: aryan.

    features   run-up speed, front (block) knee angle (180 = straight), release angle, release height, release aim
               (+ to the right) and trunk lean back; all from video, all changeable, each with a cue and a narrow
               safe range
    outcomes   release speed (video), distance and side (tape)
    target     how many metres short of the thrower's usual throw, plus the side error weighted SIDE_WEIGHT: unlike
               the other packs, further is always better. The simulated players of the fix check use another target,
               repeat_target (how far a throw lands from their usual landing point, a consistency drill): with
               further-is-better there is no planted answer to check, because the toy's biggest safe lever (a firmer
               block) wins for nearly every thrower whatever the fault (docs/frontier/STRIKE.md section 6)
    gates      none
    blocks     ten blocks of deliberate variation, one feature each (javelin_throw_world.py's BLOCKS)
    world      javelin_throw_world.py: a straight-line release-speed model and a flight with an ASSUMED lift to drag
               ratio (MOCK)

The weights, safe ranges and steps are ASSUMED and conservative: plausible bounds for a toy, not coaching advice.
Javelin loads the throwing elbow and shoulder and the blocking knee, and a throw is a hazard to anyone in the
sector, so every change needs a coach present and a cleared sector (docs/frontier/STRIKE.md section 6).
"""

from __future__ import annotations

import numpy as np

from strike.kernel.pack import Block, Feature, Outcome, SportPack, Target
from strike.packs.javelin_throw_world import BLOCKS as SHIFTS
from strike.packs.javelin_throw_world import JavelinWorld

CAMERA = "phone video (pose, side on)"
BEHIND = "phone video from behind the thrower (a second camera)"
TAPE = "tape measure from the landing mark"
SIDE_WEIGHT = 0.5  # ASSUMED: each metre off the usual line costs half a metre of distance


def throw_target(aim: dict[str, float]) -> Target:
    """Metres short of the usual throw, plus the side error (see the module docstring)."""
    def loss(v: dict[str, np.ndarray]) -> np.ndarray:
        return (aim["distance_m"] - v["distance_m"]) + SIDE_WEIGHT * np.abs(v["side_m"] - aim["side_m"])
    return Target(name="metres short of the usual throw", unit="m", outcomes=("distance_m", "side_m"), loss=loss,
                  aim={"distance_m": float(aim["distance_m"]), "side_m": float(aim["side_m"])},
                  description="the usual throw's distance minus this one's, plus half the side error")


def repeat_target(aim: dict[str, float]) -> Target:
    """How far a throw lands from the usual landing point, in metres (the fix check's consistency target)."""
    def loss(v: dict[str, np.ndarray]) -> np.ndarray:
        return np.hypot(v["distance_m"] - aim["distance_m"], v["side_m"] - aim["side_m"])
    return Target(name="landing distance from the usual throw", unit="m", outcomes=("distance_m", "side_m"),
                  loss=loss, aim={"distance_m": float(aim["distance_m"]), "side_m": float(aim["side_m"])},
                  description="the distance between where the javelin lands and where the usual throw lands")


FEATURES = (
    Feature("run_up_mps", "m/s", CAMERA, True, "Run in a little slower.", "Run in a little faster.", (3.0, 7.0),
            max_step=0.3, min_step=0.05),
    Feature("front_knee_deg", "deg", CAMERA, True, "Let your front knee give a little more.",
            "Block a little firmer on your front leg.", (140.0, 180.0), max_step=5.0, min_step=0.5),
    Feature("release_angle_deg", "deg", CAMERA, True, "Release a little flatter.", "Release a little higher.",
            (20.0, 45.0), max_step=4.0, min_step=0.3),
    Feature("release_height_m", "m", CAMERA, True, "Release a little lower.", "Stay tall and release a little higher.",
            (1.5, 2.4), max_step=0.05, min_step=0.01),
    Feature("release_aim_deg", "deg", BEHIND, True, "Throw a little more to your left.",
            "Throw a little more to your right.", (-8.0, 8.0), max_step=2.0, min_step=0.1),
    Feature("trunk_lean_deg", "deg", CAMERA, True, "Lean back a little less.", "Lean back a little more.",
            (5.0, 40.0), max_step=5.0, min_step=1.0),
)
OUTCOMES = (
    Outcome("release_speed_mps", "m/s", CAMERA, "higher"),
    Outcome("distance_m", "m", TAPE, "higher"),
    Outcome("side_m", "m", TAPE, "closer to the target"),
)
INSTRUCTIONS = {
    "normal": "Make your usual throw from your usual run-up.",
    "run-faster": "Run in a little faster than usual.",
    "run-slower": "Run in a little slower than usual.",
    "block-firmer": "Block a little firmer on your front leg.",
    "knee-gives": "Let your front knee give a little more.",
    "higher": "Release a little higher than usual.",
    "lower": "Release a little flatter than usual.",
    "aim-left": "Throw a little to the left of your usual line.",
    "aim-right": "Throw a little to the right of your usual line.",
    "taller": "Stay tall and release higher.",
}
BLOCKS = tuple(Block(name, INSTRUCTIONS[name], tuple(shift)) for name, shift in SHIFTS.items())

PACK = SportPack(name="javelin_throw", title="Javelin throw (toy world, MOCK)", features=FEATURES, outcomes=OUTCOMES,
                 target=throw_target({"distance_m": 35.0, "side_m": 0.0}), gates=(), blocks=BLOCKS,
                 world=JavelinWorld(target=repeat_target))

__all__ = ["FEATURES", "OUTCOMES", "PACK", "repeat_target", "throw_target"]
