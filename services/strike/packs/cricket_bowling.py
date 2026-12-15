"""The cricket bowling pack (seam and pace): six numbers at release, three about the ball, on a toy world (MOCK).
Owner: aryan.

    features   run-up speed, front knee angle at release (180 = straight), release height, the hand's release angle
               (+ up) and aim (+ off side), and trunk tilt; all changeable, each with a cue and a safe range
    outcomes   release speed, length (the bounce's distance from the batter's stumps) and line (+ off side)
    target     how far a ball is from the bowler's usual one: the length error, with the line weighted LINE_WEIGHT
               and a speed shortfall weighted SPEED_WEIGHT_S
    gates      none
    blocks     ten blocks of deliberate variation, one feature each (cricket_bowling_world.py's BLOCKS)
    world      cricket_bowling_world.py: a straight-line release-speed model and drag flight (MOCK)

The weights, safe ranges and steps are ASSUMED: plausible bounds for a toy, not coaching advice. They are kept
narrow on purpose: fast bowling loads the lower back and the front knee, so any change to run-up or front-knee
action needs a coach present and the bowler's workload limits (docs/frontier/STRIKE.md section 6).
"""

from __future__ import annotations

import numpy as np

from strike.kernel.pack import Block, Feature, Outcome, SportPack, Target
from strike.packs.cricket_bowling_world import AIM
from strike.packs.cricket_bowling_world import BLOCKS as SHIFTS
from strike.packs.cricket_bowling_world import SCORED, BowlingWorld

CAMERA = "phone video (pose, side on)"
BEHIND = "phone video from behind the bowler (a second camera)"
RADAR = "radar gun or phone video (ball track)"
PITCH = "phone video of the pitch with marked lengths"
LINE = "phone video from behind the bowler (a second camera)"
LINE_WEIGHT = 3.0  # ASSUMED: 10 cm off line counts as 30 cm off length
SPEED_WEIGHT_S = 0.3  # ASSUMED: each m/s short of the usual counts as 30 cm off length


def ball_target(aim: dict[str, float]) -> Target:
    """How far a ball is from the aim (in metres of length, see the module docstring)."""
    def loss(v: dict[str, np.ndarray]) -> np.ndarray:
        short = np.maximum(aim["release_speed_mps"] - v["release_speed_mps"], 0.0)
        return np.sqrt((v["length_m"] - aim["length_m"]) ** 2 + (LINE_WEIGHT * (v["line_m"] - aim["line_m"])) ** 2
                       + (SPEED_WEIGHT_S * short) ** 2)
    return Target(name="distance from the usual ball", unit="m", outcomes=SCORED, loss=loss,
                  aim={c: float(aim[c]) for c in SCORED},
                  description="the length error, plus the line error and lost pace")


FEATURES = (
    Feature("run_up_mps", "m/s", CAMERA, True, "Run in a little slower.", "Run in a little faster.", (3.0, 7.0),
            max_step=0.5, min_step=0.05),
    Feature("front_knee_deg", "deg", CAMERA, True, "Let your front knee give a little more.",
            "Keep your front knee a little firmer.", (140.0, 180.0), max_step=8.0, min_step=1.0),
    Feature("release_height_m", "m", CAMERA, True, "Release the ball a little lower.",
            "Stay tall and release the ball a little higher.", (1.7, 2.5), max_step=0.08, min_step=0.01),
    Feature("release_angle_deg", "deg", CAMERA, True, "Let go a little later: pitch it a little shorter.",
            "Let go a little earlier: pitch it a little fuller.", (-15.0, 5.0), max_step=1.0, min_step=0.05),
    Feature("release_aim_deg", "deg", BEHIND, True, "Aim a little more toward leg stump.",
            "Aim a little more toward off stump.", (-3.0, 3.0), max_step=0.8, min_step=0.05),
    Feature("trunk_tilt_deg", "deg", CAMERA, True, "Lean a little less at release.", "Lean a little more at release.",
            (10.0, 50.0), max_step=5.0, min_step=1.0),
)
OUTCOMES = (
    Outcome("release_speed_mps", "m/s", RADAR, "higher"),
    Outcome("length_m", "m", PITCH, "closer to the target"),
    Outcome("line_m", "m", LINE, "closer to the target"),
)
INSTRUCTIONS = {
    "normal": "Bowl your usual stock ball at your usual length and line.",
    "run-faster": "Run in a little faster than usual.",
    "run-slower": "Run in a little slower than usual.",
    "knee-braced": "Keep your front knee firmer through release.",
    "knee-bent": "Let your front knee give a little through release.",
    "fuller": "Pitch it fuller than usual.",
    "shorter": "Pitch it shorter than usual.",
    "off-side": "Aim a little wider of off stump.",
    "leg-side": "Aim a little closer to leg stump.",
    "taller": "Stay tall and release higher.",
}
BLOCKS = tuple(Block(name, INSTRUCTIONS[name], tuple(shift)) for name, shift in SHIFTS.items())

PACK = SportPack(name="cricket_bowling", title="Cricket seam bowling (toy world, MOCK)", features=FEATURES,
                 outcomes=OUTCOMES, target=ball_target({**AIM, "release_speed_mps": 30.0}), gates=(), blocks=BLOCKS,
                 world=BowlingWorld(target=ball_target))

__all__ = ["FEATURES", "OUTCOMES", "PACK", "ball_target"]
