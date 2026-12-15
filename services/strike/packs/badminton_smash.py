"""The badminton smash pack: six numbers at contact, five about the shuttle, on a toy world (MOCK). Owner: aryan.

    features   racket head speed, the face's tilt (+ up; a smash is negative) and aim, contact height, how far in
               front of the body the contact is, and where the player stands (distance behind the net: measured,
               not changeable); the changeable five each have a cue and a safe range
    outcomes   shuttle speed off the racket, net clearance, landing depth beyond the net and landing side (in or
               out is left out: badminton_smash_world.py says why)
    target     how far a smash is from the player's usual one: the landing point's distance from the aim, with net
               clearance weighted CLEARANCE_WEIGHT and a speed shortfall weighted SPEED_WEIGHT_S
    gates      none
    blocks     ten blocks of deliberate variation, one feature each (badminton_smash_world.py's BLOCKS)
    world      badminton_smash_world.py: a drag-dominated shuttle (MOCK)

The weights, safe ranges and steps are ASSUMED: plausible bounds for a toy, not coaching advice.
"""

from __future__ import annotations

import numpy as np

from strike.kernel.pack import Block, Feature, Outcome, SportPack, Target
from strike.packs.badminton_smash_world import AIM
from strike.packs.badminton_smash_world import BLOCKS as SHIFTS
from strike.packs.badminton_smash_world import SCORED, SmashWorld

CAMERA = "phone video (pose)"
RACKET = "racket sensor (an inertial sensor in the handle)"
FAST = "radar gun or a high-speed camera (1000 fps or more)"
TRACK = "phone video (shuttle track)"
CLEARANCE_WEIGHT = 2.0  # ASSUMED: 10 cm of net clearance counts as 20 cm on the floor (a high smash is easy to block)
SPEED_WEIGHT_S = 0.05  # ASSUMED: each m/s of shuttle speed short of the usual counts as 5 cm


def smash_target(aim: dict[str, float]) -> Target:
    """How far a smash is from the aim (in metres on the floor, see the module docstring)."""
    def loss(v: dict[str, np.ndarray]) -> np.ndarray:
        short = np.maximum(aim["shuttle_speed_mps"] - v["shuttle_speed_mps"], 0.0)
        return np.sqrt((v["landing_depth_m"] - aim["landing_depth_m"]) ** 2
                       + (v["landing_side_m"] - aim["landing_side_m"]) ** 2
                       + (CLEARANCE_WEIGHT * (v["net_clearance_m"] - aim["net_clearance_m"])) ** 2
                       + (SPEED_WEIGHT_S * short) ** 2)
    return Target(name="distance from the usual smash", unit="m", outcomes=SCORED, loss=loss,
                  aim={c: float(aim[c]) for c in SCORED},
                  description="the landing point's distance from the aim, plus net clearance and lost speed")


FEATURES = (
    Feature("racket_speed_mps", "m/s", RACKET, True, "Swing a little slower.", "Swing a little faster.",
            (20.0, 70.0), max_step=6.0, min_step=0.5),
    Feature("face_tilt_deg", "deg", RACKET, True, "Hit down a little more steeply.", "Hit down a little less steeply.",
            (-30.0, 0.0), max_step=3.0, min_step=0.2),
    Feature("face_aim_deg", "deg", RACKET, True, "Aim a little more to your left.", "Aim a little more to your right.",
            (-20.0, 20.0), max_step=4.0, min_step=0.2),
    Feature("contact_height_m", "m", CAMERA, True, "Let the shuttle drop a little before you hit it.",
            "Reach up and hit the shuttle a little higher.", (2.0, 3.3), max_step=0.15, min_step=0.02),
    Feature("contact_ahead_m", "m", CAMERA, True, "Hit the shuttle a little nearer your body.",
            "Hit the shuttle a little further in front of you.", (0.0, 0.8), max_step=0.2, min_step=0.02),
    Feature("distance_from_net_m", "m", CAMERA, False, "Stand a little nearer the net.",
            "Stand a little further from the net.", None),
)
OUTCOMES = (
    Outcome("shuttle_speed_mps", "m/s", FAST, "higher"),
    Outcome("net_clearance_m", "m", TRACK, "closer to the target"),
    Outcome("landing_depth_m", "m", TRACK, "closer to the target"),
    Outcome("landing_side_m", "m", TRACK, "closer to the target"),
)
INSTRUCTIONS = {
    "normal": "Hit your usual smash at your usual target.",
    "faster": "Swing faster than usual.",
    "slower": "Swing slower than usual.",
    "steeper": "Hit down more steeply than usual.",
    "flatter": "Hit down less steeply than usual.",
    "aim-right": "Aim further to your right than usual.",
    "aim-left": "Aim further to your left than usual.",
    "reach-up": "Reach up and hit the shuttle higher.",
    "in-front": "Hit the shuttle further in front of you.",
    "behind": "Let the shuttle come nearer your body before you hit it.",
}
BLOCKS = tuple(Block(name, INSTRUCTIONS[name], tuple(shift)) for name, shift in SHIFTS.items())

PACK = SportPack(name="badminton_smash", title="Badminton smash (toy world, MOCK)", features=FEATURES,
                 outcomes=OUTCOMES, target=smash_target({**AIM, "shuttle_speed_mps": 70.0, "net_clearance_m": 0.3}),
                 gates=(), blocks=BLOCKS, world=SmashWorld(target=smash_target))

__all__ = ["FEATURES", "OUTCOMES", "PACK", "smash_target"]
