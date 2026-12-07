"""The tennis serve pack: six numbers at contact, five about the ball, on a toy world (MOCK). Owner: aryan.

    features   toss height, contact height, racket speed, the face's tilt and aim, and trunk tilt; all
               changeable, each with a cue and a safe range
    outcomes   ball speed, net clearance, landing depth beyond the net, landing side (+ wide; added because "in or
               out" needs it) and in or out
    target     how far a serve is from the player's usual one: the landing point's distance from the aim, with net
               clearance weighted CLEARANCE_WEIGHT and a speed shortfall weighted SPEED_WEIGHT_S
    gates      none
    blocks     ten blocks of deliberate variation, one feature each (tennis_serve_world.py's BLOCKS)
    world      tennis_serve_world.py: a projectile with drag over a net (MOCK)

The weights, safe ranges and steps are MOCK: plausible bounds for a toy, not coaching advice.
"""

from __future__ import annotations

import numpy as np

from strike.kernel.pack import Block, Feature, Outcome, SportPack, Target
from strike.packs.tennis_serve_world import AIM
from strike.packs.tennis_serve_world import BLOCKS as SHIFTS
from strike.packs.tennis_serve_world import SCORED, TennisWorld

CAMERA = "phone video (pose)"
RACKET = "racket sensor (an inertial sensor in the handle)"
RADAR = "radar gun"
TRACK = "phone video (ball track)"
CALL = "line call or ball track"
CLEARANCE_WEIGHT = 3.0  # MOCK: 10 cm of net clearance counts as 30 cm on the ground
SPEED_WEIGHT_S = 0.25  # MOCK: each m/s of pace short of the usual counts as 25 cm


def serve_target(aim: dict[str, float]) -> Target:
    """How far a serve is from the aim (in metres on the ground, see the module docstring)."""
    def loss(v: dict[str, np.ndarray]) -> np.ndarray:
        short = np.maximum(aim["speed_mps"] - v["speed_mps"], 0.0)
        return np.sqrt((v["landing_depth_m"] - aim["landing_depth_m"]) ** 2
                       + (v["landing_side_m"] - aim["landing_side_m"]) ** 2
                       + (CLEARANCE_WEIGHT * (v["net_clearance_m"] - aim["net_clearance_m"])) ** 2
                       + (SPEED_WEIGHT_S * short) ** 2)
    return Target(name="distance from the usual serve", unit="m", outcomes=SCORED, loss=loss,
                  aim={c: float(aim[c]) for c in SCORED},
                  description="the landing point's distance from the aim, plus net clearance and lost pace")


FEATURES = (
    Feature("toss_height_m", "m", CAMERA, True, "Toss the ball a little lower.", "Toss the ball a little higher.",
            (0.2, 2.0), max_step=0.5, min_step=0.03),
    Feature("contact_height_m", "m", CAMERA, True, "Let the ball drop a little lower before you hit it.",
            "Reach up and hit the ball a little higher.", (1.8, 3.4), max_step=0.3, min_step=0.02),
    Feature("racket_speed_mps", "m/s", RACKET, True, "Swing a little slower.", "Swing a little faster.",
            (15.0, 50.0), max_step=6.0, min_step=0.3),
    Feature("face_tilt_deg", "deg", RACKET, True, "Close the face a little: hit down more.",
            "Open the face a little: hit up more.", (-20.0, 10.0), max_step=3.0, min_step=0.1),
    Feature("face_aim_deg", "deg", RACKET, True, "Aim a little closer to the centre line.", "Aim a little wider.",
            (-15.0, 15.0), max_step=6.0, min_step=0.2),
    Feature("trunk_tilt_deg", "deg", CAMERA, True, "Lean into the court a little less.",
            "Lean into the court a little more.", (0.0, 45.0), max_step=12.0, min_step=0.5),
)
OUTCOMES = (
    Outcome("speed_mps", "m/s", RADAR, "higher"),
    Outcome("net_clearance_m", "m", TRACK, "closer to the target"),
    Outcome("landing_depth_m", "m", TRACK, "closer to the target"),
    Outcome("landing_side_m", "m", TRACK, "closer to the target"),
    Outcome("in_box", "1 in, 0 out", CALL, "higher"),
)
INSTRUCTIONS = {
    "normal": "Hit your usual first serve at your usual target.",
    "faster": "Swing faster than usual.",
    "slower": "Swing slower than usual.",
    "reach-up": "Reach up and hit the ball higher.",
    "low-contact": "Let the ball drop lower before you hit it.",
    "face-up": "Open the face a little: hit up more.",
    "face-down": "Close the face a little: hit down more.",
    "aim-wide": "Aim wider than usual.",
    "aim-centre": "Aim closer to the centre line than usual.",
    "lean-in": "Lean further into the court at contact.",
}
BLOCKS = tuple(Block(name, INSTRUCTIONS[name], tuple(shift)) for name, shift in SHIFTS.items())

PACK = SportPack(name="tennis_serve", title="Tennis first serve (toy world, MOCK)", features=FEATURES,
                 outcomes=OUTCOMES, target=serve_target({**AIM, "speed_mps": 45.0, "net_clearance_m": 0.25}),
                 gates=(), blocks=BLOCKS, world=TennisWorld(target=serve_target))

__all__ = ["FEATURES", "OUTCOMES", "PACK", "serve_target"]
