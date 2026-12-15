"""The tennis forehand pack: six numbers at contact, six about the ball, on a toy world (MOCK). Owner: aryan.

    features   racket speed, swing path (low to high, + up), the face's tilt (+ open), contact height, how far in
               front of the body the contact is, and knee bend; all changeable, each with a cue and a safe range
    outcomes   ball speed, spin, net clearance, landing depth beyond the net and landing side (+ cross-court);
               in or out is left out (tennis_forehand_world.py says why)
    target     how far a drive is from the player's usual one: the landing point's distance from the aim, with net
               clearance weighted CLEARANCE_WEIGHT and a speed shortfall weighted SPEED_WEIGHT_S
    gates      none
    blocks     ten blocks of deliberate variation, one feature each (tennis_forehand_world.py's BLOCKS)
    world      tennis_forehand_world.py: topspin flight with drag and Magnus lift (MOCK)

The weights, safe ranges and steps are ASSUMED: plausible bounds for a toy, not coaching advice.
"""

from __future__ import annotations

import numpy as np

from strike.kernel.pack import Block, Feature, Outcome, SportPack, Target
from strike.packs.tennis_forehand_world import AIM
from strike.packs.tennis_forehand_world import BLOCKS as SHIFTS
from strike.packs.tennis_forehand_world import ForehandWorld

CAMERA = "phone video (pose)"
RACKET = "racket sensor (an inertial sensor in the handle)"
RADAR = "radar gun"
TRACK = "phone video (ball track)"
SPIN = "high-speed camera or ball-tracking system"
CLEARANCE_WEIGHT = 1.0  # ASSUMED: 10 cm of net clearance counts as 10 cm on the ground
SPEED_WEIGHT_S = 0.25  # ASSUMED: each m/s of pace short of the usual counts as 25 cm
TARGETED = ("ball_speed_mps", "net_clearance_m", "landing_depth_m", "landing_side_m")


def drive_target(aim: dict[str, float]) -> Target:
    """How far a drive is from the aim (in metres on the ground, see the module docstring)."""
    def loss(v: dict[str, np.ndarray]) -> np.ndarray:
        short = np.maximum(aim["ball_speed_mps"] - v["ball_speed_mps"], 0.0)
        return np.sqrt((v["landing_depth_m"] - aim["landing_depth_m"]) ** 2
                       + (v["landing_side_m"] - aim["landing_side_m"]) ** 2
                       + (CLEARANCE_WEIGHT * (v["net_clearance_m"] - aim["net_clearance_m"])) ** 2
                       + (SPEED_WEIGHT_S * short) ** 2)
    return Target(name="distance from the usual drive", unit="m", outcomes=TARGETED, loss=loss,
                  aim={c: float(aim[c]) for c in TARGETED},
                  description="the landing point's distance from the aim, plus net clearance and lost pace")


FEATURES = (
    Feature("racket_speed_mps", "m/s", RACKET, True, "Swing a little slower.", "Swing a little faster.",
            (12.0, 40.0), max_step=4.0, min_step=0.3),
    Feature("swing_path_deg", "deg", CAMERA, True, "Swing a little flatter through the ball.",
            "Swing a little more low to high.", (5.0, 50.0), max_step=10.0, min_step=0.5),
    Feature("face_tilt_deg", "deg", RACKET, True, "Close the face a little at contact.",
            "Open the face a little at contact.", (-10.0, 15.0), max_step=2.0, min_step=0.1),
    Feature("contact_height_m", "m", CAMERA, True, "Let the ball drop a little lower before you hit it.",
            "Take the ball a little higher.", (0.5, 1.5), max_step=0.2, min_step=0.02),
    Feature("contact_ahead_m", "m", CAMERA, True, "Hit the ball a little later, nearer your body.",
            "Hit the ball a little earlier, further in front.", (-0.1, 0.6), max_step=0.2, min_step=0.01),
    Feature("knee_bend_deg", "deg", CAMERA, True, "Bend your knees a little less.", "Bend your knees a little more.",
            (0.0, 70.0), max_step=10.0, min_step=1.0),
)
OUTCOMES = (
    Outcome("ball_speed_mps", "m/s", RADAR, "higher"),
    Outcome("spin_rpm", "rpm", SPIN, "not scored"),
    Outcome("net_clearance_m", "m", TRACK, "closer to the target"),
    Outcome("landing_depth_m", "m", TRACK, "closer to the target"),
    Outcome("landing_side_m", "m", TRACK, "closer to the target"),
)
INSTRUCTIONS = {
    "normal": "Hit your usual forehand drive at your usual target.",
    "faster": "Swing faster than usual.",
    "slower": "Swing slower than usual.",
    "brush-up": "Swing more low to high: brush up the back of the ball.",
    "flatter": "Swing flatter through the ball.",
    "face-open": "Open the face a little at contact.",
    "face-closed": "Close the face a little at contact.",
    "early": "Hit the ball earlier, further in front of you.",
    "late": "Let the ball come nearer your body before you hit it.",
    "high-contact": "Take the ball higher, nearer the top of its bounce.",
}
BLOCKS = tuple(Block(name, INSTRUCTIONS[name], tuple(shift)) for name, shift in SHIFTS.items())

PACK = SportPack(name="tennis_forehand", title="Tennis forehand drive (toy world, MOCK)", features=FEATURES,
                 outcomes=OUTCOMES, target=drive_target({**AIM, "ball_speed_mps": 30.0, "net_clearance_m": 0.8}),
                 gates=(), blocks=BLOCKS, world=ForehandWorld(target=drive_target))

__all__ = ["FEATURES", "OUTCOMES", "PACK", "drive_target"]
