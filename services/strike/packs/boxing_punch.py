"""The boxing punch pack: five numbers at impact, four about the fist, on a toy world (MOCK). Owner: aryan.

    features   hip rotation speed, step length, elbow angle at impact (180 = straight), the punch's line (+ to the
               right) and guard height (the other hand: measured, never offered as a fix); the changeable four each
               have a cue and a narrow safe range
    outcomes   peak hand speed, an impact proxy (effective mass times hand speed, no force sensor), and how far the
               fist arrives from the pad's centre in depth and sideways
    target     how far a punch is from the boxer's usual one: depth and side error in cm, with an impact shortfall
               weighted IMPACT_WEIGHT_CM
    gates      none
    blocks     ten blocks of deliberate variation, one feature each (boxing_punch_world.py's BLOCKS)
    world      boxing_punch_world.py: a straight-line hand-speed model and a mass-on-arm impact proxy (MOCK)

There is no ball: the strike is the fist reaching a pad, and the kernel's link is the same, body at the strike to
outcome. The weights, safe ranges and steps are ASSUMED and conservative. The elbow's range stops well short of a
locked arm, and every change of punching technique needs a coach present, wraps and gloves, and a pad or bag, never
sparring (docs/frontier/STRIKE.md section 6).
"""

from __future__ import annotations

import numpy as np

from strike.kernel.pack import Block, Feature, Outcome, SportPack, Target
from strike.packs.boxing_punch_world import BLOCKS as SHIFTS
from strike.packs.boxing_punch_world import PunchWorld

CAMERA = "phone video (pose)"
FRONT = "phone video from in front (a second camera)"
WATCH = "watch on the punching wrist (under the wrap)"
PROXY = "watch hand speed times an ASSUMED effective mass (no force sensor)"
PAD = "phone video of the pad"
IMPACT_WEIGHT_CM = 1.0  # ASSUMED: each kg m/s of impact short of the usual counts as 1 cm off the pad's centre
TARGETED = ("impact_kgms", "depth_error_cm", "side_error_cm")


def punch_target(aim: dict[str, float]) -> Target:
    """How far a punch is from the aim (in cm, see the module docstring)."""
    def loss(v: dict[str, np.ndarray]) -> np.ndarray:
        short = np.maximum(aim["impact_kgms"] - v["impact_kgms"], 0.0)
        return np.sqrt((v["depth_error_cm"] - aim["depth_error_cm"]) ** 2
                       + (v["side_error_cm"] - aim["side_error_cm"]) ** 2 + (IMPACT_WEIGHT_CM * short) ** 2)
    return Target(name="distance from the usual punch", unit="cm", outcomes=TARGETED, loss=loss,
                  aim={c: float(aim[c]) for c in TARGETED},
                  description="how far the fist arrives from the usual point, plus lost impact")


FEATURES = (
    Feature("hip_rotation_dps", "deg/s", CAMERA, True, "Turn your hips a little less hard.",
            "Turn your hips a little faster.", (300.0, 800.0), max_step=60.0, min_step=5.0),
    Feature("step_m", "m", CAMERA, True, "Step in a little less.", "Step in a little further.", (0.05, 0.4),
            max_step=0.05, min_step=0.005),
    Feature("elbow_deg", "deg", CAMERA, True, "Keep a little more bend in the elbow at impact.",
            "Extend a little further at impact, never locking the elbow.", (120.0, 165.0), max_step=6.0,
            min_step=0.5),
    Feature("punch_line_deg", "deg", FRONT, True, "Punch a little more to your left.",
            "Punch a little more to your right.", (-8.0, 8.0), max_step=3.0, min_step=0.2),
    Feature("guard_height_cm", "cm", CAMERA, False, "Lower your other hand.", "Keep your other hand higher.", None),
)
OUTCOMES = (
    Outcome("hand_speed_mps", "m/s", WATCH, "higher"),
    Outcome("impact_kgms", "kg m/s", PROXY, "higher"),
    Outcome("depth_error_cm", "cm", PAD, "closer to the target"),
    Outcome("side_error_cm", "cm", FRONT, "closer to the target"),
)
INSTRUCTIONS = {
    "normal": "Throw your usual straight rear-hand punch at the pad.",
    "hips-faster": "Turn your hips faster into the punch.",
    "hips-slower": "Turn your hips less hard.",
    "step-in": "Step in a little further as you punch.",
    "step-short": "Step in a little less.",
    "extend": "Extend a little further at impact, never locking the elbow.",
    "more-bend": "Keep a little more bend in the elbow at impact.",
    "line-left": "Punch a little to the left of the pad's centre.",
    "line-right": "Punch a little to the right of the pad's centre.",
    "guard-up": "Keep your other hand higher by your chin.",
}
BLOCKS = tuple(Block(name, INSTRUCTIONS[name], tuple(shift)) for name, shift in SHIFTS.items())

PACK = SportPack(name="boxing_punch", title="Boxing straight punch on a pad (toy world, MOCK)", features=FEATURES,
                 outcomes=OUTCOMES,
                 target=punch_target({"impact_kgms": 55.0, "depth_error_cm": 0.0, "side_error_cm": 0.0}), gates=(),
                 blocks=BLOCKS, world=PunchWorld(target=punch_target))

__all__ = ["FEATURES", "OUTCOMES", "PACK", "punch_target"]
