"""The boxing punch pack's toy world (MOCK): a straight rear-hand punch at a pad, with a mass-on-arm impact proxy.
Owner: aryan.

A toy world proves the plumbing, not the sport: its constants give the kernel known answers to find, and none of
its numbers is a claim about real punching. There is no ball: the strike is the moment the fist reaches the pad,
and the outcomes are about the fist.

Hand speed. Faster punches come with faster hip and trunk rotation, a step in and a longer extension (see the
review by A. Lenetsky, N. Harris and M. Brughelli, Strength Cond. J. 35, 2013). The toy takes that as a straight
line (ASSUMED):

    hand speed = HAND_BASE_MPS + HIP_MPS_PER_DPS * hip rotation + STEP_MPS_PER_M * step
                 + ELBOW_MPS_PER_DEG * (elbow angle - 90)

Impact proxy. With no force sensor, the toy's impact number is the fist's momentum with an effective mass, the
mass that moves with the fist at contact (the "effective mass" of punching studies):

    impact = m_eff * hand speed,    m_eff = ARM_KG + STEP_KG_PER_M * step + ELBOW_KG_PER_DEG * (elbow angle - 90)

ARM_KG is about one whole arm for a 75 kg adult (W. Dempster's segment tables give about 5% of body mass); the
rest is ASSUMED: stepping in brings more of the body behind the punch, and a straighter (braced, never locked)
elbow passes more of it through. It is a proxy for the impulse a heavy target receives, not a force.

Reach. The fist arrives STANCE_M + step + the shoulder-to-fist chord in front of the rear foot, the chord from the
upper arm and forearm lengths (UPPER_ARM_M, FOREARM_M, ASSUMED) and the elbow angle (law of cosines); sideways it
lands that distance times tan(punch line). The pad's face is PAD_M in front of the rear foot (ASSUMED), and a usual
punch steps just far enough to arrive there. Guard height (the
other hand) changes nothing in this world, on purpose: it is measured so a fix can never trade it away (it is not
changeable).

Outcomes: hand speed, impact proxy, depth error (+ past the pad's face, a jammed punch) and side error in cm. A
simulated player's target is their own usual punch. FAULTS are the shifts a perfect predictor undoes in at least 95%
of players (`python -m strike.validate --calibrate boxing_punch`, seeds 1000 to 1039); docs/frontier/STRIKE.md
section 6 has the table. All MOCK.
"""

from __future__ import annotations

import numpy as np

from strike.packs.toy import ToyWorld

FEATURES = ("hip_rotation_dps", "step_m", "elbow_deg", "punch_line_deg", "guard_height_cm")
OUTCOMES = ("hand_speed_mps", "impact_kgms", "depth_error_cm", "side_error_cm")
SCORED = OUTCOMES

HAND_BASE_MPS = 2.0  # ASSUMED
HIP_MPS_PER_DPS = 0.006  # ASSUMED
STEP_MPS_PER_M = 2.0  # ASSUMED
ELBOW_MPS_PER_DEG = 0.03  # ASSUMED
ARM_KG = 3.8  # about 5% of 75 kg (Dempster)
STEP_KG_PER_M = 8.0  # ASSUMED
ELBOW_KG_PER_DEG = 0.03  # ASSUMED
UPPER_ARM_M = 0.30  # ASSUMED
FOREARM_M = 0.36  # ASSUMED: forearm and fist
STANCE_M = 0.35  # ASSUMED: rear foot to the rear shoulder, along the punch
PAD_M = 1.20  # ASSUMED: the pad's face in front of the rear foot

SPREAD = {"hip_rotation_dps": 25.0, "step_m": 0.02, "elbow_deg": 2.0, "punch_line_deg": 0.6,
          "guard_height_cm": 2.0}  # MOCK
NOISE = {"hand_speed_mps": 0.15, "impact_kgms": 1.0, "depth_error_cm": 1.0, "side_error_cm": 1.0}  # MOCK
BLOCKS: dict[str, dict[str, float]] = {  # MOCK: what each block shifts
    "normal": {},
    "hips-faster": {"hip_rotation_dps": 120.0},
    "hips-slower": {"hip_rotation_dps": -120.0},
    "step-in": {"step_m": 0.08},
    "step-short": {"step_m": -0.08},
    "extend": {"elbow_deg": 10.0},
    "more-bend": {"elbow_deg": -10.0},
    "line-left": {"punch_line_deg": -3.0},
    "line-right": {"punch_line_deg": 3.0},
    "guard-up": {"guard_height_cm": 5.0},
}
CANDIDATES = tuple(b for b, shift in BLOCKS.items() if shift and "guard" not in b)  # guard is not changeable
FAULTS = ("step-short", "line-left", "line-right")  # the ones whose undo is the world's best fix


def chord(elbow_deg: np.ndarray) -> np.ndarray:
    """Shoulder to fist (m) for this elbow angle (180 = straight)."""
    c = np.cos(np.radians(elbow_deg))
    return np.sqrt(UPPER_ARM_M ** 2 + FOREARM_M ** 2 - 2.0 * UPPER_ARM_M * FOREARM_M * c)


def reach(f: dict[str, np.ndarray]) -> np.ndarray:
    return STANCE_M + np.asarray(f["step_m"], float) + chord(np.asarray(f["elbow_deg"], float))


def punch(f: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """The noiseless outcomes for these features (1-D arrays of one length)."""
    step, elbow = np.asarray(f["step_m"], float), np.asarray(f["elbow_deg"], float)
    speed = (HAND_BASE_MPS + HIP_MPS_PER_DPS * np.asarray(f["hip_rotation_dps"], float) + STEP_MPS_PER_M * step
             + ELBOW_MPS_PER_DEG * (elbow - 90.0))
    mass = ARM_KG + STEP_KG_PER_M * step + ELBOW_KG_PER_DEG * (elbow - 90.0)
    r = reach(f)
    return {"hand_speed_mps": speed, "impact_kgms": mass * speed, "depth_error_cm": 100.0 * (r - PAD_M),
            "side_error_cm": 100.0 * r * np.tan(np.radians(f["punch_line_deg"]))}


def usual_punch(rng: np.random.Generator) -> dict[str, float]:
    """A simulated boxer's usual straight punch (MOCK), with the step set so that the fist arrives at the pad."""
    u = {"hip_rotation_dps": float(rng.uniform(450.0, 650.0)), "elbow_deg": float(rng.uniform(140.0, 152.0)),
         "punch_line_deg": float(rng.uniform(-1.0, 1.0)), "guard_height_cm": float(rng.uniform(-5.0, 5.0))}
    u["step_m"] = float(PAD_M - STANCE_M - chord(np.array(u["elbow_deg"])))
    return u


class PunchWorld(ToyWorld):
    sport = "punch"
    player_name = "boxer1"
    gap_s = 8.0
    features = FEATURES
    outcomes = OUTCOMES
    scored = SCORED
    blocks = BLOCKS
    spread = SPREAD
    noise = NOISE
    candidates = CANDIDATES
    faults = FAULTS

    def usual(self, rng: np.random.Generator) -> dict[str, float]:
        return usual_punch(rng)

    def physics(self, f: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        return punch(f)


__all__ = ["BLOCKS", "CANDIDATES", "FAULTS", "FEATURES", "OUTCOMES", "PAD_M", "PunchWorld", "SCORED", "chord", "punch",
           "reach", "usual_punch"]
