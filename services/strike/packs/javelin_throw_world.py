"""The javelin pack's toy world (MOCK): release speed from the run-up and the block, a lifting flight. Owner: aryan.

A toy world proves the plumbing, not the sport: its constants give the kernel known answers to find, and none of
its numbers is a claim about real throwing.

Release speed. Faster throwers tend to carry more run-up speed into the throw and to block hard on a straight
front leg (R. Bartlett, E. Muller, S. Lindinger, F. Brunner and C. Morriss, J. Appl. Biomech. 12, 1996). The toy
takes that as a straight line (ASSUMED):

    speed = ARM_MPS + RUN_SHARE * run_up + KNEE_MPS_PER_DEG * (front knee angle - 180)

Flight. A javelin flies with drag and lift, both growing with the square of its speed, held in a fixed ratio
(ASSUMED; a real javelin's forces change with its angle of attack and it pitches in flight, M. Hubbard and
H. Rust, J. Biomech. 17, 1984):

    dv/dt = -K_D |v| (v - LIFT_PER_DRAG (-v_y, v_x)) - g

so the best release angle is lower than a vacuum projectile's 45 degrees (about 37 degrees for an 18 m/s club throw
here; real javelins do best at about 30 to 36 degrees, R. Best, R. Bartlett and C. Morriss, J. Sports Sci. 11,
1993). K_D and LIFT_PER_DRAG are ASSUMED. The distance is measured along the ground from the release point to where it
lands (a tape), sideways the distance times tan(release aim).

ASSUMED (made up for the toy, each listed here): ARM_MPS, RUN_SHARE, KNEE_MPS_PER_DEG, K_D_PER_M, LIFT_PER_DRAG;
trunk lean back at release changes nothing in this world, on purpose.

Outcomes: release speed (from video), distance and side (tape). A simulated thrower's target is to land where their
usual throw lands (the pack's repeat_target; see javelin_throw.py for why not "further"). FAULTS are the shifts a
perfect predictor undoes in at least 95% of players (`python -m strike.validate --calibrate javelin_throw`, seeds 1000
to 1039); docs/frontier/STRIKE.md section 6 has the table. All MOCK.
"""

from __future__ import annotations

import numpy as np

from strike.packs.toy import ToyWorld, fly

FEATURES = ("run_up_mps", "front_knee_deg", "release_angle_deg", "release_height_m", "release_aim_deg",
            "trunk_lean_deg")
OUTCOMES = ("release_speed_mps", "distance_m", "side_m")
SCORED = OUTCOMES

G = 9.81
ARM_MPS = 14.0  # ASSUMED
RUN_SHARE = 1.2  # ASSUMED
KNEE_MPS_PER_DEG = 0.12  # ASSUMED
K_D_PER_M = 0.004  # ASSUMED
LIFT_PER_DRAG = 2.0  # ASSUMED
DT_S = 0.01

SPREAD = {"run_up_mps": 0.15, "front_knee_deg": 2.0, "release_angle_deg": 1.0, "release_height_m": 0.03,
          "release_aim_deg": 0.5, "trunk_lean_deg": 3.0}  # MOCK
NOISE = {"release_speed_mps": 0.3, "distance_m": 0.8, "side_m": 0.4}  # MOCK
BLOCKS: dict[str, dict[str, float]] = {  # MOCK: what each block shifts
    "normal": {},
    "run-faster": {"run_up_mps": 0.6},
    "run-slower": {"run_up_mps": -0.6},
    "block-firmer": {"front_knee_deg": 8.0},
    "knee-gives": {"front_knee_deg": -8.0},
    "higher": {"release_angle_deg": 5.0},
    "lower": {"release_angle_deg": -5.0},
    "aim-left": {"release_aim_deg": -2.0},
    "aim-right": {"release_aim_deg": 2.0},
    "taller": {"release_height_m": 0.1},
}
CANDIDATES = tuple(b for b, shift in BLOCKS.items() if shift)
FAULTS = ("aim-left",)  # the one whose undo is the world's best fix


def accel(vx: np.ndarray, vy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    v = np.sqrt(vx * vx + vy * vy)
    return -K_D_PER_M * v * (vx + LIFT_PER_DRAG * vy), -K_D_PER_M * v * (vy - LIFT_PER_DRAG * vx) - G


def release_speed(run_up: np.ndarray, knee: np.ndarray) -> np.ndarray:
    return ARM_MPS + RUN_SHARE * np.asarray(run_up, float) + KNEE_MPS_PER_DEG * (np.asarray(knee, float) - 180.0)


def throw(f: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """The noiseless outcomes for these features (1-D arrays of one length)."""
    speed = release_speed(f["run_up_mps"], f["front_knee_deg"])
    _, r_land = fly(np.asarray(f["release_height_m"], float), speed, np.asarray(f["release_angle_deg"], float),
                    accel, np.full(np.shape(speed), np.inf), DT_S, max_flight_s=8.0)
    az = np.radians(f["release_aim_deg"])
    return {"release_speed_mps": speed, "distance_m": r_land * np.cos(az), "side_m": r_land * np.sin(az)}


def usual_throw(rng: np.random.Generator) -> dict[str, float]:
    """A simulated club thrower's usual throw (MOCK)."""
    return {"run_up_mps": float(rng.uniform(4.5, 6.0)), "front_knee_deg": float(rng.uniform(150.0, 165.0)),
            "release_angle_deg": float(rng.uniform(28.0, 38.0)), "release_height_m": float(rng.uniform(1.8, 2.1)),
            "release_aim_deg": float(rng.uniform(-2.0, 2.0)), "trunk_lean_deg": float(rng.uniform(15.0, 30.0))}


class JavelinWorld(ToyWorld):
    sport = "javelin"
    player_name = "thrower1"
    gap_s = 120.0
    features = FEATURES
    outcomes = OUTCOMES
    scored = SCORED
    blocks = BLOCKS
    spread = SPREAD
    noise = NOISE
    candidates = CANDIDATES
    faults = FAULTS

    def usual(self, rng: np.random.Generator) -> dict[str, float]:
        return usual_throw(rng)

    def physics(self, f: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        return throw(f)


__all__ = ["BLOCKS", "CANDIDATES", "FAULTS", "FEATURES", "JavelinWorld", "OUTCOMES", "SCORED", "accel", "release_speed",
           "throw", "usual_throw"]
