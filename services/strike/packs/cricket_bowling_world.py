"""The cricket bowling pack's toy world (MOCK): a seam bowler's release speed, drag flight to the bounce. Owner: aryan.

A toy world proves the plumbing, not the sport: its constants give the kernel known answers to find, and none of
its numbers is a claim about real bowling.

Release speed. Faster bowlers tend to run in faster and to keep the front knee braced (extended) from front-foot
contact to release (for example R. Portus et al., J. Sports Sci. 22, 2004; P. Worthington et al., Sports
Biomechanics 12, 2013). The toy takes that as a straight line (ASSUMED):

    speed = ARM_MPS + RUN_SHARE * run_up + KNEE_MPS_PER_DEG * (front knee angle - 180)

Flight. From the release point the ball flies under gravity and quadratic drag with no swing and no seam movement
(ASSUMED), K = rho C_d (pi r^2) / (2 m), to its first bounce. Standard values: the pitch (MCC Laws: 20.12 m between
the stumps) and the ball (155.9 to 163 g, 22.4 to 22.9 cm round, so r about 36 mm); C_d = 0.45 is ASSUMED for a
seamed ball that is not swinging (published values for cricket balls run from about 0.4 to 0.5).

ASSUMED (made up for the toy, each listed here): ARM_MPS, RUN_SHARE and KNEE_MPS_PER_DEG; the release point is
RELEASE_TO_STUMPS_M from the batter's stumps; the ball leaves at the hand's release angle (+ up) and aim (+ toward
off side for a right-hander to a right-hander); trunk tilt at release changes nothing in this world, on purpose.

Outcomes: release speed; length, the bounce's distance from the batter's stumps; line, its distance sideways from
the middle-stump line (+ off side). A simulated player's usual ball bounces at AIM. FAULTS are the shifts a perfect
predictor undoes in at least 95% of players (`python -m strike.validate --calibrate cricket_bowling`, seeds 1000 to
1039); docs/frontier/STRIKE.md section 6 has the table. All MOCK.
"""

from __future__ import annotations

import math

import numpy as np

from strike.packs.toy import ToyWorld, fly, solve

FEATURES = ("run_up_mps", "front_knee_deg", "release_height_m", "release_angle_deg", "release_aim_deg",
            "trunk_tilt_deg")
OUTCOMES = ("release_speed_mps", "length_m", "line_m")
SCORED = OUTCOMES

G = 9.81
MASS_KG = 0.159
RADIUS_M = 0.0361
AIR_KG_M3 = 1.21
DRAG_COEFFICIENT = 0.45  # ASSUMED
K_PER_M = AIR_KG_M3 * DRAG_COEFFICIENT * math.pi * RADIUS_M ** 2 / (2.0 * MASS_KG)
ARM_MPS = 25.0  # ASSUMED
RUN_SHARE = 1.2  # ASSUMED
KNEE_MPS_PER_DEG = 0.15  # ASSUMED
RELEASE_TO_STUMPS_M = 18.9  # ASSUMED: about 1.2 m in front of the bowler's stumps
DT_S = 0.005
AIM = {"length_m": 7.0, "line_m": 0.15}  # ASSUMED: a good length, just outside off stump

SPREAD = {"run_up_mps": 0.15, "front_knee_deg": 2.0, "release_height_m": 0.02, "release_angle_deg": 0.25,
          "release_aim_deg": 0.15, "trunk_tilt_deg": 3.0}  # MOCK
NOISE = {"release_speed_mps": 0.3, "length_m": 0.2, "line_m": 0.05}  # MOCK
BLOCKS: dict[str, dict[str, float]] = {  # MOCK: what each block shifts
    "normal": {},
    "run-faster": {"run_up_mps": 0.6},
    "run-slower": {"run_up_mps": -0.6},
    "knee-braced": {"front_knee_deg": 10.0},
    "knee-bent": {"front_knee_deg": -10.0},
    "fuller": {"release_angle_deg": 0.8},
    "shorter": {"release_angle_deg": -0.8},
    "off-side": {"release_aim_deg": 0.6},
    "leg-side": {"release_aim_deg": -0.6},
    "taller": {"release_height_m": 0.08},
}
CANDIDATES = tuple(b for b, shift in BLOCKS.items() if shift)
FAULTS = ("knee-bent", "fuller", "shorter", "off-side", "leg-side")  # the ones whose undo is the world's best fix


def accel(vx: np.ndarray, vy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    v = np.sqrt(vx * vx + vy * vy)
    return -K_PER_M * v * vx, -K_PER_M * v * vy - G


def release_speed(run_up: np.ndarray, knee: np.ndarray) -> np.ndarray:
    return ARM_MPS + RUN_SHARE * np.asarray(run_up, float) + KNEE_MPS_PER_DEG * (np.asarray(knee, float) - 180.0)


def bowl(f: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """The noiseless outcomes for these features (1-D arrays of one length)."""
    speed = release_speed(f["run_up_mps"], f["front_knee_deg"])
    az = np.radians(f["release_aim_deg"])
    _, r_land = fly(np.asarray(f["release_height_m"], float), speed, np.asarray(f["release_angle_deg"], float),
                    accel, np.full(np.shape(speed), np.inf), DT_S, max_flight_s=3.0)
    return {"release_speed_mps": speed, "length_m": RELEASE_TO_STUMPS_M - r_land * np.cos(az),
            "line_m": r_land * np.sin(az)}


def usual_ball(rng: np.random.Generator) -> dict[str, float]:
    """A simulated bowler's usual ball (MOCK), with the release angle set so that it bounces at AIM."""
    u = {"run_up_mps": float(rng.uniform(4.5, 6.0)), "front_knee_deg": float(rng.uniform(148.0, 165.0)),
         "release_height_m": float(rng.uniform(2.0, 2.25)), "trunk_tilt_deg": float(rng.uniform(25.0, 40.0))}
    ahead = RELEASE_TO_STUMPS_M - AIM["length_m"]
    u["release_aim_deg"] = math.degrees(math.atan2(AIM["line_m"], ahead))
    speed = float(release_speed(u["run_up_mps"], u["front_knee_deg"]))

    def land(angles: np.ndarray) -> np.ndarray:
        n = angles.shape
        return fly(np.full(n, u["release_height_m"]), np.full(n, speed), angles, accel, np.full(n, np.inf), DT_S,
                   max_flight_s=3.0)[1]
    u["release_angle_deg"] = solve(land, math.hypot(ahead, AIM["line_m"]), -12.0, 2.0, "release angle", points=141)
    return u


class BowlingWorld(ToyWorld):
    sport = "bowling"
    player_name = "bowler1"
    gap_s = 45.0
    features = FEATURES
    outcomes = OUTCOMES
    scored = SCORED
    blocks = BLOCKS
    spread = SPREAD
    noise = NOISE
    candidates = CANDIDATES
    faults = FAULTS

    def usual(self, rng: np.random.Generator) -> dict[str, float]:
        return usual_ball(rng)

    def physics(self, f: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        return bowl(f)


__all__ = ["AIM", "BLOCKS", "BowlingWorld", "CANDIDATES", "FAULTS", "FEATURES", "K_PER_M", "OUTCOMES", "SCORED",
           "bowl", "release_speed", "usual_ball"]
