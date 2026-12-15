"""The badminton smash pack's toy world (MOCK): a shuttle under heavy quadratic drag, down over the net. Owner: aryan.

A toy world proves the plumbing, not the sport: its constants give the kernel known answers to find, and none of
its numbers is a claim about real smashes.

A shuttle is drag-dominated: it turns to fly cork first, and its speed falls fast toward a terminal speed U of
about 6.7 m/s (C. Cohen, B. Darbois Texier, D. Quere and C. Clanet, "The physics of badminton", New J. Phys. 17,
2015). With no lift and no spin (ASSUMED: a shuttle's spin barely bends its path):

    dv/dt = -(g / U^2) |v| v - g        so K = g / U^2 = 0.219 per m

Standard values: the court (BWF Laws: 13.40 m long, so 6.70 m from the net to each back line; the net 1.524 m
high at the centre; singles half-width 2.59 m) and the terminal speed above.

ASSUMED (made up for the toy, each listed here):
- the shuttle leaves at SHUTTLE_PER_RACKET times the racket head speed (it is far lighter than the head), at the
  face's tilt (+ up, so a smash is negative) and aim (+ to the player's right);
- contact sits distance_from_net_m behind the net (where the player stands: measured, not changeable), less how far
  in front of the body they hit it.

Outcomes: the shuttle's speed off the racket, its height over the net minus the net, landing depth beyond the net,
and landing side. In or out is not an outcome: a usual smash lands well inside the lines, so it is in for nearly every
strike and leaves the model nothing to learn (it failed K3 when it was one; in_court() still calls it). A simulated
player's usual smash lands at AIM. FAULTS are the shifts a perfect predictor undoes in at least 95% of players
(`python -m strike.validate --calibrate badminton_smash`, seeds 1000 to 1039); docs/frontier/STRIKE.md section 6 has
the table. All MOCK.
"""

from __future__ import annotations

import math

import numpy as np

from strike.packs.toy import ToyWorld, fly, solve

FEATURES = ("racket_speed_mps", "face_tilt_deg", "face_aim_deg", "contact_height_m", "contact_ahead_m",
            "distance_from_net_m")
OUTCOMES = ("shuttle_speed_mps", "net_clearance_m", "landing_depth_m", "landing_side_m")
SCORED = OUTCOMES

NET_HEIGHT_M = 1.524
HALF_LENGTH_M = 13.40 / 2.0
HALF_WIDTH_M = 5.18 / 2.0
G = 9.81
TERMINAL_MPS = 6.7
K_PER_M = G / TERMINAL_MPS ** 2
SHUTTLE_PER_RACKET = 1.5  # ASSUMED
DT_S = 0.004  # s: RK4 steps; 1 ms steps change no landing or net clearance by more than 0.04 mm
AIM = {"landing_depth_m": 5.0, "landing_side_m": 0.8}  # ASSUMED: a usual smash from the back, deep, a little aside

SPREAD = {"racket_speed_mps": 1.0, "face_tilt_deg": 0.5, "face_aim_deg": 0.6, "contact_height_m": 0.04,
          "contact_ahead_m": 0.04, "distance_from_net_m": 0.15}  # MOCK
NOISE = {"shuttle_speed_mps": 1.5, "net_clearance_m": 0.05, "landing_depth_m": 0.15,
         "landing_side_m": 0.15}  # MOCK
BLOCKS: dict[str, dict[str, float]] = {  # MOCK: what each block shifts
    "normal": {},
    "faster": {"racket_speed_mps": 4.0},
    "slower": {"racket_speed_mps": -4.0},
    "steeper": {"face_tilt_deg": -2.0},
    "flatter": {"face_tilt_deg": 2.0},
    "aim-right": {"face_aim_deg": 3.0},
    "aim-left": {"face_aim_deg": -3.0},
    "reach-up": {"contact_height_m": 0.12},
    "in-front": {"contact_ahead_m": 0.15},
    "behind": {"contact_ahead_m": -0.15},
}
CANDIDATES = tuple(b for b, shift in BLOCKS.items() if shift)
FAULTS = ("slower", "steeper", "flatter", "aim-right", "aim-left")  # the ones whose undo is the world's best fix


def accel(vx: np.ndarray, vy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    v = np.sqrt(vx * vx + vy * vy)
    return -K_PER_M * v * vx, -K_PER_M * v * vy - G


def in_court(clearance: np.ndarray, depth: np.ndarray, side: np.ndarray) -> np.ndarray:
    ok = (clearance > 0) & (depth > 0) & (depth <= HALF_LENGTH_M) & (np.abs(side) <= HALF_WIDTH_M)
    return ok.astype(float)


def smash(f: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """The noiseless outcomes for these features (1-D arrays of one length)."""
    speed = SHUTTLE_PER_RACKET * np.asarray(f["racket_speed_mps"], float)
    to_net = np.asarray(f["distance_from_net_m"], float) - np.asarray(f["contact_ahead_m"], float)
    az = np.radians(f["face_aim_deg"])
    y_net, r_land = fly(np.asarray(f["contact_height_m"], float), speed, np.asarray(f["face_tilt_deg"], float),
                        accel, to_net / np.cos(az), DT_S, max_flight_s=5.0)
    clearance = y_net - NET_HEIGHT_M
    depth = r_land * np.cos(az) - to_net
    side = r_land * np.sin(az)
    return {"shuttle_speed_mps": speed, "net_clearance_m": clearance, "landing_depth_m": depth,
            "landing_side_m": side}


def usual_smash(rng: np.random.Generator) -> dict[str, float]:
    """A simulated player's usual smash (MOCK), with the face set so that it lands at AIM."""
    back = float(rng.uniform(5.0, 6.0))
    u = {"racket_speed_mps": float(rng.uniform(40.0, 50.0)), "contact_height_m": float(rng.uniform(2.7, 3.0)),
         "contact_ahead_m": float(rng.uniform(0.3, 0.5)), "distance_from_net_m": back}
    ahead = back - u["contact_ahead_m"] + AIM["landing_depth_m"]
    u["face_aim_deg"] = math.degrees(math.atan2(AIM["landing_side_m"], ahead))
    along = math.hypot(ahead, AIM["landing_side_m"])

    def land(tilts: np.ndarray) -> np.ndarray:
        n = tilts.shape
        return fly(np.full(n, u["contact_height_m"]), np.full(n, SHUTTLE_PER_RACKET * u["racket_speed_mps"]), tilts,
                   accel, np.full(n, np.inf), DT_S, max_flight_s=5.0)[1]
    u["face_tilt_deg"] = solve(land, along, -25.0, 0.0, "face tilt", points=101)
    return u


class SmashWorld(ToyWorld):
    sport = "smash"
    player_name = "smasher1"
    gap_s = 12.0
    features = FEATURES
    outcomes = OUTCOMES
    scored = SCORED
    blocks = BLOCKS
    spread = SPREAD
    noise = NOISE
    candidates = CANDIDATES
    faults = FAULTS

    def usual(self, rng: np.random.Generator) -> dict[str, float]:
        return usual_smash(rng)

    def physics(self, f: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        return smash(f)


__all__ = ["AIM", "BLOCKS", "CANDIDATES", "FAULTS", "FEATURES", "K_PER_M", "NET_HEIGHT_M", "OUTCOMES", "SCORED",
           "SmashWorld", "accel", "in_court", "smash", "usual_smash"]
