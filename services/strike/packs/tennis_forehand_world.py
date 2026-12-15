"""The tennis forehand pack's toy world (MOCK): a topspin drive with drag and Magnus lift. Owner: aryan.

A toy world proves the plumbing, not the sport: its constants give the kernel known answers to find, and none of
its numbers is a claim about real forehands.

The ball flies under gravity, quadratic drag and Magnus lift from topspin (spin held constant in flight, ASSUMED):

    dv/dt = -c |v| (C_d v - C_L (v_y, -v_x)) - g,    c = rho (pi r^2) / (2 m),    C_L = 1 / (2 + v / (r omega))

The lift coefficient is the usual fit for a spinning tennis ball (R. Cross and C. Lindsey, Technical Tennis, 2005;
after Watts and Ferrer, Am. J. Phys. 55, 1987); C_d = 0.55 as in tennis_serve_world.py. Standard values: the
court (ITF: 11.885 m baseline to net, net 0.914 m at the centre, singles half-width 4.115 m) and the ball (57.7 g,
33.5 mm radius).

ASSUMED (made up for the toy, each listed here):
- the ball leaves at BALL_PER_RACKET times the racket speed, at FACE_SHARE of the face tilt plus the rest of the
  swing path (both from the horizontal, + up), the way a golf ball starts mostly along the face;
- its spin is r omega = SPIN_SHARE times the racket speed times sin(path - face): a brush up the back of the ball;
- contact sits BEHIND_M behind the baseline; the ball goes PULL_DEG_PER_M degrees cross-court for each metre the
  contact is in front of the body;
- knee bend changes nothing in this world, on purpose, like the serve's toss height.

Outcomes: ball speed and spin off the racket, height over the net minus the net, landing depth beyond the net and
landing side (+ cross-court). In or out is not an outcome: a usual drive lands about 3 m inside the lines, so it is in
for nearly every strike and leaves the model nothing to learn (it failed K3 when it was one; in_court() still calls
it from the landing). A simulated player's usual drive lands
at AIM. FAULTS are the shifts a perfect predictor undoes in at least 95% of players (`python -m strike.validate
--calibrate tennis_forehand`, seeds 1000 to 1039); docs/frontier/STRIKE.md section 6 has the table. All MOCK.
"""

from __future__ import annotations

import math

import numpy as np

from strike.packs.toy import Accel, ToyWorld, fly, solve

FEATURES = ("racket_speed_mps", "swing_path_deg", "face_tilt_deg", "contact_height_m", "contact_ahead_m",
            "knee_bend_deg")
OUTCOMES = ("ball_speed_mps", "spin_rpm", "net_clearance_m", "landing_depth_m", "landing_side_m")
SCORED = OUTCOMES

NET_FROM_BASELINE_M = 23.77 / 2.0
NET_HEIGHT_M = 0.914
HALF_WIDTH_M = 8.23 / 2.0
G = 9.81
MASS_KG = 0.0577
RADIUS_M = 0.0335
AIR_KG_M3 = 1.21
DRAG_COEFFICIENT = 0.55
C_PER_M = AIR_KG_M3 * math.pi * RADIUS_M ** 2 / (2.0 * MASS_KG)
BALL_PER_RACKET = 1.1  # ASSUMED
FACE_SHARE = 0.7  # ASSUMED
SPIN_SHARE = 0.7  # ASSUMED
BEHIND_M = 0.5  # ASSUMED
PULL_DEG_PER_M = 20.0  # ASSUMED
DT_S = 0.005
AIM = {"landing_depth_m": 8.5, "landing_side_m": 1.5}  # ASSUMED: a usual drive, deep and a little cross-court

SPREAD = {"racket_speed_mps": 0.8, "swing_path_deg": 1.5, "face_tilt_deg": 0.4, "contact_height_m": 0.04,
          "contact_ahead_m": 0.04, "knee_bend_deg": 4.0}  # MOCK
NOISE = {"ball_speed_mps": 0.5, "spin_rpm": 150.0, "net_clearance_m": 0.05, "landing_depth_m": 0.25,
         "landing_side_m": 0.25}  # MOCK
BLOCKS: dict[str, dict[str, float]] = {  # MOCK: what each block shifts
    "normal": {},
    "faster": {"racket_speed_mps": 3.0},
    "slower": {"racket_speed_mps": -3.0},
    "brush-up": {"swing_path_deg": 8.0},
    "flatter": {"swing_path_deg": -8.0},
    "face-open": {"face_tilt_deg": 1.5},
    "face-closed": {"face_tilt_deg": -1.5},
    "early": {"contact_ahead_m": 0.15},
    "late": {"contact_ahead_m": -0.15},
    "high-contact": {"contact_height_m": 0.15},
}
CANDIDATES = tuple(b for b, shift in BLOCKS.items() if shift)
FAULTS = ("faster", "slower", "brush-up", "early", "late")  # the ones whose undo is the world's best fix


def accel(spin_r: np.ndarray) -> Accel:
    """The acceleration for a ball with r omega = spin_r (m/s)."""
    def a(vx: np.ndarray, vy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        v = np.sqrt(vx * vx + vy * vy)
        lift = 1.0 / (2.0 + v / np.maximum(spin_r, 1e-6))
        return (-C_PER_M * v * (DRAG_COEFFICIENT * vx - lift * vy),
                -C_PER_M * v * (DRAG_COEFFICIENT * vy + lift * vx) - G)
    return a


def launch(f: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(ball speed, launch angle in deg, r omega in m/s) off the racket."""
    speed = BALL_PER_RACKET * np.asarray(f["racket_speed_mps"], float)
    angle = FACE_SHARE * f["face_tilt_deg"] + (1.0 - FACE_SHARE) * f["swing_path_deg"]
    spin_r = SPIN_SHARE * f["racket_speed_mps"] * np.sin(np.radians(np.maximum(f["swing_path_deg"]
                                                                              - f["face_tilt_deg"], 0.0)))
    return speed, angle, spin_r


def in_court(clearance: np.ndarray, depth: np.ndarray, side: np.ndarray) -> np.ndarray:
    ok = (clearance > 0) & (depth > 0) & (depth <= NET_FROM_BASELINE_M) & (np.abs(side) <= HALF_WIDTH_M)
    return ok.astype(float)


def drive(f: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """The noiseless outcomes for these features (1-D arrays of one length)."""
    speed, angle, spin_r = launch(f)
    az = np.radians(PULL_DEG_PER_M * np.asarray(f["contact_ahead_m"], float))
    net = NET_FROM_BASELINE_M + BEHIND_M
    y_net, r_land = fly(np.asarray(f["contact_height_m"], float), speed, angle, accel(spin_r), net / np.cos(az),
                        DT_S)
    clearance = y_net - NET_HEIGHT_M
    depth = r_land * np.cos(az) - net
    side = r_land * np.sin(az)
    return {"ball_speed_mps": speed, "spin_rpm": spin_r / RADIUS_M * 60.0 / (2.0 * math.pi),
            "net_clearance_m": clearance, "landing_depth_m": depth, "landing_side_m": side}


def usual_drive(rng: np.random.Generator) -> dict[str, float]:
    """A simulated player's usual drive (MOCK): contact ahead set so it goes at AIM's side, face so it lands at
    AIM's depth."""
    u = {"racket_speed_mps": float(rng.uniform(24.0, 30.0)), "swing_path_deg": float(rng.uniform(22.0, 32.0)),
         "contact_height_m": float(rng.uniform(0.85, 1.05)), "knee_bend_deg": float(rng.uniform(20.0, 40.0))}
    net = NET_FROM_BASELINE_M + BEHIND_M
    az = math.atan2(AIM["landing_side_m"], AIM["landing_depth_m"] + net)
    u["contact_ahead_m"] = math.degrees(az) / PULL_DEG_PER_M
    along = math.hypot(AIM["landing_side_m"], AIM["landing_depth_m"] + net)

    def land(tilts: np.ndarray) -> np.ndarray:
        g = {k: np.full(tilts.shape, v) for k, v in u.items()}
        g["face_tilt_deg"] = tilts
        speed, angle, spin_r = launch(g)
        return fly(g["contact_height_m"], speed, angle, accel(spin_r), np.full(tilts.shape, np.inf), DT_S)[1]
    u["face_tilt_deg"] = solve(land, along, -4.0, 14.0, "face tilt")
    return u


class ForehandWorld(ToyWorld):
    sport = "forehand"
    player_name = "hitter1"
    gap_s = 15.0
    features = FEATURES
    outcomes = OUTCOMES
    scored = SCORED
    blocks = BLOCKS
    spread = SPREAD
    noise = NOISE
    candidates = CANDIDATES
    faults = FAULTS

    def usual(self, rng: np.random.Generator) -> dict[str, float]:
        return usual_drive(rng)

    def physics(self, f: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        return drive(f)


__all__ = ["AIM", "BLOCKS", "C_PER_M", "CANDIDATES", "FAULTS", "FEATURES", "ForehandWorld", "NET_HEIGHT_M",
           "OUTCOMES", "SCORED", "drive", "in_court", "launch", "usual_drive"]
