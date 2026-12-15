"""The simulated striking arm and its ball: a planar four-link chain on a turning pelvis, then flight. Owner: aryan.

Every number this file makes is MOCK; every constant it uses is ASSUMED (params.py).

Reuse, and why it is copied: feasible/sim.py's minimum-jerk joint motion and strike/packs/tennis_serve_world.py's
drag flight are the models wanted here, but both packages carry a "nothing outside this package imports me" test
(feasible/tests/test_io.py and strike's check K5c). Importing them would fail those tests, so the few lines of
math are copied, not imported:

    joint motion (feasible/sim.py Motion.at):  q(t) = -start + amount * (10 s^3 - 15 s^4 + 6 s^5),
                                               s = clip((t - t0) / duration, 0, 1)
    flight (strike tennis world _rates):       dv/dt = -K |v| v - g,   K = rho C_d (pi r^2) / (2 m), RK4 steps

The chain's absolute link headings are theta_0 = q_pelvis + q_coil (trunk), theta_1 = theta_0 + q_shoulder,
theta_2 = theta_1 + q_elbow, theta_3 = theta_2 + q_wrist, and the ball end of the racket moves at

    v = sum_k L_k theta'_k (-sin theta_k, cos theta_k),

the planar chain's forward kinematics. The ball leaves at BALL_PER_RACKET |v|, along v (a square face), and flies
to the front wall. All functions work on whole batches of swings at once (arrays of shape (n,)).
"""

from __future__ import annotations

import math

import numpy as np

from plantfault import params as P

FEATURES = ("pelvis_peak_ms", "trunk_peak_ms", "hip_shoulder_gap_ms", "backswing_deg", "elbow_at_contact_deg",
            "wrist_peak_ms", "wrist_lag_deg", "contact_height_m", "sway_cm", "racket_speed_mps", "ball_speed_mps",
            "ball_dir_deg", "wall_height_m", "wall_side_m")
FEATURE_TEXT = {
    "pelvis_peak_ms": "when the hips turn fastest, ms before (-) or after (+) contact",
    "trunk_peak_ms": "when the shoulders turn fastest, ms from contact",
    "hip_shoulder_gap_ms": "shoulders' peak minus hips' peak, ms (the kinetic chain's delay)",
    "backswing_deg": "how far hips plus shoulders turn back, deg",
    "elbow_at_contact_deg": "elbow angle at contact, deg (180 = straight)",
    "wrist_peak_ms": "when the wrist releases fastest, ms from contact",
    "wrist_lag_deg": "wrist cock still left at contact, deg",
    "contact_height_m": "height of the ball at contact, m",
    "sway_cm": "sideways drift of the body during the swing, cm",
    "racket_speed_mps": "racket speed at the ball, m/s",
    "ball_speed_mps": "ball speed off the racket, m/s",
    "ball_dir_deg": "ball direction off the usual line, deg (+ = cross-court)",
    "wall_height_m": "where the ball hits the front wall, above (+) or below (-) the usual target, m",
    "wall_side_m": "where the ball hits the front wall, sideways from the usual target, m (+ = cross-court)",
}
K_PER_M = P.AIR_KG_M3 * P.DRAG_COEFFICIENT * math.pi * P.BALL_RADIUS_M ** 2 / (2.0 * P.BALL_MASS_KG)
GRID_S = np.arange(-0.50, 0.10001, 0.001)  # for the trunk's peak


def _mj(s: np.ndarray) -> np.ndarray:
    return 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5


def _mj_rate(s: np.ndarray) -> np.ndarray:
    return 30 * s ** 2 - 60 * s ** 3 + 30 * s ** 4


def joint(m: dict[str, np.ndarray], t: np.ndarray | float) -> tuple[np.ndarray, np.ndarray]:
    """(angle deg, rate deg/s) of one minimum-jerk motion at time t (s from contact)."""
    raw = (t - m["t0"]) / m["duration"]
    s = np.clip(raw, 0.0, 1.0)
    inside = (raw > 0.0) & (raw < 1.0)
    return -m["start"] + m["amount"] * _mj(s), np.where(inside, m["amount"] * _mj_rate(s) / m["duration"], 0.0)


def draw_players(rng: np.random.Generator, n: int) -> dict[str, np.ndarray]:
    """n simulated players' own usual swings (MOCK), around BASE_MOTION with PLAYER_SPREAD."""
    sp = P.PLAYER_SPREAD
    out: dict[str, np.ndarray] = {}
    for name, (start, amount, t0, dur) in P.BASE_MOTION.items():
        k = rng.uniform(1 - sp["start"], 1 + sp["start"], n)
        out[f"{name}.start"], out[f"{name}.amount"] = start * k, amount * k
        out[f"{name}.t0"] = t0 + rng.uniform(-sp["t0_s"], sp["t0_s"], n)
        out[f"{name}.duration"] = dur * rng.uniform(1 - sp["duration"], 1 + sp["duration"], n)
    for i, length in enumerate(P.LINK_M):
        out[f"link{i}"] = length * rng.uniform(1 - sp["link"], 1 + sp["link"], n)
    out["height"] = P.CONTACT_HEIGHT_M + rng.uniform(-sp["height_m"], sp["height_m"], n)
    out["elev"] = P.ELEVATION_DEG + rng.uniform(-sp["elev_deg"], sp["elev_deg"], n)
    out["sway"] = np.zeros(n)
    out["pull"] = np.zeros(n)
    return out


def plant(player: dict[str, np.ndarray], severity: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """The swing with faults planted: severity maps a fault to (n,) signed severities (0 = absent). Signed faults
    (params.SIGNED_FAULTS) move both ways; for the rest only the size of the severity hurts."""
    sw = {k: np.array(v, dtype=float, copy=True) for k, v in player.items()}
    for fault, s in severity.items():
        s = np.asarray(s, dtype=float)
        size = s if fault in P.SIGNED_FAULTS else np.abs(s)
        for key, eff in P.FAULT_EFFECT[fault].items():
            if key == "height":
                sw["height"] = sw["height"] + eff * size
            elif key == "sway":
                sw["sway"] = sw["sway"] + eff * size
            else:
                motion, kind = key.split(".")
                if kind == "t0":
                    sw[f"{motion}.t0"] = sw[f"{motion}.t0"] + eff * size
                elif kind == "amount":
                    sw[f"{motion}.start"] = sw[f"{motion}.start"] * (1 - eff * size)
                    sw[f"{motion}.amount"] = sw[f"{motion}.amount"] * (1 - eff * size)
                else:  # "end": the joint starts as usual but stops short
                    sw[f"{motion}.amount"] = sw[f"{motion}.amount"] * (1 - eff * size)
    for motion, leak in P.SWAY_LEAK_PER_CM.items():
        k = 1 - leak * sw["sway"]
        sw[f"{motion}.start"], sw[f"{motion}.amount"] = sw[f"{motion}.start"] * k, sw[f"{motion}.amount"] * k
    sw["pull"] = sw["pull"] + P.SWAY_PULL_DEG_PER_CM * sw["sway"]
    return sw


def _motion(sw: dict[str, np.ndarray], name: str, extra_axis: bool = False) -> dict[str, np.ndarray]:
    keys = ("start", "amount", "t0", "duration")
    return {k: (sw[f"{name}.{k}"][:, None] if extra_axis else sw[f"{name}.{k}"]) for k in keys}


def racket(sw: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """(speed m/s, heading deg, joint angles at contact) of the ball end of the racket at contact (t = 0)."""
    q, qd = {}, {}
    for name in P.MOTIONS:
        q[name], qd[name] = joint(_motion(sw, name), 0.0)
    th = np.cumsum(np.radians(np.stack([q["pelvis"] + q["coil"], q["shoulder"], q["elbow"], q["wrist"]])), axis=0)
    thd = np.cumsum(np.radians(np.stack([qd["pelvis"] + qd["coil"], qd["shoulder"], qd["elbow"], qd["wrist"]])),
                    axis=0)
    L = np.stack([sw[f"link{i}"] for i in range(4)])
    vx = np.sum(-L * thd * np.sin(th), axis=0)
    vy = np.sum(L * thd * np.cos(th), axis=0)
    return np.hypot(vx, vy), np.degrees(np.arctan2(vx, vy)), q


def _rates(s: np.ndarray) -> np.ndarray:
    v = s[3:]
    speed = np.sqrt(np.sum(v * v, axis=0))
    acc = -K_PER_M * speed * v
    acc[1] -= P.G
    return np.concatenate([v, acc])


def fly(height: np.ndarray, speed: np.ndarray, elev_deg: np.ndarray, az_deg: np.ndarray) -> tuple[np.ndarray, ...]:
    """(height above the floor, sideways position) where each ball reaches the front wall. x sideways, y up, z to
    the wall; the contact point is at z = 0."""
    el, az = np.radians(elev_deg), np.radians(az_deg)
    s = np.stack([np.zeros_like(height), height, np.zeros_like(height), speed * np.cos(el) * np.sin(az),
                  speed * np.sin(el), speed * np.cos(el) * np.cos(az)]).astype(float)
    hit_y, hit_x = np.full(height.shape, np.nan), np.full(height.shape, np.nan)
    for _ in range(4000):
        k1 = _rates(s)
        k2 = _rates(s + 0.5 * P.DT_S * k1)
        k3 = _rates(s + 0.5 * P.DT_S * k2)
        k4 = _rates(s + P.DT_S * k3)
        new = s + P.DT_S / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
        cross = np.isnan(hit_y) & (s[2] < P.WALL_DISTANCE_M) & (new[2] >= P.WALL_DISTANCE_M)
        f = (P.WALL_DISTANCE_M - s[2]) / np.where(new[2] > s[2], new[2] - s[2], 1.0)
        hit_y = np.where(cross, s[1] + f * (new[1] - s[1]), hit_y)
        hit_x = np.where(cross, s[0] + f * (new[0] - s[0]), hit_x)
        s = new
        if not np.isnan(hit_y).any():
            return hit_y, hit_x
    raise P.PlantError("a simulated ball never reached the front wall; a swing is far outside the arm's range")


def simulate(sw: dict[str, np.ndarray], aim_heading: np.ndarray) -> dict[str, np.ndarray]:
    """The noiseless swing and ball for each swing. aim_heading: each player's usual racket heading (deg), so that
    ball_dir_deg is the direction off the player's own usual line."""
    speed, heading, q = racket(sw)
    ball = P.BALL_PER_RACKET * speed
    az = heading - aim_heading + sw["pull"]
    wall_y, wall_x = fly(sw["height"], ball, sw["elev"], az)
    tr = {k: sw[f"pelvis.{k}"][:, None] for k in ("start", "amount", "t0", "duration")}
    co = {k: sw[f"coil.{k}"][:, None] for k in ("start", "amount", "t0", "duration")}
    trunk_rate = joint(tr, GRID_S[None, :])[1] + joint(co, GRID_S[None, :])[1]
    trunk_peak = GRID_S[np.argmax(trunk_rate, axis=1)] * 1000.0
    pelvis_peak = (sw["pelvis.t0"] + sw["pelvis.duration"] / 2) * 1000.0
    return {
        "pelvis_peak_ms": pelvis_peak, "trunk_peak_ms": trunk_peak, "hip_shoulder_gap_ms": trunk_peak - pelvis_peak,
        "backswing_deg": sw["pelvis.start"] + sw["coil.start"], "elbow_at_contact_deg": 180.0 + q["elbow"],
        "wrist_peak_ms": (sw["wrist.t0"] + sw["wrist.duration"] / 2) * 1000.0, "wrist_lag_deg": -q["wrist"],
        "contact_height_m": sw["height"], "sway_cm": sw["sway"], "racket_speed_mps": speed, "ball_speed_mps": ball,
        "ball_dir_deg": az, "wall_y_m": wall_y, "wall_x_m": wall_x,
    }


def shot_score(out: dict[str, np.ndarray], target: dict[str, np.ndarray]) -> np.ndarray:
    """score (pts) = ball speed - MISS_PTS_PER_M * distance on the front wall from the player's usual target."""
    miss = np.hypot(out["wall_y_m"] - target["wall_y_m"], out["wall_x_m"] - target["wall_x_m"])
    return out["ball_speed_mps"] - P.MISS_PTS_PER_M * miss


def usual(player: dict[str, np.ndarray]) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """(usual racket heading, the usual swing's outcomes) for each player: the fault-free swing's own result is the
    target, so a planted fault is the only thing wrong."""
    _, heading, _ = racket(player)
    return heading, simulate(player, heading)


__all__ = ["FEATURES", "FEATURE_TEXT", "K_PER_M", "draw_players", "fly", "joint", "plant", "racket", "shot_score",
           "simulate", "usual"]
