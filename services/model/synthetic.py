"""A made-up session with known relations, for the tests. Every number in it is MOCK. Owner: aryan.

Ten blocks named like the data day's (normal, slow, hard, early, late, open, closed, big turn, arm only,
normal again), 19 drives each. Each block moves one or two body or watch numbers. The ball follows rules
written here, so a test knows the answer:

    launch speed      = SPEED_PER_HAND * hand speed                                      + noise
    launch angle      = 9 deg - ELEV_PER_ROLL * (roll - 130) + ELEV_PER_HEIGHT * (contact height - 0.6) + noise
    launch direction  = 1 deg - DIR_PER_HAND_FOOT * (hand vs front foot - 0.2) + DIR_PER_TURN * (turn - 25) + noise

and physics/ball.py's flight (coach/rules_fix.fly_to_front_wall) carries the ball from the hit's own
contact point to the front wall. null=True then gives each ball to another drive at random, so nothing in
the swing predicts the ball: no model should beat the average then.
"""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any

import numpy as np

from acoustic.geometry import geometry_from_dict
from coach.hit_table import HIT_TABLE_COLUMNS
from coach.hits import HitTable
from coach.rules_fix import contact_point, fly_to_front_wall

SESSION = "mock-synthetic-2026-12-05"
INFO = {
    "session": SESSION, "player": "player1", "hand": "right", "tape_unc_m": 0.1,
    "phone": {"from_front_wall_m": 9.5, "from_forehand_wall_m": 3.2, "height_m": 1.3},
    "hitting_spot": {"from_front_wall_m": 5.0, "from_forehand_wall_m": 1.0, "contact_height_m": 0.6},
    "target": {"from_forehand_wall_m": 0.8, "height_m": 1.78},
}
BLOCKS: dict[str, dict[str, float]] = {
    "normal": {},
    "slow": {"hand_speed_mps": -2.5},
    "hard": {"hand_speed_mps": +2.5},
    "early": {"hand_vs_front_foot_m": +0.15},
    "late": {"hand_vs_front_foot_m": -0.15},
    "open": {"forearm_roll_deg": -15.0},
    "closed": {"forearm_roll_deg": +15.0},
    "big-turn": {"shoulder_turn_deg": +15.0},
    "arm-only": {"shoulder_turn_deg": -15.0, "elbow_deg": -10.0},
    "normal-2": {},
}
BASE = {  # (mean, spread) of each feature in a normal block
    "elbow_deg": (145.0, 5.0), "shoulder_turn_deg": (25.0, 4.0), "stance_deg": (30.0, 5.0),
    "hand_vs_front_foot_m": (0.20, 0.05), "hand_speed_mps": (10.0, 0.8), "contact_height_m": (0.60, 0.05),
    "forearm_roll_deg": (130.0, 5.0), "roll_rate_dps": (1500.0, 100.0), "heading_change_deg": (100.0, 6.0),
}
SPEED_PER_HAND = 4.2
ELEV_PER_ROLL = 0.25
ELEV_PER_HEIGHT = 10.0
DIR_PER_HAND_FOOT = 40.0
DIR_PER_TURN = 0.15
NOISE = {"speed": 1.0, "elev": 0.6, "dir": 0.6}


def launch_for(f: dict[str, float]) -> tuple[float, float, float]:
    """The rule's noiseless launch (speed m/s, angle deg, direction deg) for one swing's features."""
    return (SPEED_PER_HAND * f["hand_speed_mps"],
            9.0 - ELEV_PER_ROLL * (f["forearm_roll_deg"] - 130.0) + ELEV_PER_HEIGHT * (f["contact_height_m"] - 0.6),
            1.0 - DIR_PER_HAND_FOOT * (f["hand_vs_front_foot_m"] - 0.2) + DIR_PER_TURN * (f["shoulder_turn_deg"] - 25.0))


def session(seed: int = 0, per_block: int = 19, null: bool = False, unclean: int = 6,
            name: str = SESSION) -> HitTable:
    """The made-up session as a HitTable (mock=True, so every number is labelled MOCK)."""
    rng = np.random.default_rng(seed)
    geo = geometry_from_dict({**INFO, "session": name})
    rows: list[dict[str, Any]] = []
    launches = []
    n = 0
    for block, shift in BLOCKS.items():
        for _ in range(per_block):
            n += 1
            f = {c: float(rng.normal(m + shift.get(c, 0.0), s)) for c, (m, s) in BASE.items()}
            sp, el, az = launch_for(f)
            launches.append((sp + rng.normal(0, NOISE["speed"]), el + rng.normal(0, NOISE["elev"]),
                             az + rng.normal(0, NOISE["dir"])))
            row = {c: None for c in HIT_TABLE_COLUMNS}
            row.update(f)
            row.update({
                "hit_id": f"{name}-{n:03d}", "session": name, "player_id": "player1", "block": block, "hit_no": n,
                "event": "drive", "clip": f"MOCK_{block}.MOV", "contact_frame": 100 + n, "fps_real": 240.0,
                "cam_spot": "A", "feed": "tap", "scale_source": "height", "minutes_since_warmup": 2.0 + n * 0.3,
                "t_contact_s": 10.0 + 4.0 * n, "contact_x_m": float(rng.normal(1.0, 0.1)),
                "contact_z_m": float(rng.normal(5.0, 0.15)), "sync_unc_ms": 2.0, "peak_rot_dps": 2000.0,
                "src_contact": "auto", "src_wall_time": "auto", "src_wall_point": "auto", "side_wall_first": False,
                "clean": True, "flags": "",
            })
            rows.append(row)
    balls = []
    for row, (sp, el, az) in zip(rows, launches):
        p0 = contact_point(SimpleNamespace(geometry=geo), row)
        wall = fly_to_front_wall(p0, sp, el, az)
        balls.append({
            "speed_launch_mps": float(sp), "speed_launch_unc_mps": 1.0, "launch_elev_deg": float(el),
            "launch_dir_deg": float(az), "wall_y_m": float(wall[1]), "wall_x_m": float(geo.forehand_x(wall[0])),
            "wall_unc_m": 0.03, "miss_m": float(math.hypot(wall[0] - geo.target[0], wall[1] - geo.target[1])),
            "flight_time_s": 0.12, "speed_wall_mps": float(sp) * 0.9,
        })
    if null:  # every ball goes to another swing: nothing in the swing predicts it
        balls = [balls[i] for i in rng.permutation(len(balls))]
    for row, ball in zip(rows, balls):
        row.update(ball, t_wall_s=row["t_contact_s"] + 0.12)
    for row in rows[3:3 + unclean * 31:31][:unclean]:  # a few unclean hits spread over the blocks
        row.update({"clean": False, "forearm_roll_deg": None, "flags": "watch not measured yet"})
    return HitTable(session=name, rows=rows, source="model/synthetic.py (MOCK)", mock=True, geometry=geo,
                    geometry_label="MOCK", player="player1")


__all__ = ["BASE", "BLOCKS", "INFO", "SESSION", "launch_for", "session"]
