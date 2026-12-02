"""Write mock_hits.json: a MOCK hit table for building and testing the coach agent.

    cd services && python coach/tests/fixtures/make_mock_hits.py

Every value is made up (seeded, so the file is reproducible). The ball numbers are made
self-consistent with services/physics/ball.py's flight so the agent's tools behave
sensibly, but nothing here is a measurement. The file says MOCK, and the agent labels
every number from it MOCK on screen.

Three blocks of eight forehand drives by a right-hander:
- normal: a usual shoulder turn at contact, the ball near the target
- late:   less turn held at contact, so the ball drifts cross-court
- retest: the turn held again, the ball back towards the target
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))  # services/

from physics.ball import COURT_WIDTH_M, _rk4, launch_direction  # noqa: E402

from coach.hit_table import HIT_TABLE_COLUMNS  # noqa: E402

SESSION = {
    "session": "mock-2026-12-05",
    "player": "player1",
    "hand": "right",
    "tape_unc_m": 0.10,
    "phone": {"from_front_wall_m": 9.5, "from_forehand_wall_m": 3.2, "height_m": 1.3},
    "hitting_spot": {"from_front_wall_m": 5.0, "from_forehand_wall_m": 1.0, "contact_height_m": 0.6},
    "target": {"from_forehand_wall_m": 0.8, "height_m": 1.78},
}
BLOCKS = (("normal", 24.0), ("late", 14.0), ("retest", 22.0))  # block, mean shoulder turn at contact (deg)
PER_BLOCK = 8
AIM_PER_TURN = 0.9  # made-up link between turn held at contact and aim, deg per deg


def fly(contact: np.ndarray, speed: float, elev: float, az: float) -> tuple[np.ndarray, float, float]:
    p, v, t, dt = contact.astype(float), speed * launch_direction(elev, az), 0.0, 0.0005
    while t < 1.0:
        p1, v1 = _rk4(p, v, dt)
        if p1[2] <= 0:
            f = p[2] / (p[2] - p1[2])
            return p + f * (p1 - p), t + f * dt, float(np.linalg.norm(v + f * (v1 - v)))
        p, v, t = p1, v1, t + dt
    raise RuntimeError("ball never reached the front wall")


def main() -> None:
    rng = np.random.default_rng(7)
    target = np.array([COURT_WIDTH_M - SESSION["target"]["from_forehand_wall_m"], SESSION["target"]["height_m"]])
    rows = []
    hit_no = 0
    for block, turn_mean in BLOCKS:
        for _ in range(PER_BLOCK):
            hit_no += 1
            turn = float(rng.normal(turn_mean, 3.0))
            speed = float(rng.normal(42.0, 2.0))
            elev = float(rng.normal(11.0, 1.4))
            az = AIM_PER_TURN * (turn - 26.0) + float(rng.normal(0.0, 1.2))
            height = float(np.clip(rng.normal(0.62, 0.07), 0.4, 0.9))
            contact = np.array([COURT_WIDTH_M - 1.0 + rng.normal(0, 0.12), height, 5.0 + rng.normal(0, 0.15)])
            wall, flight, v_wall = fly(contact, speed, elev, az)
            wall_x = COURT_WIDTH_M - wall[0]  # from the forehand (right) side wall
            miss = float(np.hypot(wall[0] - target[0], wall[1] - target[1]))
            t_contact = 8.0 + 4.6 * hit_no + float(rng.normal(0, 0.3))
            elbow = float(rng.normal(149.0, 6.0)) + (14.0 if block == "late" and hit_no % 4 == 1 else 0.0)
            row = {
                "hit_id": f"{SESSION['session']}-{hit_no:03d}",
                "session": SESSION["session"],
                "player_id": SESSION["player"],
                "block": block,
                "hit_no": hit_no,
                "event": "drive",
                "clip": f"MOCK_{(hit_no - 1) // 4 + 1:04d}.MOV",
                "contact_frame": int(240 * (t_contact % 30)),
                # The recording columns need no random draws, so every other value stays as it was.
                "fps_real": 240.0,
                "cam_spot": "A",
                "feed": "tap",
                "scale_source": "height",
                "minutes_since_warmup": round(2.0 + t_contact / 60.0, 2),
                "t_contact_s": round(t_contact, 4),
                "t_wall_s": round(t_contact + flight + 0.0138, 4),
                "flight_time_s": round(flight, 4),
                "speed_launch_mps": round(speed, 2),
                "speed_launch_unc_mps": round(float(rng.uniform(1.0, 1.8)), 2),
                "speed_wall_mps": round(v_wall, 2),
                "wall_x_m": round(float(wall_x), 3),
                "wall_y_m": round(float(wall[1]), 3),
                "wall_unc_m": round(float(rng.uniform(0.03, 0.05)), 3),
                "miss_m": round(miss, 3),
                "launch_elev_deg": round(elev, 1),
                "launch_dir_deg": round(az, 1),
                "elbow_deg": round(elbow, 1),
                "shoulder_turn_deg": round(turn, 1),
                "stance_deg": round(float(rng.normal(30.0, 6.0)), 1),
                "hand_vs_front_foot_m": round(float(rng.normal(0.20, 0.06)), 3),
                "hand_speed_mps": round(float(rng.normal(11.0, 0.8)), 2),
                "contact_height_m": round(height, 3),
                "contact_x_m": round(float(COURT_WIDTH_M - contact[0]), 3),  # from the forehand side wall
                "contact_z_m": round(float(contact[2]), 3),  # from the front wall
                "forearm_roll_deg": round(float(rng.normal(138.0, 7.0)), 1),
                "roll_rate_dps": round(float(rng.normal(1400.0, 150.0)), 0),
                # One draw, as heading_deg had, so the rest of the made-up numbers do not move.
                "heading_change_deg": round(float(rng.normal(110.0, 4.0)), 1),
                "peak_rot_dps": round(float(rng.normal(2100.0, 200.0)), 0),
                "sync_unc_ms": round(float(rng.uniform(1.0, 2.8)), 2),
                "src_contact": "auto",
                "src_wall_time": "auto",
                "src_wall_point": "auto",
                "side_wall_first": False,
                "clean": True,
            }
            rows.append({c: row[c] for c in HIT_TABLE_COLUMNS})
    # A few rows the way real sessions look: one hand-clicked wall point, one hand-moved
    # contact, and one hit whose wall sound was not found (no flight time, no speed).
    rows[4]["src_wall_point"] = "hand"
    rows[19]["src_contact"] = "hand"
    bad = rows[11]
    bad["src_wall_time"] = "failed"
    for k in ("t_wall_s", "flight_time_s", "speed_launch_mps", "speed_launch_unc_mps", "speed_wall_mps",
              "launch_elev_deg", "launch_dir_deg"):
        bad[k] = None
    bad["clean"] = False
    assert all(tuple(r) == HIT_TABLE_COLUMNS for r in rows)
    out = {
        "label": "MOCK",
        "note": "Made-up hit table for building the coach agent before real hits exist. Not a measurement.",
        "session": SESSION,
        "rows": rows,
    }
    (HERE / "mock_hits.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {len(rows)} MOCK hits to {HERE / 'mock_hits.json'}")


if __name__ == "__main__":
    main()
