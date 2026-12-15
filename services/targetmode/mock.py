"""A MOCK session to try target mode on: two blocks, two different targets. Owner: aryan.

Every number here is made up (MOCK), drawn from a seeded generator, and every row's flags say MOCK. Block
`deep` aims at the deep-drive preset (0.40 m from the forehand side wall, 0.50 m above the service line) with
shotq's standard box; block `low` aims low and hard (0.50 m across, 1.10 m high) with a smaller box of its own
(0.30 m either side, 0.35 m above and below). In `deep` the in-zone drives are made with more shoulder turn
than the misses, so the block has enough drives on both sides for the test to run; in `low` too few drives hit
the zone for the test, one drive lost its wall point and one is too close to call.

`write(folder)` writes, in measure.build's shape: <folder>/processed/sessions/<name>/hits.parquet with
summary.json and swings/<hit>.json (the made-up forehand from physics/tests/swing_factory.py, via
measure.hit_files), and <folder>/raw/sessions/<name>/session.yaml with `targets:`. Used by the tests and by
`python -m targetmode mock --out <folder>`; never under data/raw or data/processed unless you say so.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

NAME = "mock-2026-12-21-targets"
SESSION_TARGET = {"from_forehand_wall_m": 0.8, "height_m": 1.78}
TARGETS = {"deep": {"from_forehand_wall_m": 0.4, "height_m": 2.28},
           "low": {"from_forehand_wall_m": 0.5, "height_m": 1.1, "half_width_m": 0.3, "half_height_m": 0.35}}
CLIPS = {"MOCK_0001.MOV": "deep", "MOCK_0002.MOV": "low"}
WALL_COLS = ("wall_x_m", "wall_y_m", "wall_unc_m", "miss_m", "launch_elev_deg", "launch_dir_deg")
NO_WALL_FLAG = "wall point not found: no turn in the ball's track near the wall sound"
UNC = 0.036
# (block, kind) per drive in hit order. in = inside the box, low/high/wide/tight = a miss that way,
# edge = on the box's edge (too close to call), none = no wall point.
PLAN = {"deep": ["in", "low", "in", "in", "low", "wide", "in", "low", "in", "edge", "in", "low", "in", "wide",
                 "in", "low", "in", "low", "in", "low"],
        "low": ["high", "in", "high", "wide", "high", "in", "high", "none", "in", "high", "edge", "wide", "in",
                "high"]}


def _box(block: str) -> tuple[float, float, float, float]:
    t = TARGETS[block]
    return t["from_forehand_wall_m"], t["height_m"], t.get("half_width_m", 0.4), t.get("half_height_m", 0.5)


def _point(block: str, kind: str, rng: np.random.Generator) -> tuple[float, float] | None:
    x, y, hw, hh = _box(block)
    if kind == "none":
        return None
    if kind == "in":
        return x + rng.uniform(-0.5, 0.5) * hw, y + rng.uniform(-0.5, 0.5) * hh
    if kind == "edge":
        return x + hw - 0.01, y + rng.uniform(-0.3, 0.3) * hh
    dx, dy = rng.uniform(-0.4, 0.4) * hw, rng.uniform(-0.4, 0.4) * hh
    if kind == "low":
        dy = -hh - rng.uniform(0.15, 0.5)
    elif kind == "high":
        dy = hh + rng.uniform(0.15, 0.6)
    elif kind == "wide":
        dx = hw + rng.uniform(0.15, 0.5)
    elif kind == "tight":
        dx = -min(x, hw + rng.uniform(0.15, 0.3))
    return max(0.05, x + dx), max(0.7, y + dy)


def rows(seed: int = 7) -> list[dict[str, Any]]:
    """The MOCK hit table's rows (the hit table contract's columns, as in coach's MOCK fixture)."""
    from coach.hits import MOCK_FIXTURE

    template = json.loads(MOCK_FIXTURE.read_text(encoding="utf-8"))["rows"][0]
    rng = np.random.default_rng(seed)
    out, i, t = [], 0, 10.0
    for clip, block in CLIPS.items():
        for kind in PLAN[block]:
            i += 1
            t += 6.0 + float(rng.uniform(0, 2))
            in_zone = kind == "in"
            turn = (31.0 if in_zone and block == "deep" else 21.0) + float(rng.normal(0, 2.5))
            r = dict(template, hit_id=f"{NAME}-{i:03d}", session=NAME, block=block, hit_no=i, clip=clip,
                     contact_frame=int(t * 240), t_contact_s=round(t, 4), t_wall_s=round(t + 0.13, 4),
                     minutes_since_warmup=round(2.0 + t / 60.0, 2), flags="MOCK", clean=True,
                     speed_launch_mps=round(40.0 + float(rng.normal(0, 2)), 1),
                     elbow_deg=round(145.0 + float(rng.normal(0, 6)), 1), shoulder_turn_deg=round(turn, 1),
                     stance_deg=round(30.0 + float(rng.normal(0, 4)), 1),
                     hand_vs_front_foot_m=round(0.2 + float(rng.normal(0, 0.05)), 3),
                     hand_speed_mps=round(10.0 + float(rng.normal(0, 0.6)), 2),
                     contact_height_m=round(0.6 + float(rng.normal(0, 0.05)), 3),
                     peak_rot_dps=round(2000.0 + float(rng.normal(0, 120)), 0),
                     forearm_roll_deg=round(135.0 + float(rng.normal(0, 8)), 1))
            p = _point(block, kind, rng)
            if p is None:
                for c in WALL_COLS:
                    r[c] = None
                r.update(clean=False, src_wall_point="failed", flags="MOCK; " + NO_WALL_FLAG)
            else:
                wx, wy = round(p[0], 3), round(p[1], 3)
                r.update(wall_x_m=wx, wall_y_m=wy, wall_unc_m=UNC, src_wall_point="auto",
                         miss_m=round(math.hypot(wx - SESSION_TARGET["from_forehand_wall_m"],
                                                 wy - SESSION_TARGET["height_m"]), 3))
            out.append(r)
    return out


def session_yaml() -> dict[str, Any]:
    from coach.hits import MOCK_FIXTURE

    info = dict(json.loads(MOCK_FIXTURE.read_text(encoding="utf-8"))["session"])
    info.update(session=NAME, mock=True, temperature_c=12.0, target=dict(SESSION_TARGET), blocks=dict(CLIPS),
                targets={k: dict(v) for k, v in TARGETS.items()})
    info["phone"] = dict(info["phone"], spot="A")
    return info


def _skeleton(row: dict[str, Any], k: int) -> dict[str, Any]:
    from measure.hit_files import swing_record
    from physics.tests.swing_factory import make_swing

    s = make_swing(y_up=True, lean=0.08 + 0.01 * (k % 8))
    J = np.array([f["joints"] for f in s["frames"]], dtype=float)
    tip = np.array([f["racketTip"] for f in s["frames"]], dtype=float)
    throat = np.array([f["racketThroat"] for f in s["frames"]], dtype=float)
    ft = np.array([f["t"] for f in s["frames"]], dtype=float)
    tc = float(row["t_contact_s"])
    return swing_record(row["hit_id"], tc + ft - ft[s["contactFrame"]], J, t_contact_s=tc, axes="y-up",
                        racket_tip=tip, racket_throat=throat, fps=240.0,
                        metadata={"session": NAME, "mock": True, "note": "MOCK: swing_factory"})


def write(folder: Path, seed: int = 7) -> tuple[Path, Path]:
    """(processed session folder, raw session folder) of the MOCK session, written under folder."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    import yaml

    from measure.hit_files import write_swings

    rs = rows(seed)
    proc = folder / "processed" / "sessions" / NAME
    proc.mkdir(parents=True, exist_ok=False)
    pq.write_table(pa.Table.from_pylist(rs), proc / "hits.parquet")
    write_swings(NAME, {r["hit_id"]: _skeleton(r, k) for k, r in enumerate(rs)}, proc / "swings")
    summary = {"session": NAME, "label": "MOCK", "hits": len(rs), "clean": sum(bool(r["clean"]) for r in rs),
               "wall_points": {"mode": "auto", "basis": "MOCK"}, "skeletons": {"written": len(rs)}}
    (proc / "summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    raw = folder / "raw" / "sessions" / NAME
    raw.mkdir(parents=True, exist_ok=False)
    (raw / "session.yaml").write_text(yaml.safe_dump(session_yaml(), sort_keys=False), encoding="utf-8")
    return proc, raw


__all__ = ["NAME", "TARGETS", "rows", "session_yaml", "write"]
