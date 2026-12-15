"""A MOCK session to try shot types on: five blocks, five shots, the centre back-wall camera spot. Owner: aryan.

Every number here is made up (MOCK), drawn from a seeded generator, and every row's flags say MOCK. The blocks:

- straight: straight drives at the straight drive's preset front-wall box and floor zone (shots.py). Enough shots
  land on both sides of the zone for the in-zone against miss test to run, and the in-zone ones are made with more
  shoulder turn than the misses. One bounce is not found, one wall point is missing, one shot is too close to call.
- cross: cross-court drives at its presets, both parts.
- drop: drops at the drop's floor zone only (no front-wall box).
- boast: boasts at its presets, both parts (the side-wall hit is not measured: shots.py).
- lob: lobs at its presets. From the centre back-wall spot neither part is in view (coverage.py), so the block is
  never scored and the report says why. Its rows are made to match: no wall point (above the picture) and most
  bounces not found (below it).

session.yaml has `camera_spot: centre-back-wall` and a targets: entry per block in the shot form (targets.py).
`write(folder)` writes, in measure.build's shape: <folder>/processed/sessions/<name>/hits.parquet, summary.json,
bounces.json (in the bounce package's shape, labelled MOCK, unc at 2.5 sd per axis as bounce states it) and
swings/<hit>.json (the made-up forehand from physics/tests/swing_factory.py, via measure.hit_files), and
<folder>/raw/sessions/<name>/session.yaml. Used by the tests and by `python -m targetmode mock --shots --out <folder>`;
never under data/raw or data/processed unless you say so.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from targetmode.shots import SHOTS

NAME = "mock-2026-12-22-shots"
SESSION_TARGET = {"from_forehand_wall_m": 0.8, "height_m": 1.78}
CAMERA_SPOT = "centre-back-wall"
BLOCKS = {"straight": ("straight-drive", ("wall", "floor")), "cross": ("cross-court-drive", ("wall", "floor")),
          "drop": ("drop", ("floor",)), "boast": ("boast", ("wall", "floor")), "lob": ("lob", ("wall", "floor"))}
CLIPS = {f"MOCK_{i:04d}.MOV": b for i, b in enumerate(BLOCKS, start=1)}
WALL_COLS = ("wall_x_m", "wall_y_m", "wall_unc_m", "miss_m", "launch_elev_deg", "launch_dir_deg")
NO_WALL_FLAG = "wall point not found: no turn in the ball's track near the wall sound"
WALL_UNC = 0.036
BOUNCE_UNC = (0.06, 0.15)  # across, along: bounce's stated unc (2.5 sd)
NOT_FOUND = {"straight": "ball lost before a bounce", "drop": "ball lost before a bounce",
             "lob": "ball left the bottom of the frame before a bounce"}
# Per shot in hit order: (front-wall kind, floor kind). in = inside, low/high/fh/bh = a miss that way on the wall
# (fh, bh: nearer the forehand or backhand side wall), short/long/fh/bh = a miss that way on the floor, edge = on
# the edge (too close to call), none = not found, "" = the part is not set for the block.
PLAN: dict[str, list[tuple[str, str]]] = {
    "straight": [("in", "in"), ("low", "in"), ("in", "short"), ("in", "in"), ("in", "in"), ("low", "short"),
                 ("in", "in"), ("in", "none"), ("in", "short"), ("in", "in"), ("fh", "in"), ("in", "in"),
                 ("low", "in"), ("in", "edge"), ("in", "in"), ("in", "long"), ("low", "none"), ("in", "in"),
                 ("in", "short"), ("in", "in"), ("low", "in"), ("none", "in")],
    "cross": [("in", "in"), ("low", "in"), ("in", "short"), ("in", "in"), ("in", "fh"), ("high", "in"),
              ("in", "in"), ("edge", "in"), ("in", "short"), ("in", "in"), ("low", "in"), ("in", "fh"),
              ("in", "in"), ("in", "in")],
    "drop": [("", "in"), ("", "long"), ("", "in"), ("", "long"), ("", "bh"), ("", "in"), ("", "edge"),
             ("", "long"), ("", "in"), ("", "none"), ("", "long"), ("", "in")],
    "boast": [("in", "in"), ("high", "in"), ("in", "long"), ("in", "in"), ("none", "in"), ("high", "in"),
              ("in", "fh"), ("in", "in"), ("in", "long"), ("in", "in")],
    "lob": [("none", "none"), ("none", "short"), ("none", "none"), ("none", "none"), ("none", "short"),
            ("none", "none"), ("none", "short"), ("none", "none")],
}


def targets() -> dict[str, dict[str, Any]]:
    """session.yaml's targets: for the five blocks, each the shot's preset parts (shots.py, ASSUMED)."""
    out: dict[str, dict[str, Any]] = {}
    for b, (sid, parts) in BLOCKS.items():
        s = SHOTS[sid]
        e: dict[str, Any] = {"shot": s.words}
        if "wall" in parts and s.wall is not None:
            e["wall"] = dict(zip(("from_forehand_wall_m", "height_m", "half_width_m", "half_height_m"), s.wall))
        if "floor" in parts and s.floor is not None:
            e["floor"] = dict(zip(("from_forehand_wall_m", "from_front_wall_m", "half_width_m", "half_length_m"),
                                  s.floor))
        out[b] = e
    return out


def _wall(block: str, kind: str, rng: np.random.Generator) -> tuple[float, float] | None:
    s = SHOTS[BLOCKS[block][0]]
    assert s.wall is not None
    x, y, hw, hh = s.wall
    if kind in ("none", ""):
        return None
    if kind == "in":
        return x + rng.uniform(-0.5, 0.5) * hw, max(0.75, y + rng.uniform(-0.5, 0.5) * hh)
    if kind == "edge":
        return x + hw - 0.01, y + rng.uniform(-0.3, 0.3) * hh
    dx, dy = rng.uniform(-0.4, 0.4) * hw, rng.uniform(-0.4, 0.4) * hh
    if kind == "low":
        dy = -hh - rng.uniform(0.12, 0.3)
    elif kind == "high":
        dy = hh + rng.uniform(0.15, 0.5)
    elif kind == "fh":
        dx = -hw - rng.uniform(0.15, 0.3)
    elif kind == "bh":
        dx = hw + rng.uniform(0.15, 0.4)
    return min(6.3, max(0.05, x + dx)), max(0.7, y + dy)


def _floor(block: str, kind: str, rng: np.random.Generator) -> tuple[float, float] | None:
    s = SHOTS[BLOCKS[block][0]]
    assert s.floor is not None
    x, z, hw, hl = s.floor
    if kind in ("none", ""):
        return None
    if kind == "in":
        return min(6.35, max(0.05, x + rng.uniform(-0.5, 0.5) * hw)), z + rng.uniform(-0.5, 0.5) * hl
    if kind == "edge":
        return x + rng.uniform(-0.3, 0.3) * hw, z + hl - 0.03
    dx, dz = rng.uniform(-0.4, 0.4) * hw, rng.uniform(-0.4, 0.4) * hl
    if kind == "short":
        dz = -hl - rng.uniform(0.4, 0.9)
    elif kind == "long":
        dz = hl + rng.uniform(0.4, 0.9)
    elif kind == "fh":
        dx = -hw - rng.uniform(0.3, 0.6)
    elif kind == "bh":
        dx = hw + rng.uniform(0.3, 0.6)
    return min(6.35, max(0.05, x + dx)), min(9.7, max(0.1, z + dz))


def build(seed: int = 11) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """(the MOCK hit table's rows, bounces.json's bounce list)."""
    from coach.hits import MOCK_FIXTURE

    template = json.loads(MOCK_FIXTURE.read_text(encoding="utf-8"))["rows"][0]
    rng = np.random.default_rng(seed)
    rows, bounces, i, t = [], [], 0, 10.0
    for clip, block in CLIPS.items():
        for wk, fk in PLAN[block]:
            i += 1
            t += 6.0 + float(rng.uniform(0, 2))
            hit_in = wk in ("in", "") and fk in ("in", "")
            turn = (31.0 if hit_in and block == "straight" else 21.0) + float(rng.normal(0, 2.5))
            hid = f"{NAME}-{i:03d}"
            r = dict(template, hit_id=hid, session=NAME, block=block, hit_no=i, clip=clip, contact_frame=int(t * 240),
                     t_contact_s=round(t, 4), t_wall_s=round(t + 0.13, 4),
                     minutes_since_warmup=round(2.0 + t / 60.0, 2),
                     flags="MOCK", clean=True, speed_launch_mps=round(38.0 + float(rng.normal(0, 2)), 1),
                     elbow_deg=round(145.0 + float(rng.normal(0, 6)), 1), shoulder_turn_deg=round(turn, 1),
                     stance_deg=round(30.0 + float(rng.normal(0, 4)), 1),
                     hand_vs_front_foot_m=round(0.2 + float(rng.normal(0, 0.05)), 3),
                     hand_speed_mps=round(10.0 + float(rng.normal(0, 0.6)), 2),
                     contact_height_m=round(0.6 + float(rng.normal(0, 0.05)), 3),
                     peak_rot_dps=round(2000.0 + float(rng.normal(0, 120)), 0),
                     forearm_roll_deg=round(135.0 + float(rng.normal(0, 8)), 1))
            wk_eff = wk or "in"  # a floor-only block's shots still hit the front wall somewhere: near its preset
            p = _wall(block, wk_eff, rng) if SHOTS[BLOCKS[block][0]].wall is not None else None
            if p is None:
                for c in WALL_COLS:
                    r[c] = None
                r.update(clean=False, src_wall_point="failed", flags="MOCK; " + NO_WALL_FLAG)
            else:
                wx, wy = round(p[0], 3), round(p[1], 3)
                r.update(wall_x_m=wx, wall_y_m=wy, wall_unc_m=WALL_UNC, src_wall_point="auto",
                         miss_m=round(math.hypot(wx - SESSION_TARGET["from_forehand_wall_m"],
                                                 wy - SESSION_TARGET["height_m"]), 3))
            rows.append(r)
            q = _floor(block, fk or "in", rng)
            if q is None:
                bounces.append({"hit_id": hid, "found": False, "why": "MOCK: " + NOT_FOUND.get(block, "not found"),
                                "t_bounce_s": None, "bounce_x_m": None, "bounce_y_m": None, "unc_x_m": None,
                                "unc_y_m": None, "label": "MOCK"})
            else:
                bounces.append({"hit_id": hid, "found": True, "why": "", "t_bounce_s": round(t + 0.55, 4),
                                "bounce_x_m": round(q[0], 3), "bounce_y_m": round(q[1], 3),
                                "unc_x_m": BOUNCE_UNC[0], "unc_y_m": BOUNCE_UNC[1], "label": "MOCK"})
    return rows, bounces


def session_yaml() -> dict[str, Any]:
    from coach.hits import MOCK_FIXTURE

    info = dict(json.loads(MOCK_FIXTURE.read_text(encoding="utf-8"))["session"])
    info.update(session=NAME, mock=True, temperature_c=12.0, target=dict(SESSION_TARGET), blocks=dict(CLIPS),
                camera_spot=CAMERA_SPOT, targets=targets())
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


def write(folder: Path, seed: int = 11) -> tuple[Path, Path]:
    """(processed session folder, raw session folder) of the MOCK shot-types session, written under folder."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    import yaml

    from measure.hit_files import write_swings

    rs, bs = build(seed)
    proc = folder / "processed" / "sessions" / NAME
    proc.mkdir(parents=True, exist_ok=False)
    pq.write_table(pa.Table.from_pylist(rs), proc / "hits.parquet")
    write_swings(NAME, {r["hit_id"]: _skeleton(r, k) for k, r in enumerate(rs)}, proc / "swings")
    summary = {"session": NAME, "label": "MOCK", "hits": len(rs), "clean": sum(bool(r["clean"]) for r in rs),
               "wall_points": {"mode": "auto", "basis": "MOCK"}, "skeletons": {"written": len(rs)}}
    (proc / "summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    bj = {"report_only": True, "label": "MOCK", "session": NAME, "what": "MOCK bounces, unc = 2.5 sd per axis",
          "floor_map": {"source": "MOCK", "label": "MOCK floor map"}, "bounces": bs}
    (proc / "bounces.json").write_text(json.dumps(bj, indent=1) + "\n", encoding="utf-8")
    raw = folder / "raw" / "sessions" / NAME
    raw.mkdir(parents=True, exist_ok=False)
    (raw / "session.yaml").write_text(yaml.safe_dump(session_yaml(), sort_keys=False), encoding="utf-8")
    return proc, raw


__all__ = ["BLOCKS", "CAMERA_SPOT", "NAME", "PLAN", "build", "session_yaml", "targets", "write"]
