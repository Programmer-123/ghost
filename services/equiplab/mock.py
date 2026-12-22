"""MOCK kit tests: a squash session and a tennis serve session, in two cases, so every command runs. Owner: aryan.

Everything here is made up (MOCK), drawn from a seeded generator, and every file says MOCK. The made-up player:

- squash drives: ball speed 40 m/s, SD 2 m/s shot to shot, a block-to-block drift of SD 0.4 m/s; the front-wall
  point scattered about 0.30 m either way around a spot near the target; the first bounce about 7.4 m from the
  front wall, SD 0.5 m.
- tennis first serves: an average ball speed to the bounce of 30 m/s, SD 1.5 m/s, block drift SD 0.3 m/s; the
  landing about 0.35 m across and 0.5 m deep around a spot in the wide zone, with serve's landing uncertainty.

Two cases: "faster", where kit B really adds FASTER m/s of pace (one shot SD) and nothing else; and "same", where
the kits do not differ at all. The kits are made-up words with made-up string tensions: nothing is measured.

squash: write() makes the hit table as measure.build does (hits.parquet, summary.json, label MOCK), a raw
session.yaml naming each clip's block, a bounces.json in bounce's shape (MOCK), and then runs shotq label (full
rule) in its own process, so shotq/labels.json in the session folder is shotq's own. tennis: one serve table per
block in serve's table shape (kind serve_table, label MOCK), each in a folder named after its block, beside a
session.yaml with the blocks and the wide zone. session() draws the same made-up player in memory, for validate.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from equiplab import data, plan as pl

SERVICES = Path(__file__).resolve().parents[1]
MOCK_NOW = datetime(2026, 12, 16, 9, 0, tzinfo=timezone.utc)  # the MOCK plans' sealing time, fixed
CASES = ("faster", "same")
KITS = {"squash": ("MOCK frame, strung at 25 lb (made up)", "the same MOCK frame, strung at 28 lb (made up)"),
        "tennis": ("MOCK frame, strung at 52 lb (made up)", "a lighter MOCK frame, strung at 52 lb (made up)")}
SHOT = {"squash": "drive", "tennis": "first"}
PACE = {"squash": (40.0, 2.0, 0.4), "tennis": (30.0, 1.5, 0.3)}  # MOCK: mean, shot SD, block drift SD (m/s)
FASTER = {"squash": 2.0, "tennis": 1.5}  # MOCK: what kit B adds in the faster case (one shot SD)
SQ_WALL = ((0.85, 0.30), (1.95, 0.30))  # MOCK: (mean, SD) across from the forehand wall and up
SQ_BOUNCE = ((0.55, 0.25), (7.4, 0.5))  # MOCK: (mean, SD) across and from the front wall
SQ_TARGET = {"from_forehand_wall_m": 0.8, "height_m": 1.78}
TN_LAND = ((3.5, 0.35), (5.5, 0.5))  # MOCK: (mean, SD) in box coordinates, side and depth
TN_SD = (0.05, 0.19)  # MOCK: the landing's one-sigma uncertainty across and along, as serve's MOCK table has
TN_ZONE = {"wide": {"side": "deuce", "from_centre_m": 3.6, "from_net_m": 5.4, "half_width_m": 0.5,
                    "half_depth_m": 0.75}}
NET_SHARE = 0.03  # MOCK
# The made-up sessions' seeds: day k draws from SESSION_SEED + k. 5, 6 and 7 were picked because with them each
# case shows its true answer (B faster: "B is better"; the same: "no difference ..."), which is not true of every
# seed: python -m equiplab.validate gives the real rates over many made-up players.
SESSION_SEED = 5
SERVE_COLUMNS = ["serve_id", "t_s", "bounce_frame", "contact_frame", "target", "type", "damp", "call",
                 "landing_x_m", "landing_y_m", "landing_side_m", "landing_depth_m", "landing_sd_x_m", "landing_sd_y_m",
                 "landing_unc_m", "in_out", "call_agrees", "close_call", "dist_to_target_m", "toss_side_m",
                 "toss_height_m", "contact_height_m", "peak_arm_speed_dps", "toss_to_impact_s", "shock_g",
                 "ball_speed_proxy_mps", "sync_unc_ms"]
SWING = ("toss_side_m", "toss_height_m", "contact_height_m", "peak_arm_speed_dps", "toss_to_impact_s", "shock_g")


def name(sport: str, case: str, day: int = 0) -> str:
    return f"mock-2026-12-{17 + 2 * day}-equiplab-{sport}-{case}"


def make_plan(sport: str, goal: str = "pace", seed: int = 0, per_block: int | None = None,
              n_blocks: int = pl.DEFAULT_BLOCKS) -> dict[str, Any]:
    a, b = KITS[sport]
    return pl.make(a, b, sport, SHOT[sport], goal=goal, n_blocks=n_blocks, per_block=per_block, seed=seed,
                   mock=True, now=MOCK_NOW)


def draws(plan: dict[str, Any], effect: float, rng: np.random.Generator, drift_per_block: float = 0.0,
          block_sd: float | None = None, zone_effect: float = 0.0) -> list[dict[str, Any]]:
    """One made-up session's shots in playing order: pace, the point, the bounce, and its block (module doc)."""
    sport = plan["sport"]
    mu, sd, bsd = PACE[sport]
    bsd = bsd if block_sd is None else block_sd
    out = []
    for b in plan["blocks"]:
        off = float(rng.normal(0.0, bsd)) + drift_per_block * (b["position"] - 1)
        add = effect if b["kit"] == "B" else 0.0
        for _ in range(b["shots"]):
            shot: dict[str, Any] = {"block": b["block"], "kit": b["kit"],
                                    "pace": mu + add + off + float(rng.normal(0.0, sd))}
            if sport == "squash":
                (mx, sx), (my, sy) = SQ_WALL
                shot["point"] = (mx + float(rng.normal(0, sx)), my + float(rng.normal(0, sy)))
                (bx, sbx), (by, sby) = SQ_BOUNCE
                shot["bounce"] = (bx + float(rng.normal(0, sbx)), by + float(rng.normal(0, sby)))
            else:
                (mx, sx), (my, sy) = TN_LAND
                shift = zone_effect if b["kit"] == "B" else 0.0
                shot["point"] = (mx + shift + float(rng.normal(0, sx)), my + float(rng.normal(0, sy)))
                shot["net"] = bool(rng.random() < NET_SHARE)
            out.append(shot)
    return out


# ---- in memory, for validate ----------------------------------------------------------------------------------

def session(plan: dict[str, Any], effect: float, rng: np.random.Generator, **kw: Any) -> data.Session:
    """A made-up session as data.load would give it, without files (pace and the point; zone for tennis)."""
    from equiplab import servezone as sz

    zone = sz.zone_from("wide", TN_ZONE["wide"])
    shots = []
    for i, s in enumerate(draws(plan, effect, rng, **kw)):
        sh = data.Shot(f"m{i:04d}", s["block"], i, pace=s["pace"], point=s["point"])
        if plan["sport"] == "tennis":
            row = _serve_row(i, s, 0.0)
            v = sz.judge(row, zone)
            sh.zone = None if v == sz.NO_BOUNCE else v
            sh.pace = row["ball_speed_proxy_mps"]
            sh.point = None if row["landing_side_m"] is None else (row["landing_side_m"], row["landing_depth_m"])
        shots.append(sh)
    return data.Session(name="mock-validate", sport=plan["sport"], mock=True, player="player1", source="memory",
                        shots=shots)


# ---- squash files ---------------------------------------------------------------------------------------------

def _template() -> tuple[dict[str, Any], dict[str, Any]]:
    from coach.hits import MOCK_FIXTURE

    fx = json.loads(MOCK_FIXTURE.read_text(encoding="utf-8"))
    return dict(fx["rows"][0]), dict(fx["session"])


def squash_rows(plan: dict[str, Any], session_name: str, shots: list[dict[str, Any]]) -> list[dict[str, Any]]:
    template, _ = _template()
    rows, t = [], 60.0
    last = None
    for i, s in enumerate(shots, start=1):
        t += 6.0 + (90.0 if last is not None and s["block"] != last else 0.0)
        last = s["block"]
        wx, wy = (round(v, 3) for v in s["point"])
        r = dict(template, hit_id=f"{session_name}-{i:03d}", session=session_name, block=s["block"], hit_no=i,
                 clip=f"MOCK_{s['block']}.MOV", contact_frame=int(t * 240), t_contact_s=round(t, 4),
                 t_wall_s=round(t + 0.13, 4), minutes_since_warmup=round(6.0 + t / 60.0, 2), flags="MOCK", clean=True,
                 speed_launch_mps=round(s["pace"], 2), speed_launch_unc_mps=1.4, wall_x_m=wx, wall_y_m=wy,
                 wall_unc_m=0.036, src_wall_point="auto",
                 miss_m=round(math.hypot(wx - SQ_TARGET["from_forehand_wall_m"], wy - SQ_TARGET["height_m"]), 3))
        rows.append(r)
    return rows


def _bounces(session_name: str, rows: list[dict[str, Any]], shots: list[dict[str, Any]]) -> dict[str, Any]:
    bs = [{"hit_id": r["hit_id"], "found": True, "why": "", "t_bounce_s": r["t_contact_s"] + 0.45,
           "bounce_x_m": round(s["bounce"][0], 3), "bounce_y_m": round(s["bounce"][1], 3), "unc_x_m": 0.12,
           "unc_y_m": 0.2, "parts_cm": {}, "px": None, "label": "MOCK"} for r, s in zip(rows, shots)]
    return {"report_only": True, "label": "MOCK", "session": session_name,
            "what": "MOCK bounces (equiplab), unc = 2.5 sd per axis",
            "floor_map": {"source": "clicks", "label": "clicked floor map", "basis": "MOCK clicks",
                          "n_floor_points": 6, "why_label": "MOCK", "provenance": {"source": "MOCK session",
                                                                                   "clicked_by": "MOCK"}},
            "bounces": bs}


def write_squash(plan: dict[str, Any], folder: Path, session_name: str, effect: float, seed: int) -> Path:
    """The processed session folder (module doc), with shotq's labels in it."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    import yaml

    shots = draws(plan, effect, np.random.default_rng(seed))
    rows = squash_rows(plan, session_name, shots)
    proc = folder / "processed" / "sessions" / session_name
    raw = folder / "raw" / "sessions" / session_name
    proc.mkdir(parents=True, exist_ok=False)
    raw.mkdir(parents=True, exist_ok=False)
    pq.write_table(pa.Table.from_pylist(rows), proc / "hits.parquet")
    (proc / "summary.json").write_text(json.dumps({"session": session_name, "label": "MOCK", "hits": len(rows),
                                                   "clean": len(rows), "note": "MOCK: equiplab.mock"}, indent=1)
                                       + "\n", encoding="utf-8")
    (proc / "bounces.json").write_text(json.dumps(_bounces(session_name, rows, shots), indent=1) + "\n",
                                       encoding="utf-8")
    _, info = _template()
    info.update(session=session_name, mock=True, temperature_c=12.0, target=dict(SQ_TARGET),
                blocks={f"MOCK_{b['block']}": b["block"] for b in plan["blocks"]})
    info["phone"] = dict(info["phone"], spot="A")
    (raw / "session.yaml").write_text("# MOCK equipment lab session (equiplab.mock): made up\n"
                                      + yaml.safe_dump(info, sort_keys=False), encoding="utf-8")
    done = subprocess.run([sys.executable, "-m", "shotq", "label", "--session", str(raw), "--hits",
                           str(proc / "hits.parquet"), "--bounces", str(proc / "bounces.json"), "--rule", "full",
                           "--out", str(proc / "shotq")], cwd=SERVICES, capture_output=True, text=True, timeout=600,
                          check=False)
    if not (proc / "shotq" / "labels.json").is_file():
        raise RuntimeError(f"shotq label did not write labels.json (exit {done.returncode}): {done.stderr[-400:]}")
    return proc


# ---- tennis files ---------------------------------------------------------------------------------------------

def _serve_row(i: int, s: dict[str, Any], t: float) -> dict[str, Any]:
    row: dict[str, Any] = {c: None for c in SERVE_COLUMNS}
    missing = {k: "MOCK: equiplab's made-up serve table has no swing" for k in SWING}
    missing["sync_unc_ms"] = "MOCK: no watch"
    row.update(serve_id=f"s{i + 1:03d}", t_s=round(t, 3), target="wide", type="first", damp=False)
    if s["net"]:
        row.update(call="net", in_out="net")
        for k in ("landing_x_m", "landing_y_m", "landing_unc_m", "dist_to_target_m", "ball_speed_proxy_mps"):
            missing[k] = "no bounce clicked (called net)"
    else:
        side, depth = s["point"]
        inside = -0.025 <= side <= 8.23 / 2 and 0.0 <= depth <= 6.40
        sd_x, sd_y = TN_SD
        row.update(landing_x_m=round(-side, 4), landing_y_m=round(depth + 23.77 / 2, 4), landing_side_m=round(side, 4),
                   landing_depth_m=round(depth, 4), landing_sd_x_m=sd_x, landing_sd_y_m=sd_y,
                   landing_unc_m=round(math.hypot(sd_x, sd_y), 4), in_out="in" if inside else "out",
                   call="in" if inside else "out", call_agrees=True,
                   dist_to_target_m=round(math.hypot(side - 3.6, depth - 5.4), 4),
                   ball_speed_proxy_mps=round(s["pace"], 2))
    row["missing"] = missing
    row["flags"] = []
    return row


def write_tennis(plan: dict[str, Any], folder: Path, session_name: str, effect: float, seed: int) -> Path:
    """The session folder: session.yaml and one serve table per block, in a folder named after it (module doc)."""
    import yaml

    shots = draws(plan, effect, np.random.default_rng(seed))
    root = folder / "sessions" / session_name
    root.mkdir(parents=True, exist_ok=False)
    info = {"session": session_name, "mock": True, "side": "deuce", "player": "player1",
            "blocks": {f"MOCK_{b['block']}": b["block"] for b in plan["blocks"]}, "targets": TN_ZONE}
    (root / "session.yaml").write_text("# MOCK equipment lab serve session (equiplab.mock): made up\n"
                                       + yaml.safe_dump(info, sort_keys=False), encoding="utf-8")
    for b in plan["blocks"]:
        mine = [s for s in shots if s["block"] == b["block"]]
        rows = [_serve_row(i, s, 8.0 + 20.0 * i) for i, s in enumerate(mine)]
        table = {"kind": "serve_table", "session": session_name, "clip": f"MOCK_{b['block']}.MOV", "side": "deuce",
                 "hand": "right", "fps": 60.0, "columns": SERVE_COLUMNS, "rows": rows,
                 "assumed": {"target_zones": TN_ZONE, "note": "MOCK zones"},
                 "notes": ["MOCK: equiplab's made-up serve table, in serve's table shape"],
                 "label": "MOCK", "report_only": True}
        (root / b["block"]).mkdir()
        (root / b["block"] / "table.json").write_text(json.dumps(table, indent=1) + "\n", encoding="utf-8")
    return root


def write(sport: str, case: str, folder: Path, sessions: int = 1, seed: int = 0, goal: str = "pace"
          ) -> dict[str, Any]:
    """The MOCK plan (plan-<seal>.json) and its sessions under folder: {"plan": path, "sessions": [paths]}."""
    if sport not in pl.SPORTS or case not in CASES:
        raise ValueError(f"sport is squash or tennis and case faster or same (got {sport!r}, {case!r})")
    plan = make_plan(sport, goal=goal, seed=seed)
    folder.mkdir(parents=True, exist_ok=True)
    plan_path = folder / f"plan-{plan['seal'][:12]}.json"
    if plan_path.exists():
        raise FileExistsError(plan_path)
    plan_path.write_text(json.dumps(plan, indent=1) + "\n", encoding="utf-8")
    effect = FASTER[sport] if case == "faster" else 0.0
    writer = write_squash if sport == "squash" else write_tennis
    paths = [writer(plan, folder, name(sport, case, k), effect, seed=SESSION_SEED + k) for k in range(sessions)]
    return {"plan": plan_path, "sessions": paths, "plan_json": plan}


__all__ = ["CASES", "FASTER", "KITS", "MOCK_NOW", "SESSION_SEED", "draws", "make_plan", "name", "session",
           "squash_rows", "write", "write_squash", "write_tennis"]
