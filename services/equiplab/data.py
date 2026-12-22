"""Reading a session's shots, block by block, for one plan: squash from the hit table, tennis from serve tables.
Owner: aryan.

Squash: a processed session folder (measure.build's hits.parquet and summary.json), read through coach.hits so
only the session player's rows are read, or a hit table in the coach's MOCK fixture shape (.json, MOCK, as the
coach reads it). Only clean drives count. Per drive:

- pace: speed_launch_mps (its own uncertainty, speed_launch_unc_mps, is kept beside it);
- the wall point: wall_x_m, wall_y_m (wall_unc_m), for consistency;
- zone and depth: from shotq's labels in the session folder (shotq/labels.json), read as data, never imported.
  Each drive is judged by targetmode.zone against the labels' own target with shotq's standard box: in, miss, or
  too close to call (unsure). Depth is the first bounce's distance from the front wall (outcome.bounce_y_m), there
  only when shotq ran with bounces. Without labels, zone and depth say why they are not measured.

Tennis: a session folder holding serve tables (python -m serve table writes table.json) and, optionally, a
session.yaml with `blocks:` (a clip's name to its block), `session:` and `player:`. A table's block is its clip's
blocks: entry, else the name of the folder it is in. Only serves of the plan's type count, never damp-ball
serves. Per serve: pace is ball_speed_proxy_mps (an average over the flight from the server's feet to the bounce,
not the speed off the racket); the landing (landing_side_m, landing_depth_m, landing_unc_m) for consistency;
depth is landing_depth_m for serves that landed in the box; zone is serve's zone rule (servezone.py, copied)
against the called target's zone in the table's assumed.target_zones.

A session refuses: MOCK and real rows or files mixed, a block the plan does not name, a block split into two runs
or played out of the plan's order (squash; a serve table has no clock across clips, so tennis takes the plan's
order), and two tables for one block. A block named warmup is left out, and said so.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from coach.hits import HitTableError, finite, load_mock, load_table
from targetmode import zone as tz
from targetmode.targets import BlockTarget

from equiplab import servezone as sz

WARMUP = re.compile(r"^warm[\s_-]?up", re.I)
IN, MISS, UNSURE = "in", "miss", "unsure"
NO_LABELS = ("no shotq labels in the session folder (shotq/labels.json): run python -m shotq label on the session "
             "and write it there")
NO_BOUNCES = "shotq's labels have no first bounce: run shotq label with the session's bounces.json (the full rule)"


class DataError(ValueError):
    """A session that cannot be read for this plan, or sessions that cannot be scored together."""


@dataclass
class Shot:
    id: str
    block: str
    order: int
    pace: float | None = None
    pace_unc: float | None = None
    zone: str | None = None  # in, miss, unsure; None when not judged
    depth: float | None = None
    point: tuple[float, float] | None = None  # squash: wall (x, y); tennis: landing (side, depth); metres
    point_unc: float | None = None
    minutes_since_warmup: float | None = None


@dataclass
class Session:
    name: str
    sport: str
    mock: bool
    player: str
    source: str
    shots: list[Shot]
    why: dict[str, str] = field(default_factory=dict)  # goal -> why it is not measured in this session
    notes: list[str] = field(default_factory=list)
    order_checked: bool = True
    left_out: dict[str, int] = field(default_factory=dict)  # block -> shots left out (warm-up blocks)
    units: dict[str, str] = field(default_factory=dict)

    @property
    def label(self) -> str:
        return "MOCK" if self.mock else "MEASURED"

    def blocks(self) -> dict[str, list[Shot]]:
        out: dict[str, list[Shot]] = {}
        for s in self.shots:
            out.setdefault(s.block, []).append(s)
        return out


def _f(x: Any) -> float | None:
    return finite(x)


def is_warmup(block: str) -> bool:
    return bool(WARMUP.match(block.strip()))


def check_blocks(seen: list[str], plan_blocks: list[str]) -> None:
    """The blocks in playing order (one entry per shot) must be the plan's, each in one run, in the plan's order."""
    unknown = sorted({b for b in seen if b not in plan_blocks})
    if unknown:
        raise DataError(f"block(s) {', '.join(unknown)} are not in the plan (it names {', '.join(plan_blocks)}): "
                        "name the blocks as the plan's session.yaml snippet does")
    runs = [b for i, b in enumerate(seen) if i == 0 or seen[i - 1] != b]
    split = sorted({b for b in runs if runs.count(b) > 1})
    if split:
        raise DataError(f"block(s) {', '.join(split)} are split into more than one run of shots: a block is played "
                        "straight through with one kit")
    pos = {b: i for i, b in enumerate(plan_blocks)}
    if [pos[b] for b in runs] != sorted(pos[b] for b in runs):
        raise DataError(f"the blocks were played in the order {', '.join(runs)}, not the plan's "
                        f"({', '.join(b for b in plan_blocks if b in runs)}): the order is part of the plan")


# ---- squash ---------------------------------------------------------------------------------------------------

def _labels(folder: Path | None) -> dict[str, Any] | None:
    if folder is None:
        return None
    path = folder / "shotq" / "labels.json"
    if not path.is_file():
        return None
    try:
        lab = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise DataError(f"{path}: not readable JSON ({exc})") from None
    return lab if isinstance(lab, dict) else None


def _summary_label(folder: Path | None) -> str | None:
    if folder is None or not (folder / "summary.json").is_file():
        return None
    try:
        return str(json.loads((folder / "summary.json").read_text(encoding="utf-8")).get("label") or "") or None
    except (OSError, ValueError):
        return None


def _zone_and_depth(labels: dict[str, Any]) -> tuple[dict[str, str | None], dict[str, float]]:
    tg = labels.get("target") or {}
    x, y = _f(tg.get("from_forehand_wall_m")), _f(tg.get("height_m"))
    if x is None or y is None:
        raise DataError("shotq's labels name no target on the front wall")
    target = BlockTarget("session", x, y)  # shotq's standard box around the labels' own target
    word = {tz.IN: IN, tz.MISS: MISS, tz.UNSURE: UNSURE, tz.NO_WALL: None}
    zones = {j.hit_id: word[j.zone] for j in tz.judge_block(labels, target)}
    depth = {}
    for s in labels.get("shots") or []:
        v = _f((s.get("outcome") or {}).get("bounce_y_m"))
        if v is not None:
            depth[str(s.get("hit_id"))] = v
    return zones, depth


def load_squash(spec: str, plan_blocks: list[str], shot: str = "drive", player: str | None = None) -> Session:
    p = Path(spec).expanduser()
    folder: Path | None = None
    try:
        if p.is_file() and p.suffix == ".json":
            table = load_mock(p, player=player)
        elif p.is_dir() and (p / "hits.parquet").is_file():
            folder = p
            table = load_table(session=p.name, sessions_dir=p.resolve().parent, player=player)
        elif p.is_dir() and (p / "hits.json").is_file():
            folder = p
            table = load_mock(p / "hits.json", player=player)
        else:
            raise DataError(f"{spec}: not a processed session folder with hits.parquet, nor a MOCK hit-table .json")
    except (HitTableError, KeyError, ValueError) as exc:
        if isinstance(exc, DataError):
            raise
        raise DataError(f"{spec}: {exc}") from None
    flagged = [("MOCK" in str(r.get("flags") or "")) for r in table.rows]
    if any(flagged) and not all(flagged) and not table.mock:
        raise DataError(f"{spec}: MOCK and real rows are mixed in one hit table: score real data on its own")
    mock = bool(table.mock or (flagged and all(flagged)) or _summary_label(folder) == "MOCK")
    labels = _labels(folder)
    sess = Session(name=table.session, sport="squash", mock=mock, player=table.player, source=str(table.source),
                   shots=[], units={"pace": "m/s", "depth": "m", "consistency": "m"})
    zones: dict[str, str | None] = {}
    depth: dict[str, float] = {}
    if labels is None:
        sess.why["zone"] = sess.why["depth"] = NO_LABELS
    else:
        if str(labels.get("session")) != table.session:
            raise DataError(f"{spec}: shotq's labels are for session {labels.get('session')!r}, not {table.session}")
        if bool(labels.get("mock")) != mock:
            raise DataError(f"{spec}: shotq's labels are {'MOCK' if labels.get('mock') else 'real'} but the hit table "
                            f"is {'MOCK' if mock else 'real'}: MOCK and real data are never mixed")
        try:
            zones, depth = _zone_and_depth(labels)
        except tz.ZoneError as exc:
            raise DataError(f"{spec}: {exc}") from None
        if not depth:
            sess.why["depth"] = NO_BOUNCES
    seen: list[str] = []
    for r in table.rows:
        if (r.get("event") or "drive") != shot or not r.get("clean"):
            continue
        block = str(r.get("block") or "")
        if is_warmup(block):
            sess.left_out[block] = sess.left_out.get(block, 0) + 1
            continue
        hid = str(r.get("hit_id"))
        wx, wy = _f(r.get("wall_x_m")), _f(r.get("wall_y_m"))
        seen.append(block)
        sess.shots.append(Shot(hid, block, len(sess.shots), pace=_f(r.get("speed_launch_mps")),
                               pace_unc=_f(r.get("speed_launch_unc_mps")), zone=zones.get(hid),
                               depth=depth.get(hid), point=None if wx is None or wy is None else (wx, wy),
                               point_unc=_f(r.get("wall_unc_m")),
                               minutes_since_warmup=_f(r.get("minutes_since_warmup"))))
    if not sess.shots:
        raise DataError(f"{spec}: no clean {shot} in the hit table")
    check_blocks(seen, plan_blocks)
    if sess.left_out:
        sess.notes.append("left out as warm-up: " + ", ".join(f"{b} ({n} shots)" for b, n in sess.left_out.items()))
    return sess


# ---- tennis ---------------------------------------------------------------------------------------------------

def _yaml(folder: Path) -> dict[str, Any]:
    path = folder / "session.yaml"
    if not path.is_file():
        return {}
    import yaml

    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise DataError(f"{path}: not readable YAML ({exc})") from None
    return raw if isinstance(raw, dict) else {}


def _tables(folder: Path) -> list[tuple[Path, dict[str, Any]]]:
    out = []
    for p in sorted(folder.rglob("table*.json")):
        try:
            t = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(t, dict) and t.get("kind") == "serve_table" and isinstance(t.get("rows"), list):
            out.append((p, t))
    return out


def _block_of(path: Path, table: dict[str, Any], given: dict[str, str], plan_blocks: list[str]) -> str:
    clip = str(table.get("clip") or "")
    for key in (clip, Path(clip).stem):
        if key and key in given:
            return given[key]
    if path.parent.name in plan_blocks or is_warmup(path.parent.name):
        return path.parent.name
    raise DataError(f"{path}: no block for this serve table: name its clip ({clip or 'none'}) in session.yaml "
                    "blocks:, or put the table in a folder named after its block")


def load_tennis(spec: str, plan_blocks: list[str], shot: str = "first", player: str | None = None) -> Session:
    folder = Path(spec).expanduser()
    if not folder.is_dir():
        raise DataError(f"{spec}: a tennis session is a folder of serve tables (python -m serve table)")
    info = _yaml(folder)
    tables = _tables(folder)
    if not tables:
        raise DataError(f"{spec}: no serve table (table.json from python -m serve table) in the folder")
    given = {str(k): str(v) for k, v in (info.get("blocks") or {}).items()} if isinstance(info.get("blocks"),
                                                                                          dict) else {}
    labels = {str(t.get("label")) for _, t in tables}
    if len(labels) > 1 or (info.get("mock") is True and labels != {"MOCK"}):
        raise DataError(f"{spec}: MOCK and real serve tables are mixed in one session: score real data on its own")
    mock = labels == {"MOCK"}
    names = {str(t.get("session")) for _, t in tables if t.get("session")}
    if len(names) > 1 and not info.get("session"):
        raise DataError(f"{spec}: the serve tables are from different sessions ({', '.join(sorted(names))})")
    name = str(info.get("session") or (names.pop() if len(names) == 1 else folder.name))
    by_block: dict[str, tuple[Path, dict[str, Any]]] = {}
    for p, t in tables:
        b = _block_of(p, t, given, plan_blocks)
        if b in by_block:
            raise DataError(f"block {b} has two serve tables ({by_block[b][0].name} and {p.name}): one per block")
        by_block[b] = (p, t)
    pos = {b: i for i, b in enumerate(plan_blocks)}
    check_blocks(sorted((b for b in by_block if not is_warmup(b)), key=lambda b: pos.get(b, -1)), plan_blocks)
    sess = Session(name=name, sport="tennis", mock=mock, player=str(info.get("player") or player or "player1"),
                   source=str(folder), shots=[], order_checked=False,
                   units={"pace": "m/s", "depth": "m", "consistency": "m"})
    sess.notes.append("a serve table has no clock across clips, so the blocks are taken in the plan's order")
    any_zone = False
    for b in sorted((b for b in by_block if not is_warmup(b)), key=lambda b: pos[b]):
        p, t = by_block[b]
        zones = {}
        for k, v in ((t.get("assumed") or {}).get("target_zones") or {}).items():
            try:
                zones[str(k)] = sz.zone_from(str(k), v)
            except sz.ZoneError as exc:
                raise DataError(f"{p}: {exc}") from None
        rows = sorted((r for r in t["rows"] if isinstance(r, dict) and r.get("type") == shot and not r.get("damp")),
                      key=lambda r: (_f(r.get("t_s")) if _f(r.get("t_s")) is not None else math.inf,
                                     str(r.get("serve_id"))))
        for r in rows:
            z = zones.get(str(r.get("target") or ""))
            verdict = None if z is None else sz.judge(r, z)
            any_zone |= z is not None
            side, deep = _f(r.get("landing_side_m")), _f(r.get("landing_depth_m"))
            sess.shots.append(Shot(f"{b}:{r.get('serve_id')}", b, len(sess.shots),
                                   pace=_f(r.get("ball_speed_proxy_mps")),
                                   zone=None if verdict in (None, sz.NO_BOUNCE) else verdict,
                                   depth=deep if r.get("in_out") == "in" else None,
                                   point=None if side is None or deep is None else (side, deep),
                                   point_unc=_f(r.get("landing_unc_m"))))
    for b in by_block:
        if is_warmup(b):
            sess.left_out[b] = len(by_block[b][1]["rows"])
    if not sess.shots:
        raise DataError(f"{spec}: no {shot} serve (damp-ball serves left out) in the serve tables")
    if not any_zone:
        sess.why["zone"] = ("the serve tables have no target zones: build them with python -m serve table --targets "
                            "<session.yaml with targets:>, and call a target for each serve")
    sess.notes.append("pace is ball_speed_proxy_mps: the average speed from the server's feet to the bounce, not the "
                      "speed off the racket")
    return sess


def load(spec: str, plan: dict[str, Any], player: str | None = None) -> Session:
    blocks = [str(b["block"]) for b in plan["blocks"]]
    if plan["sport"] == "squash":
        return load_squash(spec, blocks, plan["shot"], player)
    return load_tennis(spec, blocks, plan["shot"], player)


__all__ = ["DataError", "IN", "MISS", "Session", "Shot", "UNSURE", "check_blocks", "is_warmup", "load",
           "load_squash", "load_tennis"]
