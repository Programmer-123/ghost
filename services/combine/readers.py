"""Turn Ghost's own tables into combine runs: the squash hit table and the tennis serve table. Owner: aryan.

Both read files only (the combine imports no other Ghost package), and both keep what the table says: a missing
cell stays missing, and the run's label is the table's.

    from_hits    squash.drive_box from a hit table (hits.parquet, a .csv of it, or a JSON {"rows": [...]} such as
                 the coach's MOCK fixture). Clean rows only, reference blocks (REF...) never, in contact order.
                 in_box and the distance come from wall_x_m and wall_y_m against the drill's box; the box's bottom
                 is cut off 0.15 m above the tin (0.48 m) and its top at the out line (4.57 m), as target mode does.
                 The frame rate is the lowest fps_real of the rows used.
    from_serves  tennis.serve_box from a serve table JSON (python -m serve table). Damp-ball serves never count.
                 in_out "in" is 1, "out" and "net" are 0, anything else is missing. The pace proxy is the table's
                 ball_speed_proxy_mps. Radar readings come only from a radar file the player typed (serve_id,mps).
    from_bowling cricket.bowling_spell from the bowling target report (python -m bowltarget report): its
                 target_practice.json (each delivery judged against the block's zone) and deliveries.json (the
                 time of each delivery and the radar). The block must be aimed at the combine's zone, a good
                 length on the off-stump channel (bowltarget's presets: 6.00 to 8.00 m from the batter's stumps,
                 0.10 to 0.40 m to the off side), so every bowler is judged on the same zone; a good length is also
                 where the camera behind the bowler resolves length best. In the zone is 1, a
                 miss is 0, a full toss is 0 (it did not pitch in the zone), too close to call and not seen are
                 missing. The radar speed is the typed pace_kph over 3.6.
"""

from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from combine.runs import LABELS, SCHEMA

TIN_M, TIN_CLEAR_M, OUT_LINE_M = 0.48, 0.15, 4.57
# the combine's bowling zone: bowltarget's "good" length and "off-stump channel" line presets (targets.py)
BOWL_ZONE = {"length_from_m": 6.0, "length_to_m": 8.0, "line_from_m": 0.1, "line_to_m": 0.4}


class ReaderError(ValueError):
    """A table the reader can't turn into a run."""


@dataclass(frozen=True)
class Box:
    """The drive box on the front wall: centre from the forehand side wall and above the floor, half sizes."""

    x_m: float = 0.75
    y_m: float = 2.0
    half_width_m: float = 0.40
    half_height_m: float = 0.50

    @property
    def bottom_m(self) -> float:
        return max(self.y_m - self.half_height_m, TIN_M + TIN_CLEAR_M)

    @property
    def top_m(self) -> float:
        return min(self.y_m + self.half_height_m, OUT_LINE_M)

    def inside(self, x: float, y: float) -> bool:
        return abs(x - self.x_m) <= self.half_width_m and self.bottom_m <= y <= self.top_m


def _f(v: Any) -> float | None:
    if v is None or isinstance(v, bool):
        return None
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def _true(v: Any) -> bool:
    return v is True or (isinstance(v, (int, float)) and not isinstance(v, bool) and v == 1) or (
        isinstance(v, str) and v.strip().lower() in ("true", "1", "yes"))


def read_hits(path: str | Path) -> tuple[list[dict[str, Any]], str | None]:
    """(rows, label or None) from hits.parquet, a csv of it, or a JSON with rows (and maybe a label)."""
    p = Path(path)
    if not p.is_file():
        raise ReaderError(f"{p}: no such hit table")
    if p.suffix == ".parquet":
        import pyarrow.parquet as pq  # only for parquet files
        return pq.read_table(p).to_pylist(), None
    if p.suffix == ".csv":
        with p.open(newline="", encoding="utf-8") as fh:
            return list(csv.DictReader(fh)), None
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ReaderError(f"{p}: not JSON ({exc.msg})") from exc
    if not isinstance(data, dict) or not isinstance(data.get("rows"), list):
        raise ReaderError(f"{p}: a JSON hit table holds rows")
    return data["rows"], data.get("label")


def _run(player: str, drill: str, run: int, day: str, label: str, adult_by: str, fps: float | None,
         placement: str | None, kit: list[str], source: str, reps: list[dict[str, Any]]) -> dict[str, Any]:
    if label not in LABELS:
        raise ReaderError(f"the run's label must be one of {', '.join(LABELS)}, not {label!r}")
    return {"schema": SCHEMA, "player": player, "drill": drill, "run": run, "date": day, "label": label,
            "adult_checked_by": adult_by,
            "capture": {"fps": fps, "single_take": True, "placement": placement, "kit": kit, "conditions": {},
                        "source": source},
            "cue": None, "reps": reps}


def from_hits(path: str | Path, player: str, run: int, day: str, adult_by: str, label: str | None = None,
              box: Box = Box(), block: str | None = None, placement: str | None = None) -> dict[str, Any]:
    """A squash.drive_box run from a hit table (see the module doc)."""
    rows, file_label = read_hits(path)
    label = label or file_label
    if label is None:
        raise ReaderError("this hit table carries no label: say --label MEASURED (a real session) or MOCK")
    if file_label is not None and label != file_label:
        raise ReaderError(f"the file says {file_label}; a run can't relabel it {label}")
    used = [r for r in rows if _true(r.get("clean")) and not str(r.get("block") or "").startswith("REF")
            and (block is None or str(r.get("block")) == block)]
    if not used:
        raise ReaderError("no clean hits to use" + (f" in block {block}" if block else ""))
    used.sort(key=lambda r: (_f(r.get("t_contact_s")) is None, _f(r.get("t_contact_s")) or 0.0))
    fps_seen = [f for f in (_f(r.get("fps_real")) for r in used) if f is not None]
    reps = []
    for i, r in enumerate(used, 1):
        x, y = _f(r.get("wall_x_m")), _f(r.get("wall_y_m"))
        seen = x is not None and y is not None
        reps.append({"rep": i, "t_s": _f(r.get("t_contact_s")), "block": "test", "values": {
            "in_box": (1 if box.inside(x, y) else 0) if seen else None,  # type: ignore[arg-type]
            "dist_to_target_m": round(math.hypot(x - box.x_m, y - box.y_m), 4) if seen else None,  # type: ignore
            "height_spread_m": y,
            "speed_top3_mps": _f(r.get("speed_launch_mps"))}})
    return _run(player, "squash.drive_box", run, day, label, adult_by, min(fps_seen) if fps_seen else None,
                placement, ["phone"], f"{Path(path).name} (hit table; box {box.x_m} m from the forehand wall, "
                f"{box.y_m} m high)", reps)


def read_radar(path: str | Path) -> dict[str, float]:
    """{serve_id: m/s} from a csv with columns serve_id,mps (the player's typed radar readings)."""
    out: dict[str, float] = {}
    with Path(path).open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            v = _f(row.get("mps"))
            if row.get("serve_id") and v is not None:
                out[str(row["serve_id"]).strip()] = v
    return out


def from_serves(path: str | Path, player: str, run: int, day: str, adult_by: str,
                radar: dict[str, float] | None = None, placement: str | None = None) -> dict[str, Any]:
    """A tennis.serve_box run from a serve table JSON (see the module doc)."""
    p = Path(path)
    try:
        t = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ReaderError(f"{p}: cannot read the serve table ({exc})") from exc
    if not isinstance(t, dict) or t.get("kind") != "serve_table" or not isinstance(t.get("rows"), list):
        raise ReaderError(f"{p} is not a serve table: run python -m serve table")
    rows = [r for r in t["rows"] if not _true(r.get("damp"))]
    if not rows:
        raise ReaderError("no serves to use (damp-ball serves never count)")
    if all(_f(r.get("t_s")) is not None for r in rows):
        rows.sort(key=lambda r: _f(r["t_s"]))  # type: ignore[arg-type,return-value]
    radar = radar or {}
    reps = []
    for i, r in enumerate(rows, 1):
        io = r.get("in_out")
        landed = _f(r.get("landing_x_m")) is not None
        reps.append({"rep": i, "t_s": _f(r.get("t_s")), "block": "test", "values": {
            "in_rate": 1 if io == "in" else (0 if io in ("out", "net") else None),
            "dist_to_target_m": _f(r.get("dist_to_target_m")) if landed else None,
            "pace_proxy_top3_mps": _f(r.get("ball_speed_proxy_mps")),
            **({"radar_top3_mps": radar.get(str(r.get("serve_id")))} if radar else {})}})
    return _run(player, "tennis.serve_box", run, day, str(t.get("label")), adult_by, _f(t.get("fps")), placement,
                ["phone"] + (["radar"] if radar else []), f"{p.name} (serve table)", reps)


def _load(p: Path, kind: str, how: str) -> dict[str, Any]:
    try:
        t = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ReaderError(f"{p}: cannot read it ({exc})") from exc
    if not isinstance(t, dict) or t.get("kind") != kind:
        raise ReaderError(f"{p} is not a {kind} file: {how}")
    return t


def from_bowling(practice: str | Path, deliveries: str | Path, block: str, player: str, run: int, day: str,
                 adult_by: str, ball: str, placement: str | None = None) -> dict[str, Any]:
    """A cricket.bowling_spell run from the bowling target report's two files (see the module doc)."""
    how = "run python -m bowltarget report"
    tp = _load(Path(practice), "bowl_target_practice", how)
    dt = _load(Path(deliveries), "bowl_deliveries", how)
    if tp.get("session") != dt.get("session"):
        raise ReaderError(f"the two files are from different sessions ({tp.get('session')}, {dt.get('session')})")
    label = str(dt.get("label"))
    if str(tp.get("label")) != label:
        raise ReaderError(f"the two files carry different labels ({tp.get('label')}, {label})")
    if not str(ball).strip():
        raise ReaderError("say which ball (hard, tennis ...): a hard ball and a tennis ball are never compared")
    b = next((x for x in tp.get("blocks", []) if x.get("block") == block), None)
    if b is None:
        raise ReaderError(f"no block {block!r} in the report (blocks: "
                          f"{', '.join(str(x.get('block')) for x in tp.get('blocks', []))})")
    t = b.get("target")
    if not isinstance(t, dict):
        raise ReaderError(f"block {block} has no target, so nothing judged it")
    off = [k for k, v in BOWL_ZONE.items() if _f(t.get(k)) is None or abs(_f(t.get(k)) - v) > 0.005]  # type: ignore
    if off:
        raise ReaderError(f"block {block} was aimed at {t}, not the combine's zone (a good length on the "
                          "off-stump channel: 6.00 to 8.00 m, 0.10 to 0.40 m to the off side); every bowler is "
                          "judged on the same zone")
    rows = {r.get("delivery_id"): r for r in dt.get("rows", []) if isinstance(r, dict)}
    judged = [j for j in b.get("judged", []) if j.get("delivery_id") in rows]
    if not judged:
        raise ReaderError(f"no judged deliveries in block {block}")
    if all(_f(rows[j["delivery_id"]].get("t_s")) is not None for j in judged):
        judged.sort(key=lambda j: _f(rows[j["delivery_id"]]["t_s"]))  # type: ignore[arg-type,return-value]
    reps, radar = [], False
    for i, j in enumerate(judged, 1):
        r = rows[j["delivery_id"]]
        z = j.get("zone")
        hit = 1 if z == "in" else 0 if z == "miss" or r.get("result") == "full_toss" else None
        kph = _f(r.get("pace_kph"))
        radar = radar or kph is not None
        reps.append({"rep": i, "t_s": _f(r.get("t_s")), "block": "test", "values": {
            "on_target_rate": hit, "radar_top3_mps": None if kph is None else round(kph / 3.6, 3)}})
    if not radar:
        for r in reps:
            del r["values"]["radar_top3_mps"]
    run_ = _run(player, "cricket.bowling_spell", run, day, label, adult_by, _f(dt.get("fps")), placement,
                ["phone"] + (["radar"] if radar else []), f"{Path(practice).name} block {block} (bowling target "
                "report)", reps)
    run_["capture"]["conditions"] = {"ball": str(ball).strip().lower()}
    return run_


__all__ = ["BOWL_ZONE", "Box", "ReaderError", "from_bowling", "from_hits", "from_serves", "read_hits", "read_radar"]
