"""A SwingVision export to Ghost's tables: shots, bounces and (Pro exports) points. Owner: aryan.

read_export() takes the player's own export (.xlsx with its Shots sheet, and Points and Settings when there; or
a .csv of the Shots sheet) and the column map (columns.py), and returns:

- shots: one row per shot, both players, in the export's order (SHOT_COLUMNS). hitter is "player" for the
  player's own shots (--sv-player, by default the Settings sheet's Host Team: the account that recorded) and
  "opponent" otherwise; player_id is Ghost's id (--player) on the player's rows.
- bounces: one row per shot with a bounce position (BOUNCE_COLUMNS), SwingVision's own call as sv_call.
- points: one row per point from the Points sheet, with the score before it and the pressure flags
  (POINT_COLUMNS); empty when the export has no Points rows (they need SwingVision Pro).

Every number in these tables is SwingVision's, converted only in unit or frame, and labelled IMPORTED (or
IMPORTED (MOCK) for svimport's own made-up export). Never MEASURED: that label is only for Ghost's own measurement
code. Speeds go to m/s from mph (x 0.44704) or km/h (/ 3.6), the source value and unit kept beside them.
Positions go to Ghost's court frame as court.py says. An empty cell has its reason in `missing`.
"""

from __future__ import annotations

import csv
import hashlib
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from svimport import columns as cols
from svimport import court
from svimport import xlsx

IMPORTED, IMPORTED_MOCK = "IMPORTED", "IMPORTED (MOCK)"
SOURCE = "swingvision"
MPH_TO_MPS = 0.44704
KMH_TO_MPS = 1 / 3.6

SHOT_COLUMNS = ["shot_id", "source", "label", "player_id", "hitter", "sv_player", "t_s", "set", "game", "point",
                "shot_in_point", "stroke", "stroke_side", "sv_stroke", "shot_role", "serve", "hit_side", "hit_zone",
                "spin", "spin_rpm", "speed_mps", "speed_src_value", "speed_src_unit", "in_out", "landing_x_m",
                "landing_y_m", "landing_side_m", "landing_depth_m", "court_x_m", "court_y_m", "hit_x_m", "hit_y_m",
                "direction", "missing"]
BOUNCE_COLUMNS = ["bounce_id", "shot_id", "source", "label", "hitter", "stroke", "t_bounce_s", "t_shot_s",
                  "landing_x_m", "landing_y_m", "court_x_m", "court_y_m", "sv_call", "hit_side", "missing"]
POINT_COLUMNS = ["point_id", "source", "label", "set", "game", "point", "server", "winner", "detail",
                 "first_serve_in", "tiebreak", "games_before", "score_before", "break_point", "deuce", "set_point"]
NUMERIC = {"t_s", "spin_rpm", "speed_mps", "speed_src_value", "landing_x_m", "landing_y_m", "landing_side_m",
           "landing_depth_m", "court_x_m", "court_y_m", "hit_x_m", "hit_y_m", "t_bounce_s", "t_shot_s"}
INTS = {"shot_id", "set", "game", "point", "shot_in_point", "bounce_id", "point_id"}


@dataclass
class Imported:
    shots: list[dict[str, Any]]
    bounces: list[dict[str, Any]]
    points: list[dict[str, Any]]
    meta: dict[str, Any] = field(default_factory=dict)


def _num(v: Any) -> float | None:
    if v is None or isinstance(v, bool):
        return None
    try:
        x = float(str(v).strip()) if isinstance(v, str) else float(v)
    except ValueError:
        return None
    return x if math.isfinite(x) else None


def _r(v: float | None, nd: int = 4) -> float | None:
    return None if v is None else round(v, nd)


def _sheets(path: Path) -> dict[str, list[list[Any]]]:
    if path.suffix.lower() == ".csv":
        try:
            with path.open(newline="", encoding="utf-8-sig") as fh:
                rows = [[c if c != "" else None for c in r] for r in csv.reader(fh)]
        except (OSError, UnicodeDecodeError) as exc:
            raise cols.ImportRefused(f"{path}: not a readable CSV file ({exc})") from None
        return {"__csv__": rows}
    if path.suffix.lower() in (".xlsx", ".xlsm"):
        try:
            return xlsx.read(path)
        except xlsx.XlsxError as exc:
            raise cols.ImportRefused(str(exc)) from None
    raise cols.ImportRefused(f"{path}: svimport reads a .csv or .xlsx export, not {path.suffix or 'this file'}")


def _sheet(sheets: dict[str, list[list[Any]]], cmap: dict[str, Any], key: str) -> list[list[Any]] | None:
    if "__csv__" in sheets:
        return sheets["__csv__"] if key == "shots" else None
    want = str(cmap["sheets"][key]["name"]).lower()
    for name, rows in sheets.items():
        if name.strip().lower() == want:
            return rows
    return None


def _body(rows: list[list[Any]]) -> tuple[list[Any], list[list[Any]]]:
    rows = [r for r in rows]
    while rows and not any(c is not None for c in rows[0]):
        rows.pop(0)
    if not rows:
        return [], []
    return rows[0], [r for r in rows[1:] if any(c is not None for c in r)]


def _get(row: list[Any], res: cols.Resolved, f: str) -> Any:
    i = res.index.get(f)
    return row[i] if i is not None and i < len(row) else None


def _settings(sheets: dict[str, list[list[Any]]], cmap: dict[str, Any]) -> dict[str, Any]:
    rows = _sheet(sheets, cmap, "settings")
    if not rows:
        return {}
    head, body = _body(rows)
    res = cols.resolve("settings", head, cmap, allow_extra=True)
    if not body:
        return {}
    first = body[0]
    return {f: _get(first, res, f) for f in res.index}


def _who(name: str, player: str) -> str:
    return "player" if " ".join(name.split()).lower() == " ".join(player.split()).lower() else "opponent"


def read_export(path: str | Path, ghost_player: str, cmap: dict[str, Any], sv_player: str | None = None,
                allow_extra: bool = False) -> Imported:
    """The export as Ghost's tables (module doc); ImportRefused when it does not match the map."""
    path = Path(path).expanduser()
    if not path.is_file():
        raise cols.ImportRefused(f"{path}: no such file")
    sheets = _sheets(path)
    settings = _settings(sheets, cmap)
    mock = bool(settings.get("ghost_mock"))
    label = IMPORTED_MOCK if mock else IMPORTED
    rows = _sheet(sheets, cmap, "shots")
    if rows is None:
        raise cols.ImportRefused(f"{path}: no {cmap['sheets']['shots']['name']!r} sheet (sheets: "
                                 f"{', '.join(repr(s) for s in sheets)})")
    head, body = _body(rows)
    res = cols.resolve("shots", head, cmap, allow_extra=allow_extra)
    names = list(dict.fromkeys(" ".join(str(_get(r, res, "player")).split()) for r in body
                               if _get(r, res, "player") is not None))
    host = settings.get("host")
    who = sv_player or (str(host) if host else None)
    if who is None:
        if len(names) == 1:
            who = names[0]
        else:
            raise cols.ImportRefused(f"{path}: which player is you? No Settings sheet names the host, and the shots "
                                     f"name {len(names)} players ({', '.join(repr(n) for n in names)}). Pass "
                                     "--sv-player with your name as the export spells it")
    if not any(_who(n, who) == "player" for n in names):
        raise cols.ImportRefused(f"{path}: no shot is by {who!r} (the shots name "
                                 f"{', '.join(repr(n) for n in names) or 'nobody'}). Pass --sv-player")
    frame = cmap.get("frame") or {}
    bad: dict[str, set[str]] = {}
    shots: list[dict[str, Any]] = []
    for i, r in enumerate(body):
        shots.append(_shot(i, r, res, cmap, who, ghost_player, label, frame, bad))
    cols.refuse_values(bad, "shots")
    bounces = [_bounce(s) for s in shots if s["court_x_m"] is not None]
    for j, b in enumerate(bounces):
        b["bounce_id"] = j
    for s in shots:
        s.pop("t_bounce_raw", None)
    points, pres = _points(sheets, cmap, who, settings, label, allow_extra)
    optional_absent = [f for f, spec in cmap["shots"].items() if not spec.get("required") and f not in res.index]
    meta = {"source": SOURCE, "label": label, "mock": mock, "file": path.name,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "player_id": ghost_player, "sv_player": who,
            "host": host, "players_in_export": names, "frame": frame,
            "columns": {"shots": {f: {"header": res.header[f], "source": res.source[f]} for f in res.index},
                        "points": ({f: {"header": pres.header[f], "source": pres.source[f]} for f in pres.index}
                                   if pres else {})},
            "ignored_columns": res.ignored + (pres.ignored if pres else []),
            "absent_fields": optional_absent,
            "counts": {"shots": len(shots), "player_shots": sum(s["hitter"] == "player" for s in shots),
                       "bounces": len(bounces), "points": len(points)},
            "note": "Every number is SwingVision's, converted in unit or frame only: IMPORTED, never MEASURED."}
    return Imported(shots, bounces, points, meta)


def _shot(i: int, r: list[Any], res: cols.Resolved, cmap: dict[str, Any], who: str, ghost: str, label: str,
          frame: dict[str, Any], bad: dict[str, set[str]]) -> dict[str, Any]:
    g = lambda f: _get(r, res, f)  # noqa: E731
    missing: list[str] = []
    name = " ".join(str(g("player") or "").split())
    hitter = _who(name, who)
    sv_stroke = g("stroke")
    stroke = cols.map_value(cmap, "stroke", sv_stroke, bad)
    side_map = cols.values(cmap, "stroke_side")
    stroke_side = side_map.get(" ".join(str(sv_stroke).split()).lower(), "") if sv_stroke else ""
    if stroke in ("forehand", "backhand"):
        stroke_side = stroke
    role = cols.map_value(cmap, "type", g("type"), bad) or ""
    serve = {"first_serve": "first", "second_serve": "second"}.get(role, "") if stroke == "serve" else ""
    hit_side = cols.map_value(cmap, "hit_side", g("hit_side"), bad)
    hit_zone = cols.map_value(cmap, "hit_zone", g("hit_zone"), bad)
    in_out = cols.map_value(cmap, "result", g("result"), bad)
    mph, kmh = _num(g("speed_mph")), _num(g("speed_kmh"))
    if mph is not None:
        speed, src, unit = mph * MPH_TO_MPS, mph, "mph"
    elif kmh is not None:
        speed, src, unit = kmh * KMH_TO_MPS, kmh, "km/h"
    else:
        speed, src, unit = None, None, ""
        missing.append("speed: no speed in the export for this shot")
    cx, cy = court.to_camera(_num(g("bounce_x")), _num(g("bounce_y")), frame)
    if cx is None:
        missing.append("landing: no bounce position in the export for this shot")
    elif hit_side is None:
        missing.append("landing: no Hit Side, so the hitter is taken to be at the near end")
    lx, ly = court.to_hitter(cx, cy, hit_side)
    side_m, depth_m = court.box_coords(lx, ly, hit_zone if stroke == "serve" else None)
    hx, hy = court.to_hitter(*court.to_camera(_num(g("hit_x")), _num(g("hit_y")), frame), hit_side)
    t = _num(g("video_time"))
    if t is None:
        missing.append("t_s: no Video Time in the export")
    sg = {}
    for f in ("set", "game"):
        v = _num(g(f))
        sg[f] = int(v) if v is not None and v >= 1 else None
        if sg[f] is None:
            missing.append(f"{f}: not in the shots sheet (SwingVision writes 0 there; the Points sheet has it)")
    point, shot_n = _num(g("point")), _num(g("shot"))
    spin = g("spin")
    return {"shot_id": i, "source": SOURCE, "label": label, "player_id": ghost if hitter == "player" else "opponent",
            "hitter": hitter, "sv_player": name, "t_s": _r(t, 3), "set": sg["set"], "game": sg["game"],
            "point": int(point) if point is not None else None,
            "shot_in_point": int(shot_n) if shot_n is not None else None, "stroke": stroke or "",
            "stroke_side": stroke_side, "sv_stroke": "" if sv_stroke is None else str(sv_stroke),
            "shot_role": role, "serve": serve, "hit_side": hit_side or "", "hit_zone": hit_zone or "",
            "spin": "" if spin is None else " ".join(str(spin).split()).lower(), "spin_rpm": _r(_num(g("spin_rpm")), 0),
            "speed_mps": _r(speed, 3), "speed_src_value": _r(src, 3), "speed_src_unit": unit, "in_out": in_out or "",
            "landing_x_m": _r(lx), "landing_y_m": _r(ly), "landing_side_m": _r(side_m), "landing_depth_m": _r(depth_m),
            "court_x_m": _r(cx), "court_y_m": _r(cy), "hit_x_m": _r(hx), "hit_y_m": _r(hy),
            "direction": "" if g("direction") is None else " ".join(str(g("direction")).split()).lower(),
            "t_bounce_raw": _num(g("bounce_time")), "missing": "; ".join(missing)}


def _bounce(s: dict[str, Any]) -> dict[str, Any]:
    missing = []
    tb = s.get("t_bounce_raw")
    if tb is None:
        missing.append("t_bounce_s: the export gives no bounce time, only the shot's Video Time (t_shot_s)")
    call = {"in": "in", "out": "out"}.get(s["in_out"], "unknown")
    if s["in_out"] == "net":
        missing.append("sv_call: SwingVision called this shot net, so its call on the bounce is unknown")
    return {"bounce_id": 0, "shot_id": s["shot_id"], "source": SOURCE, "label": s["label"], "hitter": s["hitter"],
            "stroke": s["stroke"], "t_bounce_s": _r(tb, 3), "t_shot_s": s["t_s"], "landing_x_m": s["landing_x_m"],
            "landing_y_m": s["landing_y_m"], "court_x_m": s["court_x_m"], "court_y_m": s["court_y_m"],
            "sv_call": call, "hit_side": s["hit_side"], "missing": "; ".join(missing)}


# ---- points and the score ---------------------------------------------------------------------------------

def _side(v: Any, who: str, settings: dict[str, Any], cmap: dict[str, Any], bad: dict[str, set[str]],
          f: str) -> str | None:
    if v is None:
        bad.setdefault(f, set()).add("(empty)")
        return None
    s = " ".join(str(v).split())
    hg = cols.values(cmap, "side_winner").get(s.lower())
    if hg:
        host = settings.get("host")
        if host is None:
            return "player" if hg == "host" else "opponent"  # the host is the account that recorded (RALLY)
        return _who(str(host), who) if hg == "host" else ("opponent" if _who(str(host), who) == "player"
                                                           else "player")
    names = {" ".join(str(settings.get(k) or "").split()).lower() for k in ("host", "guest")} | {who.lower()}
    if s.lower() in names:
        return _who(s, who)
    bad.setdefault(f, set()).add(s)
    return None


def _game_won(a: int, b: int, tb: bool) -> bool:
    return a >= (7 if tb else 4) and a - b >= 2


def _one_from_game(a: int, b: int, tb: bool) -> bool:
    return _game_won(a + 1, b, tb)


def _one_from_set(games_a: int, games_b: int, tb: bool) -> bool:
    return tb or (games_a + 1 >= 6 and games_a + 1 - games_b >= 2)


def score(points: list[dict[str, Any]]) -> None:
    """Fill each point's score before it and its pressure flags, from the points in order (module doc)."""
    games = {"player": 0, "opponent": 0}
    cur_set, cur_game = None, None
    pts = {"player": 0, "opponent": 0}
    names = ("0", "15", "30", "40")
    for p in points:
        if p["set"] != cur_set:
            cur_set, cur_game, games = p["set"], None, {"player": 0, "opponent": 0}
        if p["game"] != cur_game:
            cur_game, pts = p["game"], {"player": 0, "opponent": 0}
        tb = games["player"] == 6 and games["opponent"] == 6
        srv = p["server"]
        ret = "opponent" if srv == "player" else "player"
        s, r = pts[srv], pts[ret]
        if tb:
            sc = f"{s}-{r}"
        elif s >= 3 and r >= 3:
            sc = "deuce" if s == r else ("ad in" if s > r else "ad out")
        else:
            sc = f"{names[min(s, 3)]}-{names[min(r, 3)]}"
        bp = ""
        if not tb and _one_from_game(r, s, False):
            bp = "for" if ret == "player" else "against"
        setp = ""
        for side, other in (("player", "opponent"), ("opponent", "player")):
            if _one_from_game(pts[side], pts[other], tb) and _one_from_set(games[side], games[other], tb):
                setp = "for" if side == "player" else "against"
        p.update(tiebreak=tb, games_before=f"{games['player']}-{games['opponent']}", score_before=sc,
                 break_point=bp, deuce=bool(not tb and s >= 3 and s == r), set_point=setp)
        w = p["winner"]
        pts[w] += 1
        if _game_won(pts[w], pts["opponent" if w == "player" else "player"], tb):
            games[w] += 1
            pts = {"player": 0, "opponent": 0}
            cur_game = ("done", p["game"])  # a later row of the same game would start a fresh count


def _points(sheets: dict[str, list[list[Any]]], cmap: dict[str, Any], who: str, settings: dict[str, Any],
            label: str, allow_extra: bool) -> tuple[list[dict[str, Any]], cols.Resolved | None]:
    rows = _sheet(sheets, cmap, "points")
    if rows is None:
        return [], None
    head, body = _body(rows)
    if not head:
        return [], None
    res = cols.resolve("points", head, cmap, allow_extra=allow_extra)
    bad: dict[str, set[str]] = {}
    out = []
    for i, r in enumerate(body):
        nums = {f: _num(_get(r, res, f)) for f in ("set", "game", "point")}
        if any(v is None for v in nums.values()):
            bad.setdefault("set/game/point", set()).add(f"row {i + 2}")
            continue
        fsi = _get(r, res, "first_serve_in")
        out.append({"point_id": i, "source": SOURCE, "label": label, "set": int(nums["set"]),
                    "game": int(nums["game"]), "point": int(nums["point"]),
                    "server": _side(_get(r, res, "server"), who, settings, cmap, bad, "server"),
                    "winner": _side(_get(r, res, "winner"), who, settings, cmap, bad, "winner"),
                    "detail": "" if _get(r, res, "detail") is None else str(_get(r, res, "detail")),
                    "first_serve_in": "" if fsi is None else str(fsi).strip().lower() in ("1", "1.0", "true", "yes")})
    cols.refuse_values(bad, "points")
    score(out)
    return out, res


# ---- files -------------------------------------------------------------------------------------------------

def _cell(v: Any) -> Any:
    if v is None:
        return ""
    if isinstance(v, bool):
        return "true" if v else "false"
    return v


def write_csv(path: Path, rows: list[dict[str, Any]], columns: list[str]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(columns)
        for r in rows:
            w.writerow([_cell(r.get(c)) for c in columns])
    return path


def read_csv(path: Path) -> list[dict[str, Any]]:
    """A table svimport wrote, with numbers and flags typed back."""
    with path.open(newline="", encoding="utf-8") as fh:
        out = []
        for r in csv.DictReader(fh):
            row: dict[str, Any] = {}
            for k, v in r.items():
                if v == "":
                    row[k] = None if (k in NUMERIC or k in INTS) else ""
                elif k in INTS:
                    row[k] = int(float(v))
                elif k in NUMERIC:
                    row[k] = float(v)
                elif v in ("true", "false") and k in ("tiebreak", "deuce", "first_serve_in"):
                    row[k] = v == "true"
                else:
                    row[k] = v
            out.append(row)
        return out


__all__ = ["BOUNCE_COLUMNS", "IMPORTED", "IMPORTED_MOCK", "Imported", "POINT_COLUMNS", "SHOT_COLUMNS", "read_csv",
           "read_export", "score", "write_csv"]
