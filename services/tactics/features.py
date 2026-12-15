"""Each point's patterns, from rallytrack's shot table or a SwingVision import, read as files. Owner: aryan.

rallytrack (docs/frontier/RALLYTRACK.md) writes JSON with "report_only": true and "rows", one row per shot with the
columns of its table.py COLUMNS. tactics reads only the columns in RT_NEEDED, and keys a rally by the start of its
shot_id ("<session>:r<rally_id>"). Who hit each shot is taken from the typed server, shots alternating from the
serve; a rally where rallytrack's own hitter (wearer or other, from the watch) disagrees, or whose first shot is
not a serve, gives no shot patterns (it is counted, and its length still counts).

Every pattern has a class, and classes are never pooled: MEASURED when every row it uses is MEASURED, PREDICTED
when any is PREDICTED (rallytrack's why_predicted says why). On rallytrack's MOCK rows the class follows the rule a
real row would meet: a bounce seen on both sides (bounce_method cusp) is MOCK, any other is PREDICTED (MOCK). Rows
from a SwingVision import are IMPORTED (or IMPORTED (MOCK)), a section of their own.

The patterns (the edges are ASSUMED, written before any session):

- first serve placement: the wearer's first serve that started the rally, by where it bounced across its box
  (landing_side_m, + wide): T within BOX_W_M / 3 of the centre line, wide beyond 2 BOX_W_M / 3, body between.
- return depth: the wearer's return, by its bounce beyond the net: short inside the service line (DEPTH_MID_M),
  deep beyond DEPTH_DEEP_M, mid between; missed when it went out or into the net.
- rally length: shots in the rally (rallytrack's rows; a double fault is 0): 0-4, 5-8, 9 or more.
- the wearer's last shot (not a serve) before the point ended: its depth as for the return, and its direction.
  The wearer hit from about where the ball before it bounced (that bounce's x stands in for the hit's x, ASSUMED);
  cross-court when the bounce lands on the other side of the centre line from there, down the line when on the
  same side, middle when either is within MIDDLE_M of the centre line.
- first or second serve: the typed serve that started a point the wearer served (COUNT).
"""

from __future__ import annotations

import math
from collections import defaultdict
from pathlib import Path
from typing import Any

from tactics.io import TacticsError, check_read, read_csv, read_json

NET_Y_M = 11.885  # half of the 23.77 m court (serve/court.py's numbers, as rallytrack types them)
BOX_W_M = 4.115  # the service box's width: the centre line to the singles sideline
DEPTH_MID_M = 6.40  # beyond the net to the service line
DEPTH_DEEP_M = 9.0  # ASSUMED: within about 2.9 m of the baseline is deep
MIDDLE_M = 1.0  # ASSUMED: within 1 m of the centre line is the middle
LENGTH_BANDS = ((0, 4), (5, 8), (9, None))
RT_NEEDED = ("shot_id", "rally_id", "shot_in_rally", "is_serve", "hitter", "hit_end", "landing_x_m", "landing_y_m",
             "landing_side_m", "in_out", "bounce_method", "label")
SV_SHOTS = ("point", "shot_in_point", "hitter", "stroke", "serve", "in_out", "landing_x_m", "landing_depth_m",
            "landing_side_m", "direction", "label")
SV_POINTS = ("point", "server", "winner", "break_point", "deuce", "set_point", "score_before", "first_serve_in",
             "label")

FAMILIES: dict[str, tuple[str, tuple[str, ...]]] = {
    "serve_place": ("your first serve's placement", ("T", "body", "wide")),
    "serve_in": ("the serve you played the point on", ("first", "second")),
    "return_depth": ("your return's depth", ("short", "mid", "deep", "missed")),
    "length": ("rally length", ("0-4", "5-8", "9+")),
    "last_dir": ("your last shot's direction", ("cross", "line", "middle", "missed")),
    "last_depth": ("your last shot's depth", ("short", "mid", "deep", "missed")),
    "last_combo": ("your last shot", ("cross deep", "cross mid", "cross short", "line deep", "line mid", "line short",
                                      "middle deep", "middle mid", "middle short", "missed")),
}
WORDS = {"T": "down the T", "body": "at the body", "wide": "out wide", "cross": "cross-court", "line": "down the line",
         "middle": "through the middle", "missed": "missed (out or into the net)", "short": "short (inside the "
         "service line)", "mid": "mid-depth", "deep": "deep", "first": "on a first serve", "second": "on a second "
         "serve"}
COUNT_FAMILIES = ("serve_in", "length")  # their categories come from the typed sheet or a count of rows


def say(family: str, cat: str) -> str:
    """Plain words for a category."""
    if family == "length":
        lo, hi = cat.rstrip("+").split("-") if "-" in cat else (cat.rstrip("+"), None)
        return f"rallies of {lo} to {hi} shots" if hi else f"rallies of {lo} or more shots"
    if family == "last_combo" and cat != "missed":
        d, dep = cat.split()
        return f"{WORDS[d]}, {WORDS[dep] if dep != 'short' else 'short'}"
    return WORDS.get(cat, cat)


def length_band(n: int) -> str:
    for lo, hi in LENGTH_BANDS:
        if hi is None and n >= lo:
            return f"{lo}+"
        if hi is not None and lo <= n <= hi:
            return f"{lo}-{hi}"
    return "?"


def depth_band(depth: float) -> str:
    return "short" if depth < DEPTH_MID_M else ("deep" if depth >= DEPTH_DEEP_M else "mid")


def serve_zone(side: float) -> str:
    return "T" if side < BOX_W_M / 3 else ("wide" if side >= 2 * BOX_W_M / 3 else "body")


def direction(hit_x: float, land_x: float) -> str:
    if abs(hit_x) < MIDDLE_M or abs(land_x) < MIDDLE_M:
        return "middle"
    return "line" if (hit_x > 0) == (land_x > 0) else "cross"


def _num(v: Any) -> float | None:
    if v is None or isinstance(v, bool) or v == "":
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def row_class(row: dict[str, Any]) -> str:
    lab = str(row.get("label") or "")
    if lab == "MEASURED":
        return "MEASURED"
    if lab == "PREDICTED":
        return "PREDICTED"
    if lab == "MOCK":
        return "MOCK" if row.get("bounce_method") == "cusp" else "PREDICTED (MOCK)"
    if lab in ("IMPORTED", "IMPORTED (MOCK)"):
        return lab
    raise TacticsError(f"shot {row.get('shot_id')!r}: label {lab!r} is not MEASURED, PREDICTED or MOCK")


def joint_class(classes: list[str]) -> str:
    """PREDICTED when any part is; the classes of one source never mix with another's."""
    if any(c.startswith("IMPORTED") for c in classes):
        return classes[0]
    if "PREDICTED (MOCK)" in classes:
        return "PREDICTED (MOCK)"
    if "MOCK" in classes:
        return "MOCK"
    return "PREDICTED" if "PREDICTED" in classes else "MEASURED"


# ---- rallytrack ---------------------------------------------------------------------------------------------------

def rally_key(shot_id: str) -> str:
    return shot_id.rsplit(":s", 1)[0] if ":s" in shot_id else shot_id


def read_rallytrack(path: str | Path) -> dict[str, Any]:
    """{"mock", "label", "rallies": {key: rows in order}, "by_id": {rally_id: key or None}}; refuses a file that is
    not rallytrack's report-only shot table."""
    data = read_json(path)
    if not isinstance(data, dict) or data.get("report_only") is not True or not isinstance(data.get("rows"), list):
        raise TacticsError(f"{path}: not a rallytrack table (needs \"report_only\": true and \"rows\")")
    rallies: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for j, r in enumerate(data["rows"]):
        if not isinstance(r, dict):
            raise TacticsError(f"{path}: row {j} is not a mapping")
        miss = [c for c in RT_NEEDED if c not in r]
        if miss:
            raise TacticsError(f"{path}: row {j} lacks the column(s) {', '.join(miss)} (rallytrack table.py COLUMNS)")
        row_class(r)
        rallies[rally_key(str(r["shot_id"]))].append(r)
    for rows in rallies.values():
        rows.sort(key=lambda r: int(r["shot_in_rally"]))
    by_id: dict[str, str | None] = {}
    for key, rows in rallies.items():
        rid = str(rows[0]["rally_id"])
        by_id[rid] = None if rid in by_id else key
    labels = {str(r["label"]) for r in data["rows"]}
    mock = labels == {"MOCK"} or str(data.get("label", "")).startswith("MOCK")
    if mock and labels - {"MOCK"}:
        raise TacticsError(f"{path}: MOCK rows mixed with real ones")
    return {"mock": mock, "label": data.get("label"), "rallies": dict(rallies), "by_id": by_id,
            "n_rows": len(data["rows"])}


def _landing(r: dict[str, Any]) -> tuple[float, float] | None:
    x, y = _num(r.get("landing_x_m")), _num(r.get("landing_y_m"))
    return None if x is None or y is None else (x, y)


def _depth(r: dict[str, Any]) -> float | None:
    xy = _landing(r)
    if xy is None:
        return None
    end = r.get("hit_end") or ("near" if xy[1] > NET_Y_M else "far")
    return xy[1] - NET_Y_M if end == "near" else NET_Y_M - xy[1]


def _missed(r: dict[str, Any]) -> bool:
    return r.get("in_out") in ("out", "net")


def rt_features(p: dict[str, Any], rows: list[dict[str, Any]] | None) -> tuple[dict[str, tuple[str, str]],
                                                                             dict[str, str]]:
    """({family: (category, class)}, {family: why it is not there}) for one scored point."""
    feats: dict[str, tuple[str, str]] = {}
    why: dict[str, str] = {}
    srv = p["server_by_score"]
    if p["on_serve"] and p.get("serve"):
        feats["serve_in"] = (p["serve"], "COUNT")
    if rows is None:
        if p.get("how") == "double fault":
            feats["length"] = ("0-4", "COUNT")
        return feats, {"all": "no rally for this point in the shot table"}
    feats["length"] = (length_band(len(rows)), "COUNT")
    if not rows[0].get("is_serve"):
        return feats, {"all": "the rally's first shot is not a serve in the shot table"}
    hitters = [srv if k % 2 == 0 else ("other" if srv == "wearer" else "wearer") for k in range(len(rows))]
    clash = [k for k, r in enumerate(rows) if r.get("hitter") in ("wearer", "other") and r["hitter"] != hitters[k]]
    if clash:
        return feats, {"all": "the watch's hitter disagrees with the typed server"}
    r0 = rows[0]
    if p["on_serve"] and p.get("serve") == "first":
        side = _num(r0.get("landing_side_m"))
        if side is not None and r0.get("in_out") in ("in", "unsure"):
            feats["serve_place"] = (serve_zone(side), row_class(r0))
        else:
            why["serve_place"] = "the serve's bounce is not in the table"
    if not p["on_serve"]:
        if len(rows) >= 2:
            rr = rows[1]
            if _missed(rr):
                feats["return_depth"] = ("missed", row_class(rr))
            elif _depth(rr) is not None:
                feats["return_depth"] = (depth_band(_depth(rr)), row_class(rr))
            else:
                why["return_depth"] = "the return's bounce is not in the table"
        else:
            why["return_depth"] = "no return in the table"
    mine = [k for k in range(1, len(rows)) if hitters[k] == "wearer"]
    if not mine:
        why["last"] = "the wearer hit no shot after the serve"
        return feats, why
    k = mine[-1]
    r = rows[k]
    if _missed(r):
        c = row_class(r)
        for fam in ("last_dir", "last_depth", "last_combo"):
            feats[fam] = ("missed", c)
        return feats, why
    dep = _depth(r)
    xy, prev = _landing(r), _landing(rows[k - 1])
    if dep is not None:
        feats["last_depth"] = (depth_band(dep), row_class(r))
    else:
        why["last_depth"] = "the last shot's bounce is not in the table"
    if xy is not None and prev is not None:
        c = joint_class([row_class(rows[k - 1]), row_class(r)])
        d = direction(prev[0], xy[0])
        feats["last_dir"] = (d, c)
        if dep is not None:
            feats["last_combo"] = (f"{d} {depth_band(dep)}", c)
    else:
        why["last_dir"] = "a bounce the direction needs is not in the table"
    return feats, why


def from_rallytrack(scored: list[dict[str, Any]], rt: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Each scored point with its patterns, and the counts of what could not be matched."""
    used: set[str] = set()
    out = []
    unmatched_keys = []
    for p in scored:
        rows = None
        if p.get("rally") is not None:
            key = str(p["rally"])
            if key not in rt["rallies"]:
                key = rt["by_id"].get(key) or key
            if key in rt["rallies"]:
                rows = rt["rallies"][key]
                used.add(key)
            else:
                unmatched_keys.append(str(p["rally"]))
        feats, why = rt_features(p, rows)
        out.append({**p, "features": feats, "why": why})
    notes = {"rallies_in_table": len(rt["rallies"]), "rallies_used": len(used),
             "rallies_not_on_sheet": sorted(set(rt["rallies"]) - used),
             "sheet_rallies_not_in_table": unmatched_keys,
             "no_patterns": sum(1 for p in out if "all" in p["why"] and p.get("rally") is not None
                                and str(p["rally"]) not in unmatched_keys),
             "hitter_clash": sum(1 for p in out if p["why"].get("all", "").startswith("the watch"))}
    return out, notes


# ---- a SwingVision import (svimport's shots.csv and points.csv) ---------------------------------------------------

def _truthy(v: Any) -> bool:
    return str(v).strip().lower() in ("true", "1", "yes")


def read_svimport(folder: str | Path) -> dict[str, Any]:
    """The import's points with their patterns, or a refusal naming what is missing."""
    f = check_read(folder, folder=True)
    if not (f / "points.csv").is_file():
        raise TacticsError(f"{f}: no points.csv (svimport writes it only when the export has a Points sheet)")
    shots, pts = read_csv(f / "shots.csv"), read_csv(f / "points.csv")
    for name, rows, need in (("shots.csv", shots, SV_SHOTS), ("points.csv", pts, SV_POINTS)):
        if rows:
            miss = [c for c in need if c not in rows[0]]
            if miss:
                raise TacticsError(f"{f / name}: lacks the column(s) {', '.join(miss)} (docs/frontier/SVIMPORT.md)")
    by_point: dict[str, list[dict[str, str]]] = defaultdict(list)
    for s in shots:
        by_point[str(s["point"])].append(s)
    out = []
    labels = {r.get("label", "") for r in shots + pts}
    mock = any("MOCK" in lab for lab in labels)
    cls = "IMPORTED (MOCK)" if mock else "IMPORTED"
    for i, p in enumerate(pts):
        if p["server"] not in ("player", "opponent") or p["winner"] not in ("player", "opponent"):
            raise TacticsError(f"{f / 'points.csv'}: point {p.get('point')!r} has no player or opponent server/winner")
        on_serve = p["server"] == "player"
        kinds = []
        if p.get("break_point"):
            kinds.append("break_point")
        if _truthy(p.get("deuce")):
            kinds.append("deuce")
        if p.get("set_point"):
            kinds.append("set_point")
        if str(p.get("score_before", "")).strip() == "30-30":
            kinds.append("thirty_all")
        rows = sorted(by_point.get(str(p["point"]), []), key=lambda s: _num(s.get("shot_in_point")) or 0)
        rows = [s for s in rows if s.get("stroke") != "feed"]
        feats: dict[str, tuple[str, str]] = {}
        why: dict[str, str] = {}
        serves = [s for s in rows if s.get("stroke") == "serve"]
        played = rows[len(serves) - 1:] if serves else rows
        feats["length"] = (length_band(len(played)), cls)
        fsi = p.get("first_serve_in", "")
        if on_serve and fsi != "":
            feats["serve_in"] = ("first" if _truthy(fsi) else "second", cls)
        first = serves[0] if serves else None
        if on_serve and first is not None and _truthy(fsi) and first.get("in_out") == "in":
            side = _num(first.get("landing_side_m"))
            if side is not None:
                feats["serve_place"] = (serve_zone(side), cls)
        mine = [k for k, s in enumerate(played) if k > 0 and s.get("hitter") == "player"]
        if not on_serve and len(played) >= 2 and played[1].get("hitter") == "player":
            rr = played[1]
            dep = _num(rr.get("landing_depth_m"))
            if rr.get("in_out") in ("out", "net"):
                feats["return_depth"] = ("missed", cls)
            elif dep is not None:
                feats["return_depth"] = (depth_band(dep), cls)
        if mine:
            s = played[mine[-1]]
            if s.get("in_out") in ("out", "net"):
                for fam in ("last_dir", "last_depth", "last_combo"):
                    feats[fam] = ("missed", cls)
            else:
                dep = _num(s.get("landing_depth_m"))
                dtext = str(s.get("direction", "")).lower()
                d = "cross" if "cross" in dtext else ("line" if "line" in dtext else
                                                      ("middle" if ("middle" in dtext or "cent" in dtext) else None))
                if dep is not None:
                    feats["last_depth"] = (depth_band(dep), cls)
                if d is not None:
                    feats["last_dir"] = (d, cls)
                    if dep is not None:
                        feats["last_combo"] = (f"{d} {depth_band(dep)}", cls)
                if d is None:
                    why["last_dir"] = "the export's direction is not cross, line or middle"
        bp, sp = p.get("break_point", ""), p.get("set_point", "")
        out.append({"i": i, "won": p["winner"] == "player", "on_serve": on_serve, "pressure": bool(kinds),
                    "pressure_kinds": kinds, "break_point": bp, "set_point": sp, "deuce": "deuce" in kinds,
                    "thirty_all": "thirty_all" in kinds, "features": feats, "why": why})
    return {"mock": mock, "label": cls, "points": out, "n_shots": len(shots)}


__all__ = ["BOX_W_M", "DEPTH_DEEP_M", "DEPTH_MID_M", "FAMILIES", "LENGTH_BANDS", "MIDDLE_M", "NET_Y_M", "WORDS",
           "depth_band", "direction", "from_rallytrack", "joint_class", "length_band", "read_rallytrack",
           "read_svimport", "row_class", "rt_features", "say", "serve_zone"]
