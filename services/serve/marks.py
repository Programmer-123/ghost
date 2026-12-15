"""The label page's marks: one serve record checked, and the append-only click log replayed into labels. Owner: aryan.

The log (jsonl, one record per line) holds:

    {"kind": "meta", "clip": ..., "fps": 59.94, "size": [3840, 2160], "n_frames": N, "session": ..., "side": "deuce",
     "hand": "right", "label": "MEASURED" or "MOCK"}
    {"kind": "court", "name": "far_service_T", "xy": [u, v] or null, "frame": i}   null = could not see it
    {"kind": "court_undo"}                                                       takes back the last court record
    {"kind": "serve", "id": "s001", "bounce": {"frame": i, "xy": [u, v]} or null, "contact_frame": i or null,
     "apex": {"frame": i, "xy": [u, v]} or null, "target": "wide", "T", "body" or null, "type": "first", "second" or
     "flat",
     "call": "in", "out" or "net", "damp": false, "note": ""}
    {"kind": "delete", "id": "s001"}

A later serve record with the same id replaces the earlier one, so nothing is ever rewritten in place. Pixels are
in the clip's full frame (x right, y down), frames count from 0. A record that does not check out (a hand-edited
line, say) is skipped and counted in the labels' "skipped".
"""

from __future__ import annotations

import math
from typing import Any

from serve import court as ct
from serve.errors import BadInputError

SERVE_KEYS = ("id", "bounce", "contact_frame", "apex", "target", "type", "call", "damp", "note")


def _frame(v: Any, n_frames: int | None, what: str) -> int:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or int(v) != v:
        raise BadInputError(f"{what} must be a whole frame number, not {v!r}")
    i = int(v)
    if i < 0 or (n_frames is not None and i >= n_frames):
        raise BadInputError(f"{what} {i} is outside the clip (0 to {(n_frames or 1) - 1})")
    return i


def _xy(v: Any, size: list[int] | None, what: str) -> list[float]:
    if not isinstance(v, (list, tuple)) or len(v) != 2:
        raise BadInputError(f"{what} must be a pixel [x, y], not {v!r}")
    try:
        u, w = float(v[0]), float(v[1])
    except (TypeError, ValueError) as exc:
        raise BadInputError(f"{what} must be a pixel [x, y], not {v!r}") from exc
    if not (math.isfinite(u) and math.isfinite(w)):
        raise BadInputError(f"{what} must be a finite pixel, not {v!r}")
    if size is not None and not (0 <= u <= size[0] and 0 <= w <= size[1]):
        raise BadInputError(f"{what} {u:.0f}, {w:.0f} is outside the {size[0]}x{size[1]} frame")
    return [u, w]


def check_points(points: Any, size: list[int] | None = None) -> dict[str, list[float] | None]:
    """Named court clicks {name: [x, y] or null}, checked: a dict, known names, each a pixel or null."""
    if not isinstance(points, dict):
        raise BadInputError("the court points must be {name: [x, y] or null} (names as in serve/court.py), not "
                            f"{type(points).__name__}")
    out: dict[str, list[float] | None] = {}
    for name, xy in points.items():
        if name not in ct.POINTS:
            raise BadInputError(f"unknown court point {name!r}: use the names in serve/court.py POINTS")
        out[name] = None if xy is None else _xy(xy, size, f"court point {name}")
    return out


def _point(v: Any, meta: dict[str, Any], what: str) -> dict[str, Any] | None:
    if v is None:
        return None
    if not isinstance(v, dict):
        raise BadInputError(f"{what} must be {{\"frame\": i, \"xy\": [x, y]}} or null")
    return {"frame": _frame(v.get("frame"), meta.get("n_frames"), f"{what} frame"),
            "xy": _xy(v.get("xy"), meta.get("size"), f"{what} pixel")}


def check_serve(rec: dict[str, Any], meta: dict[str, Any]) -> dict[str, Any]:
    """One serve record, checked and tidied; raises BadInputError with what to fix."""
    sid = str(rec.get("id") or "").strip()
    if not sid or len(sid) > 40 or any(c in sid for c in "/\\\n\""):
        raise BadInputError(f"serve id {sid!r} must be a short name such as s001")
    if rec.get("type") not in ct.SERVE_TYPES:
        raise BadInputError(f"serve {sid}: type must be one of {', '.join(ct.SERVE_TYPES)} (keys 1, 2, 3)")
    if rec.get("call") not in ct.CALLS:
        raise BadInputError(f"serve {sid}: call must be in, out or net (keys i, o, n)")
    target = rec.get("target")
    if target not in (None, "") and target not in ct.TARGETS:
        raise BadInputError(f"serve {sid}: target must be wide, T or body (keys w, t, y), or empty")
    bounce = _point(rec.get("bounce"), meta, f"serve {sid} bounce")
    if bounce is None and rec.get("call") != "net":
        raise BadInputError(f"serve {sid}: click the first bounce (or call it net)")
    cf = rec.get("contact_frame")
    contact = None if cf is None else _frame(cf, meta.get("n_frames"), f"serve {sid} contact frame")
    apex = _point(rec.get("apex"), meta, f"serve {sid} toss apex")
    if bounce is not None and contact is not None and contact >= bounce["frame"]:
        raise BadInputError(f"serve {sid}: the contact frame must come before the bounce frame")
    return {"id": sid, "bounce": bounce, "contact_frame": contact, "apex": apex, "target": target or None,
            "type": rec["type"], "call": rec["call"], "damp": bool(rec.get("damp", False)),
            "note": str(rec.get("note") or "")[:300]}


def replay(records: list[dict[str, Any]]) -> dict[str, Any]:
    """The labels the log adds up to: meta, the court points, and the serves in the order first made."""
    meta: dict[str, Any] = {}
    court: list[tuple[str, list[float] | None]] = []
    serves: dict[str, dict[str, Any]] = {}
    skipped = 0
    for r in records:
        kind = r.get("kind")
        if kind == "meta" and not meta:
            meta = {k: v for k, v in r.items() if k not in ("kind", "at")}
        elif kind == "court" and r.get("name") in ct.POINTS:
            try:
                xy = None if r.get("xy") is None else _xy(r["xy"], None, "court point")
            except BadInputError:
                skipped += 1
                continue
            court.append((r["name"], xy))
        elif kind == "court_undo" and court:
            court.pop()
        elif kind == "serve":
            try:
                s = check_serve(r, meta)
            except BadInputError:
                skipped += 1
                continue
            serves[s["id"]] = s
        elif kind == "delete":
            serves.pop(str(r.get("id")), None)
    return {"meta": meta, "court_points": dict(court), "serves": list(serves.values()), "skipped": skipped}


def from_snapshot(data: dict[str, Any]) -> dict[str, Any]:
    """A labels snapshot (json) checked the same way as the log."""
    if (not isinstance(data, dict) or not isinstance(data.get("serves"), list)
            or not isinstance(data.get("meta"), dict)):
        raise BadInputError("a labels file needs meta and serves: give the label page's log (.jsonl) or a snapshot "
                            "it saved (.json)")
    meta = data["meta"]
    bad = [s for s in data["serves"] if not isinstance(s, dict)]
    if bad:
        raise BadInputError(f"each serve in the labels file must be a record, not {bad[0]!r}")
    out = {"meta": meta, "court_points": check_points(data.get("court_points") or {}),
           "serves": [check_serve(s, meta) for s in data["serves"]], "skipped": 0}
    ids = [s["id"] for s in out["serves"]]
    if len(set(ids)) != len(ids):
        raise BadInputError("two serves share an id in the labels file: give each serve its own id")
    return out


def check_meta(meta: dict[str, Any]) -> dict[str, Any]:
    """The labels' meta with the fields the table needs; raises with what is missing."""
    if not meta:
        raise BadInputError("the labels have no meta line (clip, fps, frame size): label with python -m serve label "
                            "--clip <clip>, which writes it first")
    try:
        fps = float(meta["fps"])
        size = [int(meta["size"][0]), int(meta["size"][1])]
    except (KeyError, TypeError, ValueError, IndexError) as exc:
        raise BadInputError("the labels have no clip fps and frame size: label with python -m serve label --clip "
                            "<clip>, which records them") from exc
    if not (fps > 0 and size[0] > 0 and size[1] > 0):
        raise BadInputError("the labels' fps and frame size must be positive")
    side = ct.check_side(meta.get("side", "deuce"))
    hand = meta.get("hand", "right")
    if hand not in ("right", "left"):
        raise BadInputError("hand must be right or left")
    return dict(meta, fps=fps, size=size, side=side, hand=hand)
