"""The label page's marks: one delivery record checked, and the append-only click log replayed. Owner: aryan.

The shape is serve's (services/serve/marks.py), copied with credit and changed for deliveries. The log (jsonl, one
record per line) holds:

    {"kind": "meta", "clip": ..., "fps": 240.0, "size": [1920, 1080], "n_frames": N, "session": ...,
     "blocks": ["good-length", ...], "label": "MEASURED" or "MOCK"}
    {"kind": "pitch", "name": "bat_pop_left", "xy": [u, v] or null, "frame": i}     null = could not see it
    {"kind": "pitch_undo"}                                                          takes back the last pitch record
    {"kind": "delivery", "id": "d001", "block": "good-length", "result": "pitched", "full_toss" or "not_seen",
     "pitch": {"frame": i, "xy": [u, v]} or null, "pace_kph": 121.0 or null, "note": ""}
    {"kind": "delete", "id": "d001"}

A delivery that pitched has its pitching point: the pixel where the ball meets the pitch. A full toss (it reached
the batter without pitching) or one not seen has none, so it is never judged in or out. pace_kph is a radar reading
typed in for that delivery (optional). A later delivery record with the same id replaces the earlier one; nothing is
rewritten in place. A record that does not check out is skipped and counted in "skipped".
"""

from __future__ import annotations

import math
from typing import Any

from bowltarget import pitch as pt
from bowltarget.io import BowlError

RESULTS = ("pitched", "full_toss", "not_seen")
RESULT_WORDS = {"pitched": "pitched", "full_toss": "a full toss (did not pitch)", "not_seen": "not seen"}
PACE_KPH = (40.0, 170.0)  # a radar reading outside this is a typing slip
NAME_MAX = 24
MOCK, MEASURED = "MOCK", "MEASURED"


def _frame(v: Any, n_frames: int | None, what: str) -> int:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or int(v) != v:
        raise BowlError(f"{what} must be a whole frame number, not {v!r}")
    i = int(v)
    if i < 0 or (n_frames is not None and i >= n_frames):
        raise BowlError(f"{what} {i} is outside the clip (0 to {(n_frames or 1) - 1})")
    return i


def xy(v: Any, size: list[int] | None, what: str) -> list[float]:
    if not isinstance(v, (list, tuple)) or len(v) != 2:
        raise BowlError(f"{what} must be a pixel [x, y], not {v!r}")
    try:
        u, w = float(v[0]), float(v[1])
    except (TypeError, ValueError) as exc:
        raise BowlError(f"{what} must be a pixel [x, y], not {v!r}") from exc
    if not (math.isfinite(u) and math.isfinite(w)):
        raise BowlError(f"{what} must be a finite pixel, not {v!r}")
    if size is not None and not (0 <= u <= size[0] and 0 <= w <= size[1]):
        raise BowlError(f"{what} {u:.0f}, {w:.0f} is outside the {size[0]}x{size[1]} frame")
    return [u, w]


def block_name(v: Any) -> str:
    b = str(v or "").strip()
    if not b or len(b) > NAME_MAX or any(c in b for c in "\n\r\t\"\\/"):
        raise BowlError(f"block {b!r} must be 1 to {NAME_MAX} plain characters (the name under bowling: targets:)")
    return b


def check_points(points: Any, size: list[int] | None = None) -> dict[str, list[float] | None]:
    """Named pitch clicks {name: [x, y] or null}, checked."""
    if not isinstance(points, dict):
        raise BowlError("the pitch points must be {name: [x, y] or null} (names as in bowltarget/pitch.py)")
    out: dict[str, list[float] | None] = {}
    for name, p in points.items():
        if name not in pt.POINTS:
            raise BowlError(f"unknown pitch point {name!r}: use the names in bowltarget/pitch.py POINTS")
        out[name] = None if p is None else xy(p, size, f"pitch point {name}")
    return out


def check_delivery(rec: dict[str, Any], meta: dict[str, Any]) -> dict[str, Any]:
    """One delivery record, checked and tidied; raises BowlError with what to fix."""
    did = str(rec.get("id") or "").strip()
    if not did or len(did) > 40 or any(c in did for c in "/\\\n\""):
        raise BowlError(f"delivery id {did!r} must be a short name such as d001")
    result = rec.get("result")
    if result not in RESULTS:
        raise BowlError(f"delivery {did}: result must be pitched, full_toss or not_seen")
    p = rec.get("pitch")
    if p is not None:
        if not isinstance(p, dict):
            raise BowlError(f"delivery {did}: pitch must be {{\"frame\": i, \"xy\": [x, y]}} or null")
        p = {"frame": _frame(p.get("frame"), meta.get("n_frames"), f"delivery {did} pitch frame"),
             "xy": xy(p.get("xy"), meta.get("size"), f"delivery {did} pitch pixel")}
    if result == "pitched" and p is None:
        raise BowlError(f"delivery {did}: click where the ball pitched (or mark it a full toss or not seen)")
    if result != "pitched" and p is not None:
        raise BowlError(f"delivery {did}: a {RESULT_WORDS[result]} has no pitching point; clear the click")
    pace = rec.get("pace_kph")
    if pace in ("", None):
        pace = None
    else:
        try:
            pace = float(pace)
        except (TypeError, ValueError) as exc:
            raise BowlError(f"delivery {did}: the radar reading must be km/h, such as 118") from exc
        if not (math.isfinite(pace) and PACE_KPH[0] <= pace <= PACE_KPH[1]):
            raise BowlError(f"delivery {did}: a radar reading of {pace} km/h is outside {PACE_KPH[0]:.0f} to "
                            f"{PACE_KPH[1]:.0f}: check it")
    return {"id": did, "block": block_name(rec.get("block")), "result": result, "pitch": p, "pace_kph": pace,
            "note": str(rec.get("note") or "")[:300]}


def replay(records: list[dict[str, Any]]) -> dict[str, Any]:
    """The labels the log adds up to: meta, the pitch points, and the deliveries in the order first made."""
    meta: dict[str, Any] = {}
    marks: list[tuple[str, list[float] | None]] = []
    deliveries: dict[str, dict[str, Any]] = {}
    skipped = 0
    for r in records:
        kind = r.get("kind")
        if kind == "meta" and not meta:
            meta = {k: v for k, v in r.items() if k not in ("kind", "at")}
        elif kind == "pitch" and r.get("name") in pt.POINTS:
            try:
                p = None if r.get("xy") is None else xy(r["xy"], None, "pitch point")
            except BowlError:
                skipped += 1
                continue
            marks.append((r["name"], p))
        elif kind == "pitch_undo" and marks:
            marks.pop()
        elif kind == "delivery":
            try:
                d = check_delivery(r, meta)
            except BowlError:
                skipped += 1
                continue
            deliveries[d["id"]] = d
        elif kind == "delete":
            deliveries.pop(str(r.get("id")), None)
    return {"meta": meta, "pitch_points": dict(marks), "deliveries": list(deliveries.values()), "skipped": skipped}


def from_snapshot(data: Any) -> dict[str, Any]:
    """A labels snapshot (json) checked the same way as the log."""
    if (not isinstance(data, dict) or not isinstance(data.get("deliveries"), list)
            or not isinstance(data.get("meta"), dict)):
        raise BowlError("a labels file needs meta and deliveries: give the label page's log (.jsonl) or a snapshot")
    meta = data["meta"]
    out = {"meta": meta, "pitch_points": check_points(data.get("pitch_points") or {}),
           "deliveries": [check_delivery(d, meta) for d in data["deliveries"] if isinstance(d, dict)], "skipped": 0}
    ids = [d["id"] for d in out["deliveries"]]
    if len(set(ids)) != len(ids):
        raise BowlError("two deliveries share an id in the labels file: give each its own id")
    return out


def check_meta(meta: dict[str, Any]) -> dict[str, Any]:
    """The labels' meta with the fields the table needs; raises with what is missing."""
    if not meta:
        raise BowlError("the labels have no meta line (clip, fps, frame size): label with python -m bowltarget label, "
                        "which writes it first")
    try:
        fps = float(meta["fps"])
        size = [int(meta["size"][0]), int(meta["size"][1])]
    except (KeyError, TypeError, ValueError, IndexError) as exc:
        raise BowlError("the labels have no clip fps and frame size: label with python -m bowltarget label") from exc
    if not (fps > 0 and size[0] > 0 and size[1] > 0):
        raise BowlError("the labels' fps and frame size must be positive")
    return dict(meta, fps=fps, size=size)


def load(path: Any) -> dict[str, Any]:
    """Labels from the click log (.jsonl) or a snapshot (.json)."""
    from pathlib import Path

    from bowltarget import io

    p = Path(path)
    if p.suffix.lower() == ".jsonl":
        return replay(io.read_log(p))
    return from_snapshot(io.read_json(p))


__all__ = ["RESULTS", "RESULT_WORDS", "block_name", "check_delivery", "check_meta", "check_points", "from_snapshot",
           "load", "replay", "xy"]
