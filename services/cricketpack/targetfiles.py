"""The bowling target practice report's output files, read as files (its package keeps importers out). Owner: aryan.

The shapes are copied from that report's as_json and its delivery table (with credit; tests/test_isolation.py checks
its source still writes the keys read here):

    target_practice.json   kind bowl_target_practice, mock, label, blocks[] with block and tally (in, miss, unsure,
                           no_pitch, judged, ways), and the zone as target (length_from_m and so on)
    deliveries.json        kind bowl_deliveries, label, column_labels, rows[] with delivery_id, block and columns

The hit rate is in / judged: too close to call is judged and never counted in (that report's rule). Body measures in
the delivery table are mapped to the bowling pack only where the words agree (MAPPED); the rest are listed, unused.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from cricketpack.io import CricketError, read_json

MAPPED = {"release_height_m": ("release_height", 1.0), "front_knee_deg": ("front_knee_ffc_release", 1.0),
          "pace_kph": ("release_speed", 1 / 3.6)}


def target_practice(path: str | Path) -> dict[str, Any]:
    """Per block: name, in, judged, unsure, ways; and the file's label."""
    d = read_json(path)
    if not isinstance(d, dict) or d.get("kind") != "bowl_target_practice":
        raise CricketError(f"{path}: not a target_practice.json (kind bowl_target_practice)")
    blocks = []
    for b in d.get("blocks") or []:
        t = b.get("tally")
        if not isinstance(t, dict) or "in" not in t or "judged" not in t:
            continue
        blocks.append({"block": str(b.get("block")), "in": int(t["in"]), "judged": int(t["judged"]),
                       "unsure": int(t.get("unsure", 0)), "no_pitch": int(t.get("no_pitch", 0)),
                       "ways": {str(k): int(v) for k, v in (t.get("ways") or {}).items()},
                       "target": b.get("target") or {}})
    label = "MOCK" if d.get("mock") or d.get("label") == "MOCK" else "MEASURED"
    return {"path": str(path), "label": label, "session": d.get("session"), "blocks": blocks}


def delivery_measures(path: str | Path) -> dict[str, Any]:
    """Pack measure values per delivery id from a deliveries.json, with each column's label."""
    d = read_json(path)
    if not isinstance(d, dict) or d.get("kind") != "bowl_deliveries":
        raise CricketError(f"{path}: not a deliveries.json (kind bowl_deliveries)")
    labels = d.get("column_labels") or {}
    rows: dict[str, dict[str, tuple[float, str]]] = {}
    for r in d.get("rows") or []:
        got = {}
        for col, (mid, factor) in MAPPED.items():
            v = r.get(col)
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                lab = "MOCK" if labels.get(col) == "MOCK" or d.get("label") == "MOCK" else "MEASURED"
                got[mid] = (float(v) * factor, lab)
        rows[str(r.get("delivery_id"))] = got
    cols = list(d.get("columns") or [])
    skip = {"delivery_id", "block", "result", "frame", "t_s", "pitch_x_m", "pitch_y_m", "length_m", "off_m", "sd_x_m",
            "sd_y_m", "batter"}
    return {"rows": rows, "unused": [c for c in cols if c not in MAPPED and c not in skip]}


__all__ = ["MAPPED", "delivery_measures", "target_practice"]
