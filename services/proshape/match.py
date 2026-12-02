"""Swings from match footage: both players, shot labels, replays removed.

Each player slot from pose2.py goes through the same swing analysis as a solo
clip (swings.py). Then every swing gets its floor position at contact (court.py),
the rally gives each one a shot label (rally.py), and replays are dropped.
"""

from __future__ import annotations

import numpy as np

from proshape.court import Court, floor_position
from proshape.pose2 import SLOTS, slot_raw
from proshape.rally import DRIVE, drop_replays, label_rally
from proshape.swings import analyse


def analyse_match(raw2: dict, sens: dict, court: Court, clip_id: str = "match",
                  fps_unique: float | None = None) -> dict:
    swings, notes = [], []
    for slot in range(SLOTS):
        res = analyse(slot_raw(raw2, slot), sens, hand="auto", slowdown=1.0, fps_unique=fps_unique,
                      clip_id=f"{clip_id}-p{slot + 1}")
        for s in res["swings"]:
            s["slot"] = slot
            s["floor"] = floor_position(court, raw2["img"][s["peak_frame"], slot])
            swings.append(s)
        if res.get("note"):
            notes.append(res["note"])
    swings = label_rally(swings, np.asarray(raw2["t"]), raw2.get("main"), raw2.get("cut"))
    replays = drop_replays(swings)
    fps = float(raw2["fps"])
    main = np.asarray(raw2.get("main", np.ones(len(raw2["t"]), bool)))
    return {"clip": clip_id, "fps_file": fps, "fps_unique": fps_unique or fps, "slowdown": 1.0,
            "slowdown_guessed": False, "note": "; ".join(notes), "swings": swings,
            "main_view_share": float(main.mean()) if len(main) else 0.0, "replays_dropped": replays}


def set_intent(swing: dict, shots: str) -> None:
    """The shot the pro played, and how we know it."""
    if shots == "straight-drive":
        swing["intent"], swing["intent_from"] = DRIVE, "clip list"
    elif shots == "mixed" and "outcome" in swing:
        swing["intent"], swing["intent_from"] = swing["outcome"]["label"], "next ball"
    else:
        swing["intent"], swing["intent_from"] = "unknown", "not labelled"


def wanted(swing: dict, intent: str = DRIVE) -> tuple[bool, str]:
    """Does this swing belong in the template? intent "any" keeps every forehand (the old
    behaviour, for comparison only)."""
    if not swing.get("ok"):
        return False, ""
    if swing.get("shot") != "forehand":
        return False, f"{swing.get('shot')}, not a forehand"
    if intent == "any":
        return True, ""
    if swing.get("intent") != intent:
        return False, f"shot played: {swing.get('intent', 'unknown')}"
    zone = (swing.get("outcome") or {}).get("zone")
    if swing.get("intent_from") == "next ball" and zone != "back":
        return False, "hit from in front of the short line"
    return True, ""
