"""Swings from match footage: both players, shot labels, replays removed.

Each player slot from pose2.py goes through the same swing analysis as a solo
clip (swings.py), with the racket hand of whoever hits:
- hand R or L in clips.json: both players play with that hand.
- hand R+L: a right-hander against a left-hander. A slot is not a player (it
  follows whoever its tracker holds), so each swing takes the hand of the player
  wearing that shirt (players.py: hand_at). Swings whose shirt colour is unclear,
  or found before you said which colour is the left-hander, get no stroke and stay
  out of the template.
- hand auto: taken as two right-handers, and the clip's note says so.
Then every swing gets its floor position at contact (court.py), the rally gives
each one a shot label (rally.py), and replays are dropped.
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from proshape import dupes
from proshape.court import Court, floor_position
from proshape.pose2 import SLOTS, slot_raw
from proshape.rally import DRIVE, drop_replays, label_rally, mark_hits, player_floors
from proshape.shots import use_call as use_shot_model
from proshape.swings import analyse

MIXED = "R+L"
SAME_SWING_S = 0.3   # swings from both wrists closer than this are one swing


def _slot_swings(r: dict, sens: dict, slot: int, clip_id: str, fps_unique: float | None, hand: str,
                 hand_at: Callable[[int, int], str | None] | None, model: dict | None) -> tuple[list[dict], str]:
    kw = dict(slowdown=1.0, fps_unique=fps_unique, clip_id=f"{clip_id}-p{slot + 1}", view="behind", model=model)
    if hand != MIXED:
        res = analyse(r, sens, hand=hand, **kw)
        return res["swings"], res.get("note", "")
    found = {h: analyse(r, sens, hand=h, **kw) for h in ("R", "L")}
    kept = []
    for h, res in found.items():
        for s in res["swings"]:
            who = hand_at(slot, int(s["peak_frame"])) if hand_at else None
            if who == h:
                s["hand_from"] = "shirt colour"
                kept.append(s)
            elif who is None and h == "R":
                s.update(shot="unknown", p_forehand=None, shot_from="none", hand_from="unknown",
                         shot_why="player not identified", ok=False)
                s["reasons"] = list(s.get("reasons") or []) + [
                    "mixed-hand match: player not identified (say which shirt is the left-hander on the label page)"]
                kept.append(s)
    kept.sort(key=lambda s: s["peak_frame"])
    gap = max(1, int(SAME_SWING_S * float(r["fps"])))
    out: list[dict] = []
    for s in kept:
        if out and s["peak_frame"] - out[-1]["peak_frame"] < gap:
            continue
        out.append(s)
    for k, s in enumerate(out):
        s["id"] = f"{clip_id}-p{slot + 1}-s{k + 1}"
    return out, found["R"].get("note", "")


def analyse_match(raw2: dict, sens: dict, court: Court, clip_id: str = "match",
                  fps_unique: float | None = None, hand: str = "R",
                  hand_at: Callable[[int, int], str | None] | None = None, model: dict | None = None,
                  dedupe: bool = False) -> dict:
    """hand: R, L, R+L or auto (clips.json). hand_at(slot, frame) -> "R", "L" or None says whose swing it is in an
    R+L match. model: a trained stroke classifier (strokes.load_model), else the side rule decides. dedupe: mark a
    follow-through found as its own swing (dupes.py, off until measured)."""
    notes = []
    if hand == "auto":
        hand = "R"
        notes.append("both players taken as right-handed: set hand in clips.json")
    swings = []
    for slot in range(SLOTS):
        found, note = _slot_swings(slot_raw(raw2, slot), sens, slot, clip_id, fps_unique, hand, hand_at, model)
        for s in found:
            s["slot"] = slot
            s["floor"] = floor_position(court, raw2["img"][s["peak_frame"], slot])
            swings.append(s)
        if note:
            notes.append(note)
    if dedupe:   # before who hit it: a follow-through found again is no hit and must not outvote one (dupes.py)
        dupes.mark(swings, chain=True)
    mark_hits([s for s in swings if not s.get("dup_of")], player_floors(court, raw2["img"]), np.asarray(raw2["t"]))
    swings = label_rally(swings, np.asarray(raw2["t"]), raw2.get("main"), raw2.get("cut"))
    replays = drop_replays(swings)
    fps = float(raw2["fps"])
    main = np.asarray(raw2.get("main", np.ones(len(raw2["t"]), bool)))
    return {"clip": clip_id, "fps_file": fps, "fps_unique": fps_unique or fps, "slowdown": 1.0,
            "slowdown_guessed": False, "note": "; ".join(notes), "swings": swings, "hand": hand,
            "main_view_share": float(main.mean()) if len(main) else 0.0, "replays_dropped": replays}


def set_intent(swing: dict, shots: str) -> None:
    """The shot the pro played, and how we know it."""
    if shots == "straight-drive":
        swing["intent"], swing["intent_from"] = DRIVE, "clip list"
    elif shots == "mixed" and "outcome" in swing:
        swing["intent"], swing["intent_from"] = swing["outcome"]["label"], "next ball"
    else:
        swing["intent"], swing["intent_from"] = "unknown", "not labelled"
    use_shot_model(swing)   # the shot model's straight-drive call, where the shot is unknown (inert until trained)


def wanted(swing: dict, intent: str = DRIVE) -> tuple[bool, str]:
    """Does this swing belong in the template? intent "any" keeps every forehand (the old
    behaviour, for comparison only)."""
    if not swing.get("ok"):
        return False, ""
    if swing.get("real_shot") is False:
        return False, f"not a real shot: {swing.get('not_real_why', '')}"
    if swing.get("dup_of"):   # only set by --dedupe (dupes.py)
        return False, f"stroke found twice: {swing.get('dup_why', '')}"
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
