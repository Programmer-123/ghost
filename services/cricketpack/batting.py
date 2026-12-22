"""The batting report: feed matching, shot selection by delivery zone, and what good outcomes did differently.
Owner: aryan.

Feed matching. Deliveries are compared only with deliveries from a matching feed: the same feed type (bowler,
sidearm, machine, throw-down, drop feed) and ball, and for a typed speed within FEED_SPEED_TOL_KPH (ASSUMED). Each
group of matching blocks is reported on its own; nothing is pooled across feeds, and a retest must match the feed
(match() says why two feeds do not).

Shot selection. Each delivery's zone is its length band and line band: from length_m and line_m with the ASSUMED
edges below (written before any session, close to the target practice presets), or a band typed for a machine
setting (ASSUMED). Per band and shot: deliveries, runs, how many scored (1 run or more), how many were safe (no
false shot, not out) and how many were good (safe and scored). The best shot in a band is named only when the shot
gate (gate.py) passes on the good outcome against the next shot; otherwise the table only describes.

Good outcomes. Within one feed group and one shot, each measure the kit covers is compared between the good
outcomes and the rest. A gap is called only when it passes the shot gate; otherwise the page says how many
deliveries each group would need. A called gap is a lead to try, not a proven cause.
"""

from __future__ import annotations

import math
from typing import Any

from strike.kernel.kit import NOT_MEASURED, readings
from strike.kernel.pack_v2 import PackV2

from cricketpack import gate

LENGTHS: tuple[tuple[str, float, float], ...] = (("yorker", 0.0, 2.0), ("full", 2.0, 5.0), ("good", 5.0, 8.0),
                                                ("short", 8.0, 20.12))  # ASSUMED: m from the batter's stumps
LINES: tuple[tuple[str, float, float], ...] = (("leg", -math.inf, -0.11), ("stumps", -0.11, 0.11),
                                              ("off", 0.11, 0.40), ("wide", 0.40, math.inf))  # ASSUMED: m to off
FEED_SPEED_TOL_KPH = 5.0  # ASSUMED: two typed feed speeds this close count as the same feed
MIN_SHOT = 2 * gate.MIN_PER_GROUP  # a shot needs this many deliveries in a feed group before groups are compared
COMPARED = ("stride_to_pitch", "head_offset", "early_commit", "bat_speed_impact", "impact_location")


def band(value: float | None, bands: tuple[tuple[str, float, float], ...]) -> str | None:
    if value is None or not math.isfinite(value):
        return None
    for name, lo, hi in bands:
        if lo <= value < hi:
            return name
    return None


def zone(d: dict[str, Any]) -> tuple[str | None, str | None, str]:
    """(length band, line band, how): measured from the bounce point, or typed (ASSUMED)."""
    z = d.get("zone") or {}
    if "length_m" in z or "line_m" in z:
        return band(z.get("length_m"), LENGTHS), band(z.get("line_m"), LINES), "bounce point"
    names_l, names_w = {b[0] for b in LENGTHS}, {b[0] for b in LINES}
    ln, lw = z.get("length_band"), z.get("line_band")
    return (ln if ln in names_l else None), (lw if lw in names_w else None), "typed setting"


def match(a: dict[str, Any], b: dict[str, Any]) -> tuple[bool, str]:
    """Do two feeds match (module doc)? (yes or no, and why not)."""
    if a.get("type") != b.get("type"):
        return False, f"the feed type differs ({a.get('type')} against {b.get('type')})"
    if a.get("ball") != b.get("ball"):
        return False, f"the ball differs ({a.get('ball')} against {b.get('ball')})"
    sa, sb = a.get("speed_kph"), b.get("speed_kph")
    if (sa is None) != (sb is None):
        return False, "one feed has a typed speed and the other has none"
    if sa is not None and abs(float(sa) - float(sb)) > FEED_SPEED_TOL_KPH:
        return False, "the typed feed speeds differ by more than the tolerance"
    return True, ""


def feed_groups(s: dict[str, Any]) -> list[dict[str, Any]]:
    """Blocks gathered into groups of matching feeds, in session order."""
    groups: list[dict[str, Any]] = []
    blocks = list(dict.fromkeys(d["block"] for d in s["deliveries"]))
    for blk in blocks:
        feed = next(d.get("feed") or {} for d in s["deliveries"] if d["block"] == blk)
        for g in groups:
            if match(g["feed"], feed)[0]:
                g["blocks"].append(blk)
                break
        else:
            groups.append({"feed": feed, "blocks": [blk]})
    for g in groups:
        g["deliveries"] = [d for d in s["deliveries"] if d["block"] in g["blocks"]]
    return groups


def outcome(d: dict[str, Any]) -> dict[str, bool | int]:
    runs = int(d.get("runs") or 0)
    safe = not d.get("false_shot") and not d.get("dismissed")
    return {"runs": runs, "scored": runs >= 1, "safe": bool(safe), "good": bool(safe and runs >= 1)}


def _cell() -> dict[str, int]:
    return {"n": 0, "runs": 0, "scored": 0, "safe": 0, "good": 0}


def selection(dels: list[dict[str, Any]], shots: tuple[str, ...]) -> dict[str, Any]:
    """Per length band and per line band: each shot's counts, and the best shot when the gate calls it."""
    out: dict[str, Any] = {}
    for axis, bands, i in (("length", LENGTHS, 0), ("line", LINES, 1)):
        rows = []
        for name, lo, hi in bands:
            in_band = [d for d in dels if zone(d)[i] == name]
            cells = {}
            for sh in shots:
                c = _cell()
                for d in in_band:
                    if d.get("shot") == sh:
                        o = outcome(d)
                        c["n"] += 1
                        c["runs"] += int(o["runs"])
                        c["scored"] += int(o["scored"])
                        c["safe"] += int(o["safe"])
                        c["good"] += int(o["good"])
                if c["n"]:
                    cells[sh] = c
            rows.append({"band": name, "lo": lo, "hi": hi, "n": len(in_band), "cells": cells,
                         "best": best(in_band, cells)})
        out[axis] = rows
    return out


def best(in_band: list[dict[str, Any]], cells: dict[str, dict[str, int]]) -> dict[str, Any] | None:
    """The shot with the highest good share against the next one, through the shot gate."""
    if len(cells) < 2:
        return None
    order = sorted(cells, key=lambda sh: (cells[sh]["good"] / cells[sh]["n"], cells[sh]["runs"] / cells[sh]["n"]),
                   reverse=True)
    top, nxt = order[0], order[1]
    a = [float(outcome(d)["good"]) for d in in_band if d.get("shot") == top]
    b = [float(outcome(d)["good"]) for d in in_band if d.get("shot") == nxt]
    cmp = gate.compare(a, b)
    return {"top": top, "next": nxt, **cmp}


def differently(dels: list[dict[str, Any]], p: PackV2, kit: list[str], label: str) -> list[dict[str, Any]]:
    """Per shot with enough deliveries: each compared measure, good outcomes against the rest."""
    measures = [m for m in p.measures if m.id in COMPARED]
    out = []
    for sh in dict.fromkeys(d.get("shot") for d in dels):
        mine = [d for d in dels if d.get("shot") == sh]
        if len(mine) < MIN_SHOT:
            out.append({"shot": sh, "n": len(mine), "enough": False, "measures": []})
            continue
        rows = []
        for m in measures:
            good, other, why = [], [], ""
            for d in mine:
                r = readings([m], kit, {k: (v, label) for k, v in (d.get("measures") or {}).items()})[0]
                if r.label == NOT_MEASURED:
                    why = why or r.reason
                    continue
                (good if outcome(d)["good"] else other).append(r.value)
            if not good and not other:
                rows.append({"id": m.id, "unit": m.unit, "measured": False, "why": why})
                continue
            rows.append({"id": m.id, "unit": m.unit, "measured": True, **gate.compare(good, other)})
        out.append({"shot": sh, "n": len(mine), "enough": True, "measures": rows})
    return out


def analyse(s: dict[str, Any], p: PackV2) -> dict[str, Any]:
    """Everything the batting page shows, before any number is formatted."""
    shots = next(x.choices for x in p.style_inputs if x.id == "shot")
    player = s.get("player") or {}
    groups = []
    for g in feed_groups(s):
        dels = g["deliveries"]
        outs = [outcome(d) for d in dels]
        groups.append({"feed": g["feed"], "blocks": g["blocks"], "n": len(dels),
                       "good": sum(o["good"] for o in outs), "safe": sum(o["safe"] for o in outs),
                       "runs": sum(int(o["runs"]) for o in outs), "selection": selection(dels, shots),
                       "differently": differently(dels, p, s["kit"], s["label"])})
    hard = any((d.get("feed") or {}).get("ball") == "hard" for d in s["deliveries"])
    not_measured = [{"id": r.id, "unit": r.unit, "why": r.reason}
                    for r in readings([m for m in p.measures if m.id in COMPARED], s["kit"], {})
                    if "kit" in r.reason]
    return {"sport": "batting", "pack": p.pack, "session": s.get("session", s["day"]), "day": s["day"],
            "mock": s["label"] == "MOCK", "label": s["label"], "player": player, "kit": s["kit"],
            "groups": groups, "hard_ball": hard, "under_18": isinstance(player.get("age"), int)
            and player["age"] < 18, "not_measured": not_measured,
            "level_focus": p.levels.get(player.get("level"), "")}


__all__ = ["COMPARED", "FEED_SPEED_TOL_KPH", "LENGTHS", "LINES", "MIN_SHOT", "analyse", "band", "best",
           "differently", "feed_groups", "match", "outcome", "selection", "zone"]
