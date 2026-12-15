"""What the report shows, before any number is formatted: style-picked rules, own-best targets, good against the
rest through the shot gate, kit tiers, the load count and, for badminton, watch-first timing and the shuttle's
predicted flight. Owner: aryan.

Style. The player's style inputs (tennis: grip, stance, spin; badminton: jump) pick which of the pack's rules apply
(strike.kernel.style). They never set a target: every target here is the player's own best.

Own best. A strike's outcome is how far short of the far line it landed (lower is better; out or into the net has
no value and is left out). A measure's own-best target is the median over the best quarter of strikes by outcome
(strike.kernel.style.own_best_target), and it has no value with fewer than three best strikes.

Good against the rest. A strike is good when it lands within GOOD_M of the line (ASSUMED, written before any
session). For each measure an applicable shared rule reads, the good strikes are compared with the rest through
the shot gate (gate.py); a gap is called only when it passes, and a called gap is a lead to try, not a cause.

Kit. Every measure goes through strike.kernel.kit: one the kit does not cover is NOT MEASURED, even when the file
holds a number for it.
"""

from __future__ import annotations

from datetime import date
from typing import Any

import numpy as np

from strike.kernel.kit import NOT_MEASURED, readings
from strike.kernel.ledger import LoadLedger
from strike.kernel.pack_v2 import PackV2
from strike.kernel.style import applicable_rules, applies, own_best_target

from packdemo import gate, packs, shuttle, timing

GOOD_M = {packs.TENNIS: 2.5, packs.BADMINTON: 1.0}  # ASSUMED: tennis a deep drive; badminton the back 1 m (research)
BEST_SHARE, BEST_LEAST = 0.25, 3  # own best: the best quarter, at least three strikes (strike.kernel.style)


def _values(s: dict[str, Any], p: PackV2, mid: str) -> tuple[list[float | None], str]:
    """One measure's value per strike, through the kit tiers: (values, why none when the kit lacks it)."""
    m = p.measure(mid)
    out, why = [], ""
    for st in s["strikes"]:
        r = readings([m], s["kit"], {k: (v, s["label"]) for k, v in (st.get("measures") or {}).items()})[0]
        if r.label == NOT_MEASURED:
            why = why or (r.reason if "kit" in r.reason else "")
            out.append(None)
        else:
            out.append(r.value)
    return out, why


def _median(v: list[float | None]) -> float | None:
    x = [a for a in v if a is not None]
    return float(np.median(x)) if x else None


def style_section(p: PackV2, style: dict[str, str]) -> list[dict[str, Any]]:
    """Every rule a style input can pick, and whether this player's style picks it."""
    return [{"id": r.id, "direction": r.direction, "when": {k: list(v) for k, v in r.when.items()},
             "applies": applies(r, style), "measures": list(r.measures)} for r in p.rules if r.when]


def own_best(s: dict[str, Any], p: PackV2, rules: tuple[Any, ...]) -> tuple[list[dict[str, Any]], list[str]]:
    outcome = packs.OUTCOME[p.pack]
    outs, _ = _values(s, p, outcome)
    labels = [s["label"]] * len(outs)
    good = [o is not None and o <= GOOD_M[p.pack] for o in outs]
    order: list[str] = []
    for r in rules:
        if r.kind == "shared":
            order += [x for x in r.measures if x not in order]
    rows = []
    for mid in order:
        m = p.measure(mid)
        vals, why = _values(s, p, mid)
        rule_ids = [r.id for r in rules if r.kind == "shared" and mid in r.measures]
        if all(v is None for v in vals):
            rows.append({"id": mid, "unit": m.unit, "rules": rule_ids, "measured": False,
                         "why": why or "no value in the session"})
            continue
        tgt = own_best_target(vals, outs, "lower", m.unit, labels, share=BEST_SHARE, least=BEST_LEAST)
        g = [v for v, ok in zip(vals, good) if ok and v is not None]
        rest = [v for v, ok in zip(vals, good) if not ok and v is not None]
        rows.append({"id": mid, "unit": m.unit, "rules": rule_ids, "measured": True, "confidence": m.confidence,
                     "n": sum(v is not None for v in vals), "median": _median(vals), "target": tgt.value,
                     "target_label": tgt.label, "target_source": tgt.source,
                     "values": [(v, o) for v, o in zip(vals, outs) if v is not None],
                     **gate.compare(g, rest)})
    return rows, [outcome]


def outcomes(s: dict[str, Any], p: PackV2) -> dict[str, Any]:
    outs, _ = _values(s, p, packs.OUTCOME[p.pack])
    landed = [o for o in outs if o is not None]
    return {"n": len(outs), "landed": len(landed), "good": sum(o <= GOOD_M[p.pack] for o in landed),
            "median": _median(outs)}


def not_measured(s: dict[str, Any], p: PackV2) -> list[dict[str, Any]]:
    """The measures the player's kit does not make, with what is missing (and whether the file held a number)."""
    out = []
    for r in readings(p.measures, s["kit"], {}):
        if "kit" in r.reason:
            in_file = sum((st.get("measures") or {}).get(r.id) is not None for st in s["strikes"])
            out.append({"id": r.id, "unit": r.unit, "why": r.reason, "in_file": in_file})
    return out


def load(s: dict[str, Any], p: PackV2) -> dict[str, Any]:
    """The load ledger's count for the session (the packs give no limit, so it only counts)."""
    led = LoadLedger(p.guards.load)
    day = date.fromisoformat(s["day"])
    sk = packs.SKILL[p.pack]
    for st in s["strikes"]:
        led.add(sk, day, session=str(s.get("session", "")))
    d = led.check(sk, day, session=str(s.get("session", "")))
    gates = [{"id": g.id, "unit": g.unit, "source": g.source, "note": g.note, "limits": len(g.limits)}
             for g in p.guards.load]
    return {"count": int(d.counts["session"].value or 0), "stop": d.stop, "reasons": list(d.reasons),
            "gates": gates}


def badminton_timing(s: dict[str, Any], p: PackV2) -> dict[str, Any]:
    timed = [timing.watch_first(st.get("contact") or {}, s["label"]) for st in s["strikes"]]
    out = timing.summary(timed)
    for mid in ("roll_rate_peak_time", "pronation_onset"):
        vals, why = _values(s, p, mid)
        ok = [v for v, t in zip(vals, timed) if v is not None and t.by == "watch"]
        out[mid] = {"median": _median(list(ok)), "n": len(ok), "why": why}
    return out


def flight(s: dict[str, Any], p: PackV2) -> dict[str, Any] | None:
    """Two predicted clears: from the session's median launch, and from the own-best launch (the best quarter by
    outcome). Both from the median contact height (contact height ratio times the typed reach)."""
    reach = (s.get("player") or {}).get("reach_m")
    sp, _ = _values(s, p, "launch_speed")
    ang, _ = _values(s, p, "launch_angle")
    hr, _ = _values(s, p, "contact_height_ratio")
    outs, _ = _values(s, p, packs.OUTCOME[p.pack])
    if reach is None or _median(sp) is None or _median(ang) is None or _median(hr) is None:
        return None
    labels = [s["label"]] * len(outs)
    height = float(_median(hr)) * float(reach)
    best_sp = own_best_target(sp, outs, "lower", "m/s", labels, BEST_SHARE, BEST_LEAST).value
    best_ang = own_best_target(ang, outs, "lower", "deg", labels, BEST_SHARE, BEST_LEAST).value
    kind = s["shuttle"]
    g = p.coefficient("gravity").pick()
    ball, rec = shuttle.shuttle_ball(p, kind)
    L = shuttle.aero_length(ball)
    yours = shuttle.clear(p, float(_median(sp)), float(_median(ang)), height, kind)
    best = shuttle.clear(p, float(best_sp), float(best_ang), height, kind) if best_sp and best_ang else None
    return {"kind": kind, "height": height, "reach": float(reach), "speed": _median(sp), "angle": _median(ang),
            "best_speed": best_sp, "best_angle": best_ang, "yours": yours, "best": best, "L": L,
            "g": g, "v_t": ball.terminal_speed(), "drag_cd": ball.drag_cd, "records": rec,
            "no_drag": shuttle.no_drag_range(float(_median(sp)), float(_median(ang)), height, float(g or 0)),
            "flip": p.coefficient("flip_time").pick(), "settle": shuttle.fit_from(p)}


def analyse(s: dict[str, Any], p: PackV2) -> dict[str, Any]:
    """Everything the page shows, before any number is formatted."""
    player = s.get("player") or {}
    style = dict(player.get("style") or {})
    rules = applicable_rules(p, style)
    rows, _ = own_best(s, p, rules)
    rep: dict[str, Any] = {
        "pack": p.pack, "sport": p.sport, "session": s.get("session", s["day"]), "day": s["day"],
        "mock": s["label"] == "MOCK", "label": s["label"], "player": player, "style": style, "kit": s["kit"],
        "n": len(s["strikes"]), "blocks": list(dict.fromkeys(st["block"] for st in s["strikes"])),
        "picked": style_section(p, style), "rules": [r.id for r in rules], "own_best": rows,
        "outcome": outcomes(s, p), "good_m": GOOD_M[p.pack], "not_measured": not_measured(s, p),
        "load": load(s, p), "level_focus": p.levels.get(str(player.get("level")), ""),
        "candidates": [{"id": r.id, "direction": r.direction, "tag": r.tag, "hypothesis": r.hypothesis}
                       for r in p.rules if r.kind == "candidate"],
        "faults": [{"id": f.id, "cue": f.cue, "status": f.cue_status, "showable": f.cue_showable}
                   for f in p.faults],
        "forbidden": len(p.guards.forbidden)}
    if p.sport == "badminton":
        rep["timing"] = badminton_timing(s, p)
        rep["flight"] = flight(s, p)
    return rep


__all__ = ["BEST_LEAST", "BEST_SHARE", "GOOD_M", "analyse", "badminton_timing", "flight", "load", "not_measured",
           "outcomes", "own_best", "style_section"]
