"""What the report shows, before any number is formatted: style-picked rules, own-best targets, good against the
rest through the shot gate, kit tiers, the load count and, for badminton, watch-first timing and the shuttle's
predicted flight. golf.py and boxing.py add their own parts. Owner: aryan.

Style. The player's style inputs (tennis: grip, stance, spin; badminton: jump; golf: stock shot, hand; boxing:
guard, stance) pick which of the pack's rules apply (strike.kernel.style). They never set a target: every target
here is the player's own best.

Own best. A strike's outcome is the pack's outcome measure: how far short of the far line it landed (tennis,
badminton), how far off the target line the ball started (golf, either side) or the peak fist speed (boxing). Lower
is better, but for boxing higher is. A strike with no outcome is left out. A measure's own-best target is the median
over the best quarter of strikes by outcome (strike.kernel.style.own_best_target), and it has no value with fewer
than three best strikes.

Good against the rest. A strike is good when its outcome is within GOOD of the line (ASSUMED, written before any
session), or for boxing when it is in the faster half of that punch's reps (GOOD_SHARE, ASSUMED: there is no
landing to score). For each measure an applicable shared rule reads (but the outcome itself, and words such as a
curve's direction), the good strikes are compared with the rest through the shot gate (gate.py); a gap is called
only when it passes, and a called gap is a lead to try, not a cause.

Kit. Every measure goes through strike.kernel.kit: one the kit does not cover is NOT MEASURED, even when the file
holds a number for it. In boxing bag work the watch is taken out of the kit: it is never worn under a wrap or glove.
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

# ASSUMED, written before any session: tennis a deep drive; badminton the back 1 m (research); golf a start within
# 2 deg of the target line (about 5 m at 150 m)
GOOD_M = {packs.TENNIS: 2.5, packs.BADMINTON: 1.0, packs.GOLF: 2.0}
GOOD_SHARE = {packs.BOXING: 0.5}  # ASSUMED: boxing has no landing; a good rep is in the faster half of that punch
BETTER = {packs.TENNIS: "lower", packs.BADMINTON: "lower", packs.GOLF: "lower", packs.BOXING: "higher"}
WORD_UNITS = ("enum",)  # a measure in words (golf's curve direction) is counted, never given a median or a gap
BEST_SHARE, BEST_LEAST = 0.25, 3  # own best: the best quarter, at least three strikes (strike.kernel.style)
BAG_NO_WATCH = "bag work: the watch is never worn under a wrap or glove"


def kit_of(s: dict[str, Any], p: PackV2) -> list[str]:
    """The kit the report reads: the session's, without the watch in boxing bag work."""
    kit = list(s["kit"])
    if p.pack == packs.BOXING and s.get("mode") == "bag":
        kit = [k for k in kit if k != "watch"]
    return kit


def _reason(s: dict[str, Any], p: PackV2, reason: str) -> str:
    if "watch" in reason and "watch" in s["kit"] and "watch" not in kit_of(s, p):
        return BAG_NO_WATCH
    return reason


def _values(s: dict[str, Any], p: PackV2, mid: str,
            strikes: list[dict[str, Any]] | None = None) -> tuple[list[float | None], str]:
    """One measure's value per strike, through the kit tiers: (values, why none when the kit lacks it)."""
    m = p.measure(mid)
    kit = kit_of(s, p)
    out, why = [], ""
    for st in s["strikes"] if strikes is None else strikes:
        r = readings([m], kit, {k: (v, s["label"]) for k, v in (st.get("measures") or {}).items()})[0]
        if r.label == NOT_MEASURED:
            why = why or (_reason(s, p, r.reason) if "kit" in r.reason else "")
            out.append(None)
        else:
            out.append(r.value)
    return out, why


def outcome_values(s: dict[str, Any], p: PackV2, strikes: list[dict[str, Any]] | None = None) -> list[float | None]:
    """Each strike's outcome (golf: the start line's size, left or right)."""
    outs, _ = _values(s, p, packs.OUTCOME[p.pack], strikes)
    if p.pack == packs.GOLF:
        return [None if o is None else abs(o) for o in outs]
    return outs


def good_flags(p: PackV2, outs: list[float | None]) -> list[bool]:
    """Good strikes: within GOOD_M of the line, or (boxing) in the faster GOOD_SHARE of the reps."""
    if p.pack in GOOD_M:
        return [o is not None and o <= GOOD_M[p.pack] for o in outs]
    have = [i for i, o in enumerate(outs) if o is not None]
    k = int(np.floor(len(have) * GOOD_SHARE[p.pack]))
    ranked = sorted(have, key=lambda i: float(outs[i] or 0.0), reverse=BETTER[p.pack] == "higher")
    top = set(ranked[:k])
    return [i in top for i in range(len(outs))]


def _median(v: list[float | None]) -> float | None:
    x = [a for a in v if a is not None]
    return float(np.median(x)) if x else None


def style_section(p: PackV2, style: dict[str, str]) -> list[dict[str, Any]]:
    """Every rule a style input can pick, and whether this player's style picks it."""
    return [{"id": r.id, "direction": r.direction, "when": {k: list(v) for k, v in r.when.items()},
             "applies": applies(r, style), "measures": list(r.measures)} for r in p.rules if r.when]


def own_best(s: dict[str, Any], p: PackV2, rules: tuple[Any, ...], strikes: list[dict[str, Any]] | None = None,
             drop_empty: bool = False) -> tuple[list[dict[str, Any]], list[str]]:
    """One row per measure a shared rule reads (but the outcome and word measures). drop_empty leaves out a measure
    the kit covers but these strikes never carry (boxing: the rear hand on a cross)."""
    outcome = packs.OUTCOME[p.pack]
    outs = outcome_values(s, p, strikes)
    labels = [s["label"]] * len(outs)
    good = good_flags(p, outs)
    order: list[str] = []
    for r in rules:
        if r.kind == "shared":
            order += [x for x in r.measures if x not in order and x != outcome
                      and p.measure(x).unit not in WORD_UNITS]
    rows = []
    for mid in order:
        m = p.measure(mid)
        vals, why = _values(s, p, mid, strikes)
        rule_ids = [r.id for r in rules if r.kind == "shared" and mid in r.measures]
        if all(v is None for v in vals):
            if drop_empty and not why:
                continue
            rows.append({"id": mid, "unit": m.unit, "rules": rule_ids, "measured": False, "kit": m.kit,
                         "why": why or "no value in the session"})
            continue
        tgt = own_best_target(vals, outs, BETTER[p.pack], m.unit, labels, share=BEST_SHARE, least=BEST_LEAST)
        g = [v for v, ok in zip(vals, good) if ok and v is not None]
        rest = [v for v, ok in zip(vals, good) if not ok and v is not None]
        rows.append({"id": mid, "unit": m.unit, "rules": rule_ids, "measured": True, "confidence": m.confidence,
                     "kit": m.kit, "n": sum(v is not None for v in vals), "median": _median(vals),
                     "target": tgt.value, "target_label": tgt.label, "target_source": tgt.source,
                     "values": [(v, ok) for v, ok in zip(vals, good) if v is not None],
                     **gate.compare(g, rest)})
    return rows, [outcome]


def outcomes(s: dict[str, Any], p: PackV2, strikes: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    outs = outcome_values(s, p, strikes)
    landed = [o for o in outs if o is not None]
    return {"n": len(outs), "landed": len(landed), "good": sum(good_flags(p, outs)), "median": _median(outs)}


def not_measured(s: dict[str, Any], p: PackV2) -> list[dict[str, Any]]:
    """The measures the player's kit does not make, with what is missing (and whether the file held a number)."""
    out = []
    for r in readings(p.measures, kit_of(s, p), {}):
        if "kit" in r.reason:
            in_file = sum((st.get("measures") or {}).get(r.id) is not None for st in s["strikes"])
            out.append({"id": r.id, "unit": r.unit, "why": _reason(s, p, r.reason), "in_file": in_file,
                        "kit": p.measure(r.id).kit})
    return out


def skill_of(st: dict[str, Any], p: PackV2) -> str:
    return str(st.get("skill") or packs.SKILL.get(p.pack) or p.skills[0].id)


def load(s: dict[str, Any], p: PackV2) -> dict[str, Any]:
    """The load ledger's count for the session, per skill (the packs give no limit, so it only counts)."""
    led = LoadLedger(p.guards.load)
    day = date.fromisoformat(s["day"])
    sess = str(s.get("session", ""))
    for st in s["strikes"]:
        led.add(skill_of(st, p), day, session=sess)
    by, stop, reasons = {}, False, []
    for sk in dict.fromkeys(skill_of(st, p) for st in s["strikes"]):
        d = led.check(sk, day, session=sess)
        by[sk] = int(d.counts["session"].value or 0)
        stop, reasons = stop or d.stop, reasons + list(d.reasons)
    gates = [{"id": g.id, "skill": g.skill, "unit": g.unit, "source": g.source, "note": g.note,
              "limits": len(g.limits)} for g in p.guards.load]
    return {"count": sum(by.values()), "by_skill": by, "stop": stop, "reasons": reasons, "gates": gates}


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
    rows, _ = own_best(s, p, rules) if p.pack != packs.BOXING else ([], [])
    rep: dict[str, Any] = {
        "pack": p.pack, "sport": p.sport, "session": s.get("session", s["day"]), "day": s["day"],
        "mock": s["label"] == "MOCK", "label": s["label"], "player": player, "style": style, "kit": s["kit"],
        "n": len(s["strikes"]), "blocks": list(dict.fromkeys(st["block"] for st in s["strikes"])),
        "picked": style_section(p, style), "rules": [r.id for r in rules], "own_best": rows,
        "outcome": outcomes(s, p), "good_m": GOOD_M.get(p.pack), "good_share": GOOD_SHARE.get(p.pack),
        "not_measured": not_measured(s, p),
        "load": load(s, p), "level_focus": p.levels.get(str(player.get("level")), ""),
        "candidates": [{"id": r.id, "direction": r.direction, "tag": r.tag, "hypothesis": r.hypothesis}
                       for r in p.rules if r.kind == "candidate"],
        "faults": [{"id": f.id, "cue": f.cue, "status": f.cue_status, "showable": f.cue_showable}
                   for f in p.faults],
        "forbidden": len(p.guards.forbidden)}
    if p.sport == "badminton":
        rep["timing"] = badminton_timing(s, p)
        rep["flight"] = flight(s, p)
    if p.pack == packs.GOLF:
        from packdemo import golf  # golf.py builds on this module
        golf.analyse(s, p, rep)
    if p.pack == packs.BOXING:
        from packdemo import boxing  # boxing.py builds on this module
        boxing.analyse(s, p, rep, rules)
    return rep


__all__ = ["BAG_NO_WATCH", "BEST_LEAST", "BEST_SHARE", "BETTER", "GOOD_M", "GOOD_SHARE", "WORD_UNITS", "analyse",
           "badminton_timing", "flight", "good_flags", "kit_of", "load", "not_measured", "outcome_values", "outcomes",
           "own_best", "skill_of", "style_section"]
