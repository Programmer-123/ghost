"""The fast bowling report: the load ledger, release consistency and the line and length hit rate. Owner: aryan.

Load ledger. Every delivery goes into strike.kernel.ledger's LoadLedger with the pack's hard gates (the ECB overs
per spell and per day by age, and the rest-days rule), after the earlier days in the session's history. Before each
delivery the ledger is asked, as the retest loop would ask it; a delivery bowled after it said stop is listed. At
the end it is asked twice more: for one more delivery in the last spell, and for a new spell. A stop on a new spell
is the hard stop for the day: no more fast bowling is asked for. A coach's written plan is passed in and only ever
stops sooner. With no age the gate stops and asks for it.

Release consistency. Each pack measure the player's kit covers (strike.kernel.kit; anything else is NOT MEASURED,
even with a number in the file) gets its median and SD over the session and per spell, from whatever values the
session holds (and the target practice delivery table's mapped columns when given). Code describes the spread; no
gap is called here.

Line and length. From the bowling target practice report's own target_practice.json, when the session names one
or --bowltarget gives it: per block, in the zone of those judged (too close to call is never counted in).
"""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any

import numpy as np

from strike.kernel.kit import NOT_MEASURED, readings
from strike.kernel.ledger import LoadLedger
from strike.kernel.pack_v2 import LoadGate, PackV2

from cricketpack import legality, targetfiles
from cricketpack.packs import SKILL_FOR

SKILL = SKILL_FOR["bowling"]
NEXT = "__next__"  # a spell name no session uses: "may a new spell start?"
MIN_VALUES = 3  # ASSUMED: fewer values than this give no median or SD


def caps(gates: tuple[LoadGate, ...], age: int | None) -> dict[str, Any]:
    """The gate limits that apply at this age: window -> (max, gate id), and the day rules."""
    out: dict[str, Any] = {"windows": {}, "days_in_7": None, "in_a_row": None}
    for g in gates:
        if g.skill != SKILL:
            continue
        for lim in g.limits:
            cap = lim.max
            if lim.by_age:
                band = [b for b in lim.by_age if age is not None and b.min_age <= age <= b.max_age]
                cap = band[0].max if band else None
                if band:
                    out.setdefault("band", (band[0].min_age, band[0].max_age))
            if cap is not None:
                out["windows"][lim.window] = {"max": cap, "unit": g.unit, "reps": cap * g.reps_per_unit,
                                              "gate": g.id, "source": g.source}
        if g.max_active_days_in_7 is not None:
            out["days_in_7"] = {"max": g.max_active_days_in_7, "gate": g.id, "source": g.source}
        if g.max_consecutive_days is not None:
            out["in_a_row"] = {"max": g.max_consecutive_days, "gate": g.id, "source": g.source}
    return out


def load_status(s: dict[str, Any], p: PackV2) -> dict[str, Any]:
    """The ledger walked delivery by delivery (module doc)."""
    day = date.fromisoformat(s["day"])
    age = (s.get("player") or {}).get("age")
    plan = {(str(k.split(".")[0]), str(k.split(".")[1])): float(v) for k, v in (s.get("coach_plan") or {}).items()}
    led = LoadLedger(p.guards.load, plan=plan)
    for h in s.get("history") or []:
        led.add(SKILL, date.fromisoformat(h["day"]), spell=f"h-{h['day']}", count=int(h["deliveries"]))
    past, first_stop = [], None
    spells: dict[str, int] = {}
    for d in s["deliveries"]:
        dec = led.check(SKILL, day, spell=d["spell"], age=age)
        if dec.stop:
            past.append({"id": d["id"], "spell": d["spell"], "reasons": list(dec.reasons)})
            first_stop = first_stop or dec
        led.add(SKILL, day, spell=d["spell"])
        spells[d["spell"]] = spells.get(d["spell"], 0) + 1
    last = s["deliveries"][-1]["spell"]
    more = led.check(SKILL, day, spell=last, age=age)
    new = led.check(SKILL, day, spell=NEXT, age=age)
    c = caps(p.guards.load, age)
    week = sum(r.count for r in led.reps if day - timedelta(days=6) <= r.day <= day)
    active = sorted(d for d in led.active_days(SKILL) if day - timedelta(days=6) <= d <= day)
    run, x = 0, day
    while x in led.active_days(SKILL):
        run, x = run + 1, x - timedelta(days=1)
    spell_rows = []
    for name, n in spells.items():
        cap = c["windows"].get("spell")
        spell_rows.append({"spell": name, "deliveries": n, "overs": n // 6, "balls": n % 6,
                           "reached": bool(cap) and n >= cap["reps"]})
    if new.needs_age:
        status, msg = "ask_age", "Ask the player's age first: the overs limits depend on it, so no more deliveries."
    elif new.stop:
        status, msg = "hard_stop", "Hard stop: no more fast bowling today. Ghost asks for no more deliveries."
    elif more.stop:
        status, msg = "spell_over", "This spell is over: rest before the next one."
    else:
        status, msg = "ok", "Within every gate: more deliveries may be asked for."
    total = sum(spells.values())
    return {"age": age, "status": status, "message": msg, "caps": c, "spells": spell_rows,
            "day_deliveries": total, "day_overs": total // 6, "day_balls": total % 6, "week_deliveries": week,
            "active_days_in_7": len(active), "days_in_a_row": run, "past_gate": past,
            "reasons_more": list(more.reasons), "reasons_new": list(new.reasons),
            "plan": {f"{k[0]}.{k[1]}": v for k, v in plan.items()}}


def consistency(s: dict[str, Any], p: PackV2, extra: dict[str, dict[str, tuple[float, str]]] | None = None
                ) -> dict[str, Any]:
    """Median and SD per measure, over the session and per spell (module doc)."""
    kit = s["kit"]
    feats = [m for m in p.measures if m.label != "COUNT"]
    per: dict[str, list[tuple[str, float, str]]] = {m.id: [] for m in feats}
    why: dict[str, str] = {}
    for d in s["deliveries"]:
        vals = {k: (v, s["label"]) for k, v in (d.get("measures") or {}).items()}
        for k, v in ((extra or {}).get(d["id"]) or {}).items():
            vals.setdefault(k, v)
        for r in readings(feats, kit, vals):
            if r.label == NOT_MEASURED:
                if "kit" in r.reason or r.id not in why:
                    why[r.id] = r.reason
                continue
            per[r.id].append((d["spell"], r.value, r.label))
    rows, missing = [], []
    spells = list(dict.fromkeys(d["spell"] for d in s["deliveries"]))
    for m in feats:
        got = per[m.id]
        if len(got) < MIN_VALUES:
            missing.append({"id": m.id, "unit": m.unit, "kit": m.kit,
                            "why": why.get(m.id) if len(got) == 0 else f"fewer than {MIN_VALUES} values"})
            continue
        v = np.array([x[1] for x in got], float)
        lab = "MOCK" if any(x[2] == "MOCK" for x in got) else "MEASURED"
        by = []
        for sp in spells:
            w = np.array([x[1] for x in got if x[0] == sp], float)
            by.append({"spell": sp, "n": int(w.size),
                       "median": float(np.median(w)) if w.size >= MIN_VALUES else None,
                       "sd": float(np.std(w, ddof=1)) if w.size >= MIN_VALUES else None})
        rows.append({"id": m.id, "unit": m.unit, "event": m.event, "confidence": m.confidence, "kit": m.kit,
                     "label": lab, "n": int(v.size), "median": float(np.median(v)), "sd": float(np.std(v, ddof=1)),
                     "values": [(x[0], x[1]) for x in got], "by_spell": by})
    return {"rows": rows, "missing": missing, "spells": spells}


def hit_rate(path: str | None) -> dict[str, Any] | None:
    """Per block and overall, from a target_practice.json (None when there is none)."""
    if not path:
        return None
    tp = targetfiles.target_practice(path)
    tin = sum(b["in"] for b in tp["blocks"])
    tj = sum(b["judged"] for b in tp["blocks"])
    for b in tp["blocks"]:
        b["rate"] = b["in"] / b["judged"] if b["judged"] else None
    tp.update(total_in=tin, total_judged=tj, rate=tin / tj if tj else None)
    return tp


def analyse(s: dict[str, Any], p: PackV2, bowltarget: str | None = None, deliveries: str | None = None
            ) -> dict[str, Any]:
    """Everything the bowling page shows, before any number is formatted."""
    extra = targetfiles.delivery_measures(deliveries)["rows"] if deliveries else None
    tp = hit_rate(bowltarget or s.get("bowltarget"))
    rep = {"sport": "bowling", "pack": p.pack, "session": s.get("session", s["day"]), "day": s["day"],
           "mock": s["label"] == "MOCK", "label": s["label"], "player": s.get("player") or {}, "kit": s["kit"],
           "load": load_status(s, p), "consistency": consistency(s, p, extra), "target": tp,
           "legality": legality.verdict(), "level_focus": p.levels.get((s.get("player") or {}).get("level"), "")}
    if tp is not None and tp["label"] != s["label"]:
        rep["notes"] = [f"the target practice file is {tp['label']} and the session {s['label']}: shown apart"]
    return rep


__all__ = ["MIN_VALUES", "SKILL", "analyse", "caps", "consistency", "hit_rate", "load_status"]
