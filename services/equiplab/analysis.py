"""Scoring a session against its plan: each goal per kit, the verdict, the order checks, and confirmation.
Owner: aryan.

Each goal is a number per shot (higher is better, except the spread):

- pace: the ball's speed (squash speed_launch_mps; tennis ball_speed_proxy_mps), m/s.
- zone: 1 for a shot in the zone, 0 for a miss or one too close to call (never counted in); a share.
- depth: squash, the first bounce's distance from the front wall; tennis, the landing's depth beyond the net for
  serves in the box; m.
- consistency: the distance of the shot's wall point (squash) or landing (tennis) from its own block's average
  point, so a kit that moves the average point is not counted as spread; lower is better. Per kit it is shown as
  the SD of the point (both axes), the task's "SD of the landing or wall point".

A block's score is the mean over its shots with the goal measured; a block counts with at least the plan's
min_scored_per_block. Per kit: medians with their 95% interval (a share and its Wilson interval for zone, the SD
and its chi-square interval for consistency). Between kits: d (B less A, in the goal's better direction, over the
pooled shot SD) with its 95% interval, and the two-sided block permutation test over blocks (stats.py).

The verdict is the plan's sealed rule (plan.py), for the plan's goal only; the other goals are described, never
called. The checks (block order, fatigue, warm-up) never change the verdict: the report says so when allowing for
them leaves less than ORDER_SHARE of the gap, or turns it round. Every verdict waits for a later session: "first
session only" until one played to the same plan agrees.
"""

from __future__ import annotations

import math
import re
import statistics
from dataclasses import dataclass
from typing import Any

import numpy as np

from equiplab import data, plan as pl, stats
from equiplab.numbers import shown

SCORE_SCHEMA = "ghost-equiplab-score-v1"
DATE = re.compile(r"(\d{4}-\d{2}-\d{2})")
FIRST_ONLY = "first session only"
CONFIRMED = "confirmed in a later session"
NOT_HELD = "did not hold in the later session"


@dataclass(frozen=True)
class Goal:
    key: str
    higher: bool  # higher is better
    unit: str  # the unit a kit's value is shown in
    diff_unit: str  # the unit a difference is shown in
    factor: float  # from the internal unit (m/s, share, m, m) to the shown one
    better: str
    worse: str


GOALS = {
    "pace": Goal("pace", True, "m/s", "m/s", 1.0, "faster", "slower"),
    "zone": Goal("zone", True, "%", "percentage points", 100.0, "in the zone more often", "in the zone less often"),
    "depth": Goal("depth", True, "m", "m", 1.0, "deeper", "shorter"),
    "consistency": Goal("consistency", False, "cm", "cm", 100.0, "tighter", "more spread out"),
}
WORDS = {
    "squash": {"pace": "ball speed off the racket", "zone": "drives in the front-wall target box",
               "depth": "first bounce from the front wall", "consistency": "spread of the front-wall point"},
    "tennis": {"pace": "average ball speed to the bounce (not the speed off the racket)",
               "zone": "serves in the called target's zone", "depth": "landing depth beyond the net (serves in)",
               "consistency": "spread of the landing"},
}


def sign(goal: str) -> float:
    return 1.0 if GOALS[goal].higher else -1.0


def values(goal: str, shots: list[data.Shot]) -> list[float]:
    """The goal per shot in this block (module doc), internal units."""
    if goal == "pace":
        return [s.pace for s in shots if s.pace is not None]
    if goal == "zone":
        return [1.0 if s.zone == data.IN else 0.0 for s in shots if s.zone in (data.IN, data.MISS, data.UNSURE)]
    if goal == "depth":
        return [s.depth for s in shots if s.depth is not None]
    pts = np.array([s.point for s in shots if s.point is not None], float)
    if len(pts) < 2:
        return []
    return [float(v) for v in np.hypot(*(pts - pts.mean(axis=0)).T)]


def _unc(goal: str, shots: list[data.Shot]) -> float | None:
    if goal == "pace":
        u = [s.pace_unc for s in shots if s.pace is not None and s.pace_unc is not None]
    elif goal == "consistency":
        u = [s.point_unc for s in shots if s.point is not None and s.point_unc is not None]
    else:
        return None
    return float(statistics.median(u)) if u else None


def _summary(goal: str, vals: list[float], blocks: list[dict[str, Any]]) -> dict[str, Any]:
    if goal == "zone":
        k, n = int(round(sum(vals))), len(vals)
        p, lo, hi = stats.wilson(k, n)
        return {"kind": "share", "value": p, "low": lo, "high": hi, "in": k, "judged": n}
    if goal == "consistency":
        ss = float(sum(v * v for v in vals))
        df = 2 * sum(b["n"] - 1 for b in blocks)
        sd, lo, hi = stats.spread_ci(ss, df)
        return {"kind": "spread", "value": sd, "low": lo, "high": hi, "df": df}
    med, lo, hi = stats.median_ci(vals)
    return {"kind": "median", "value": med, "low": lo, "high": hi}


def _gap(blocks: list[dict[str, Any]]) -> float | None:
    a = [b["score"] for b in blocks if b["kit"] == "A"]
    bb = [b["score"] for b in blocks if b["kit"] == "B"]
    return float(np.mean(bb) - np.mean(a)) if a and bb else None


def _explains(raw: float, adj: float | None) -> bool:
    if adj is None or abs(raw) < 1e-12:
        return False
    return adj * raw <= 0 or abs(adj) < pl.ORDER_SHARE * abs(raw)


def checks(plan: dict[str, Any], used: list[dict[str, Any]], raw_gap: float | None,
           first_minutes: float | None) -> dict[str, Any]:
    """Block order, fatigue and warm-up (module doc), on the used blocks' scores (better direction)."""
    out: dict[str, Any] = {"order": {}, "fatigue": {}, "warmup": {}}
    if raw_gap is None or len(used) < 4:
        return out
    y = [b["score"] for b in used]
    kit_b = [1.0 if b["kit"] == "B" else 0.0 for b in used]
    pos = [float(b["position"]) for b in used]
    half = [1.0 if b["position"] > plan["n_blocks"] / 2 else 0.0 for b in used]
    pa = [p for p, k in zip(pos, kit_b) if not k]
    pb = [p for p, k in zip(pos, kit_b) if k]
    fit = stats.ols(y, [kit_b, pos])
    out["order"] = {"b_later_by": float(np.mean(pb) - np.mean(pa)), "slope": None if fit is None else fit[2],
                    "adjusted": None if fit is None else fit[1],
                    "explains": _explains(raw_gap, None if fit is None else fit[1])}
    fit_h = stats.ols(y, [kit_b, half])
    fat: dict[str, Any] = {"adjusted": None if fit_h is None else fit_h[1],
                           "explains": _explains(raw_gap, None if fit_h is None else fit_h[1])}
    if 0 < sum(half) < len(half):
        diff, p, _ = stats.two_sided_p(["L" if h else "E" for h in half], y, treated="L", seed=plan["seed"])
        fat.update(second_less_first=diff, p=p, clear=p <= stats.ALPHA)
    out["fatigue"] = fat
    rest = [b for b in used if b["pair"] != 1]
    g = _gap(rest)
    out["warmup"] = {"gap_without_first_pair": g, "carries": _explains(raw_gap, g) if g is not None else False,
                     "first_minutes": first_minutes,
                     "early": first_minutes is not None and first_minutes < pl.WARMUP_MIN}
    out["order_explains"] = bool(out["order"]["explains"] or fat["explains"])
    return out


def analyse(plan: dict[str, Any], sess: data.Session, goal: str) -> dict[str, Any]:
    """One goal of one session against the plan (module doc)."""
    g = GOALS[goal]
    sg = sign(goal)
    rule = plan["rule"]
    by_block = sess.blocks()
    res: dict[str, Any] = {"goal": goal, "words": WORDS[plan["sport"]][goal], "primary": goal == plan["goal"]}
    blocks, missing = [], []
    for b in plan["blocks"]:
        name = b["block"]
        if name not in by_block:
            missing.append(name)
            continue
        v = values(goal, by_block[name])
        blocks.append({"block": name, "kit": b["kit"], "position": b["position"], "pair": b["pair"], "n": len(v),
                       "planned": b["shots"], "played": len(by_block[name]), "vals": v,
                       "mean": float(np.mean(v)) if v else None,
                       "score": sg * float(np.mean(v)) if v else None,
                       "used": len(v) >= rule["min_scored_per_block"]})
    res.update(blocks=blocks, missing=missing)
    if not any(b["n"] for b in blocks):
        res.update(measured=False, why=sess.why.get(goal) or f"no shot in the session has the {goal} measured")
        return res
    res["measured"] = True
    used = [b for b in blocks if b["used"]]
    kits: dict[str, Any] = {}
    for kit in ("A", "B"):
        kb = [b for b in used if b["kit"] == kit]
        vals = [v for b in kb for v in b["vals"]]
        kits[kit] = {"k": len(kb), "n": len(vals), "vals": vals, "block_means": [b["mean"] for b in kb],
                     "summary": _summary(goal, vals, kb) if len(vals) >= 2 else None,
                     "unc": _unc(goal, [s for b in kb for s in by_block[b["block"]]])}
    res["kits"] = kits
    na, nb, ka, kb_ = kits["A"]["n"], kits["B"]["n"], kits["A"]["k"], kits["B"]["k"]
    per_kit_min = stats.per_group_needed(plan["min_d"])
    res["per_kit_min"] = per_kit_min
    shot_sd = stats.pooled_sd([kits["A"]["vals"], kits["B"]["vals"]])
    res["shot_sd"] = shot_sd
    if ka >= 2 and kb_ >= 2:
        d = stats.cohens_d([sg * v for v in kits["B"]["vals"]], [sg * v for v in kits["A"]["vals"]])
        if math.isfinite(d):
            lo, hi = stats.d_ci(d, nb, na)
            need = stats.per_group_needed(d)
            res["d"] = {"d": d, "low": lo, "high": hi, "need_per_kit": need, "enough": min(na, nb) >= need}
        diff, p, perms = stats.two_sided_p([b["kit"] for b in used], [b["score"] for b in used], "B",
                                           seed=plan["seed"])
        res["test"] = {"diff": diff, "diff_raw": sg * diff, "p": p, "permutations": perms,
                       "smallest_p": stats.smallest_p(ka + kb_, kb_)}
        mean_m = float(np.mean([b["n"] for b in used]))
        fl = stats.noise_floor({"A": kits["A"]["block_means"], "B": kits["B"]["block_means"]}, shot_sd, mean_m)
        res["floor"] = fl if fl.get("ok") else None
        first = next((s.minutes_since_warmup for s in sess.shots), None)
        res["checks"] = checks(plan, used, diff, first)
    res.update(verdict_for(plan, res))
    return res


def verdict_for(plan: dict[str, Any], res: dict[str, Any]) -> dict[str, Any]:
    """The plan's rule (plan.py, rule): kind B, A, none or more, the verdict's words, and N when more."""
    g = GOALS[res["goal"]]
    kits = res["kits"]
    per_kit_min = res["per_kit_min"]
    plan_n = 2 * per_kit_min
    if kits["A"]["k"] < pl.MIN_BLOCKS_EACH or kits["B"]["k"] < pl.MIN_BLOCKS_EACH or "test" not in res:
        return {"kind": "more", "need": plan_n, "verdict": f"not enough shots yet (need about {plan_n})",
                "why": f"fewer than {pl.MIN_BLOCKS_EACH} blocks of each kit have enough shots with the goal measured"}
    t, d = res["test"], res.get("d")
    passed = t["p"] <= stats.ALPHA
    if passed and d is not None and d["enough"] and d["d"] * t["diff"] > 0:
        kind = "B" if t["diff"] > 0 else "A"
        return {"kind": kind, "verdict": f"{kind} is better", "why": "the block test beat chance and the gate passed"}
    if passed and d is not None and not d["enough"]:
        n = 2 * d["need_per_kit"]
        return {"kind": "more", "need": n, "verdict": f"not enough shots yet (need about {n})",
                "why": "the block test beat chance, but the gap is too small for the shots played to call it"}
    if min(kits["A"]["n"], kits["B"]["n"]) >= per_kit_min and res.get("floor"):
        floor = shown(res["floor"]["floor"] * g.factor, g.diff_unit)
        return {"kind": "none", "verdict": f"no difference bigger than {floor}", "why": "no call, and the plan's shots "
                "are in"}
    return {"kind": "more", "need": plan_n, "verdict": f"not enough shots yet (need about {plan_n})",
            "why": "no call yet, and fewer shots than the plan's gate for the smallest effect worth calling"}


def session_date(name: str) -> str | None:
    m = DATE.search(name)
    return m.group(1) if m else None


def check_sessions(plan: dict[str, Any], sessions: list[data.Session]) -> list[str]:
    """Refusals across the sessions (module doc of __main__), and notes."""
    notes = []
    names = [s.name for s in sessions]
    if len(set(names)) != len(names):
        raise data.DataError(f"the same session was given twice: {names}")
    if len({s.mock for s in sessions}) > 1:
        raise data.DataError("MOCK and real sessions are mixed: score real data on its own")
    for s in sessions:
        if s.mock != plan["mock"]:
            raise data.DataError(f"{s.name} is {'MOCK' if s.mock else 'real'} data but the plan is for "
                                 f"{'MOCK' if plan['mock'] else 'real'} data: MOCK plans score MOCK sessions only")
    if len({s.player for s in sessions}) > 1:
        raise data.DataError(f"sessions of different players: {sorted({s.player for s in sessions})}")
    sealed = str(plan["written_at"])[:10]
    for s in sessions:
        day = session_date(s.name)
        if day is None:
            notes.append(f"{s.name}: no date in its name, so Ghost cannot check it was played after the plan")
        elif day < sealed:
            raise data.DataError(f"{s.name} was played on {day}, before the plan was sealed ({sealed}): a plan only "
                                 "scores sessions played after it")
    return notes


def score(plan: dict[str, Any], sessions: list[data.Session]) -> dict[str, Any]:
    """Every session against the plan, in date order, and the overall verdict with its confirmation status."""
    pl.check(plan)
    notes = check_sessions(plan, sessions)
    sessions = sorted(sessions, key=lambda s: (session_date(s.name) or "", s.name))
    out_sessions = []
    for s in sessions:
        goals = {g: analyse(plan, s, g) for g in pl.GOALS}
        prim = goals[plan["goal"]]
        if not prim.get("measured"):
            raise data.DataError(f"{s.name}: the plan's goal, {plan['goal']}, is not measured: {prim['why']}")
        out_sessions.append({"name": s.name, "label": s.label, "player": s.player, "shots": len(s.shots),
                             "notes": list(s.notes), "order_checked": s.order_checked, "goals": goals,
                             "verdict": prim["verdict"], "kind": prim["kind"]})
    return {"schema": SCORE_SCHEMA, "report_only": True, "plan_seal": plan["seal"], "sport": plan["sport"],
            "shot": plan["shot"], "shot_words": plan["shot_words"], "goal": plan["goal"], "mock": plan["mock"],
            "label": "MOCK" if plan["mock"] else "MEASURED", "kit": plan["kit"], "notes": notes,
            "sessions": out_sessions, "overall": overall(out_sessions)}


def overall(sessions: list[dict[str, Any]]) -> dict[str, Any]:
    """The latest decisive session's verdict (A, B or no difference; "not enough shots" decides nothing), and its
    status: first session only while there is one; confirmed when the decisive session before it said the same;
    did not hold when that session said something else (then neither verdict is confirmed yet)."""
    decisive = [s for s in sessions if s["kind"] in ("A", "B", "none")]
    last = decisive[-1] if decisive else sessions[-1]
    status = FIRST_ONLY
    previous = None
    if len(decisive) >= 2:
        previous = decisive[-2]
        status = CONFIRMED if previous["kind"] == last["kind"] else NOT_HELD
    return {"verdict": last["verdict"], "kind": last["kind"], "status": status, "session": last["name"],
            "previous": None if previous is None else {"session": previous["name"], "verdict": previous["verdict"],
                                                       "kind": previous["kind"]},
            "decisive_sessions": [s["name"] for s in decisive]}


__all__ = ["CONFIRMED", "FIRST_ONLY", "GOALS", "Goal", "NOT_HELD", "SCORE_SCHEMA", "WORDS", "analyse", "checks",
           "check_sessions", "overall", "score", "session_date", "values", "verdict_for"]
