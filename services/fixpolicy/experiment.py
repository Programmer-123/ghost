"""Experiment mode: tweaks from the player's own variation, an A/B block plan, and scoring it. Owner: aryan.

For advanced players (and anyone who asks), Ghost does not prescribe. It proposes 2 or 3 tweaks for one goal
(pace, margin, timing or depth, data.py), each read off the player's own shot-to-shot variation:

- The measure's better-goal half differs from its worse-goal half by |d| >= EXP_MIN_D (ASSUMED).
- The direction is the one the better-goal half takes. The target is the player's own 75th percentile of the
  measure in that direction (25th going down): a quarter of their drives already reach it, and it is never
  outside the range they have already played (TARGET_PCT, ASSUMED).
- At least EXP_MIN_OWN of their drives already sit at or beyond that target, and those drives did better on the
  goal than the rest (their own shorter-backswing drives exist and moved the goal the right way).
- No gate here: these are leads to test, and the A/B session is the test.

The A/B plan, written and sealed before any of its data: alternating blocks of BLOCK_DRIVES drives, at least
MIN_BLOCKS of each (A as usual, B with the tweak); which arm starts is drawn with the plan's seed. The analysis
rule, fixed in the plan: the outcome is the mean of the B blocks' mean goal score less the A blocks'; it must
beat chance by a one-sided permutation test over the blocks (every way of naming the B blocks, exactly),
p <= PLAN_ALPHA; and it must hold again in a later session (experiment-score --earlier). The coach's retest rule
(the gain beats coach.baseline.DETECT_SE standard errors of the two groups' means) is printed beside it.

feasible is never imported (its own isolation test forbids any importer). A feasible report can be passed in
with --feasible and is read as data; otherwise the plan says feasible was not asked, and why that matters less
here: every target is inside the player's own observed range, so their body has already played it.
"""

from __future__ import annotations

import hashlib
import json
import math
import statistics
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from coach.baseline import DETECT_SE

from fixpolicy import data, policy, rules, stats
from fixpolicy.rules import LEVEL

PLAN_SCHEMA = "ghost-fixpolicy-plan-v1"
SCORE_SCHEMA = "ghost-fixpolicy-score-v1"
EXP_MIN_D = 0.20  # ASSUMED: the smallest own-variation difference worth an experiment
TARGET_PCT = 75.0  # ASSUMED: the tweak's target, the player's own percentile in the tweak's direction
EXP_MIN_OWN = 10  # ASSUMED: own drives at or beyond the target before it counts as "already played"
EXP_MAX_TWEAKS = 3
BLOCK_DRIVES = 15
MIN_BLOCKS = 4  # of each arm
MIN_SCORED_PER_BLOCK = 10  # drives with the goal measured before a block counts
PLAN_ALPHA = 0.05


class ExperimentError(ValueError):
    """A plan or a session that cannot be scored against it."""


def _tweak_measures() -> list[rules.Measure]:
    seen, out = set(), []
    for m in rules.TABLE:
        if m.form == LEVEL and m.column not in seen:
            seen.add(m.column)
            out.append(m)
    return out


def propose(drives: list[tuple[str, dict[str, Any], float]], goal: str) -> list[dict[str, Any]]:
    """Every level measure, judged as a tweak for this goal; the qualifying ones first, by |d|."""
    better, worse = policy.halves(drives)
    out = []
    for m in _tweak_measures():
        vals = policy.values(m, drives)
        b = [vals[i][1] for i in vals if i in better]
        w = [vals[i][1] for i in vals if i in worse]
        t: dict[str, Any] = {"key": m.key, "kind": m.kind, "column": m.column, "unit": m.unit, "n": len(vals)}
        if min(len(b), len(w)) < policy.MIN_PER_GROUP:
            t.update(ok=False, why=f"fewer than {policy.MIN_PER_GROUP} drives with {m.column} in a half")
            out.append(t)
            continue
        c = stats.compare(b, w)
        if not c["ok"]:
            t.update(ok=False, why=f"{m.column} does not vary")
            out.append(t)
            continue
        raw = np.array([vals[i][0] for i in vals])
        p10, p90 = float(np.percentile(raw, 10)), float(np.percentile(raw, 90))
        usual = float(np.median(raw))
        up = c["d"] > 0
        target = float(np.percentile(raw, TARGET_PCT if up else 100.0 - TARGET_PCT))
        beyond = [i for i in vals if (vals[i][0] >= target if up else vals[i][0] <= target)]
        rest = [i for i in vals if i not in set(beyond)]
        sb = statistics.fmean(drives[i][2] for i in beyond) if beyond else None
        sr = statistics.fmean(drives[i][2] for i in rest) if rest else None
        t.update(d=c["d"], d_low=c["d_low"], d_high=c["d_high"], up=up, words=rules.words(m, up), usual=usual,
                 target=target, change=target - usual, own_p10=p10, own_p90=p90, own_beyond=len(beyond),
                 score_beyond=sb, score_rest=sr)
        why = []
        if abs(c["d"]) < EXP_MIN_D:
            why.append(f"|d| below {EXP_MIN_D}")
        if len(beyond) < EXP_MIN_OWN:
            why.append(f"only {len(beyond)} of your drives already reach the target (needs {EXP_MIN_OWN})")
        if sb is None or sr is None or sb <= sr:
            why.append("your drives that already do it did not do better on the goal")
        if abs(target - usual) < 1e-9:
            why.append("the target is your usual value")
        t.update(ok=not why, why="; ".join(why))
        out.append(t)
    out.sort(key=lambda t: (not t["ok"], -abs(t.get("d") or 0.0)))
    return out


def _seal(plan: dict[str, Any]) -> str:
    body = {k: v for k, v in plan.items() if k != "seal"}
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def block_order(seed: int, blocks: int = MIN_BLOCKS) -> list[dict[str, Any]]:
    start = "A" if np.random.default_rng(seed).integers(0, 2) == 0 else "B"
    other = "B" if start == "A" else "A"
    out, count = [], {"A": 0, "B": 0}
    for k in range(2 * blocks):
        arm = start if k % 2 == 0 else other
        count[arm] += 1
        out.append({"block": f"{arm}{count[arm]}", "arm": arm, "drives": BLOCK_DRIVES,
                    "play": "as usual" if arm == "A" else "with the tweak"})
    return out


def make_plan(tweak: dict[str, Any], goal: str, sessions: list[data.SessionData], seed: int = 0,
              feasible: dict[str, Any] | None = None, now: datetime | None = None) -> dict[str, Any]:
    if not tweak.get("ok"):
        raise ExperimentError(f"{tweak['key']} does not qualify as a tweak: {tweak.get('why')}")
    words, unit = data.OUTCOME_WORDS[goal]
    plan = {
        "schema": PLAN_SCHEMA, "report_only": True, "mock": sessions[0].mock,
        "label": "MOCK" if sessions[0].mock else "MEASURED",
        "player": sessions[0].player, "made_from": [s.name for s in sessions], "goal": goal,
        "goal_words": words, "goal_unit": unit,
        "tweak": {k: tweak.get(k) for k in ("key", "kind", "column", "unit", "words", "up", "usual", "target",
                                            "change", "own_p10", "own_p90", "d", "d_low", "d_high", "own_beyond")},
        "blocks": block_order(seed), "seed": seed,
        "rule": {"outcome": f"mean over the B blocks of the block's mean {goal} score, less the same over the A "
                            "blocks (higher is better)",
                 "test": "one-sided permutation test over blocks: every way of naming as many blocks B, exactly",
                 "alpha": PLAN_ALPHA, "min_blocks_each": MIN_BLOCKS, "min_scored_per_block": MIN_SCORED_PER_BLOCK,
                 "replicate": "it must beat chance again in a later session (experiment-score --earlier)",
                 "coach_rule": f"beside it, not deciding: the coach's retest rule, gain > {DETECT_SE} standard "
                               "errors of the two groups' means"},
        "feasible": feasible or {"asked": False, "why": "not asked: the tweak's target is inside your own observed "
                                                        "range, so your body has already played it; feasible checks "
                                                        "ghost skeletons, which experiment mode does not draw"},
        "written_at": (now or datetime.now(timezone.utc)).isoformat(timespec="seconds"),
    }
    plan["seal"] = _seal(plan)
    return plan


def check_plan(plan: dict[str, Any]) -> None:
    if plan.get("schema") != PLAN_SCHEMA:
        raise ExperimentError("not a fixpolicy plan")
    if plan.get("seal") != _seal(plan):
        raise ExperimentError("the plan was changed after it was sealed")


def read_feasible(path: str | Path) -> dict[str, Any]:
    """A feasible report, read as data: only its own verdict-like fields are kept, never interpreted."""
    try:
        rep = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ExperimentError(f"--feasible {path}: {exc}") from None
    keep = {k: rep[k] for k in ("verdict", "verdicts", "label", "report_only", "mode") if k in rep}
    return {"asked": True, "file": str(path), "read": keep or "no verdict field found in the file"}


def _blocks(rows: list[dict[str, Any]], plan: dict[str, Any], by_order: bool) -> dict[str, list[dict[str, Any]]]:
    names = [b["block"] for b in plan["blocks"]]
    if by_order:
        out = {}
        for k, name in enumerate(names):
            out[name] = rows[k * BLOCK_DRIVES:(k + 1) * BLOCK_DRIVES]
        return out
    return {name: [r for r in rows if str(r.get("block")) == name] for name in names}


def score(plan: dict[str, Any], sess: data.SessionData, by_order: bool = False,
          earlier: dict[str, Any] | None = None) -> dict[str, Any]:
    check_plan(plan)
    if sess.name in plan["made_from"]:
        raise ExperimentError(f"{sess.name} is a session the plan was made from: score a session played after it")
    if sess.mock != plan["mock"]:
        raise ExperimentError("MOCK plans score MOCK sessions only, and real plans real sessions")
    if sess.player != plan["player"]:
        raise ExperimentError(f"the plan is for {plan['player']}, the session's player is {sess.player}")
    goal = plan["goal"]
    f = data.score_fn(goal, sess)
    blocks = _blocks(sess.rows, plan, by_order)
    arm = {b["block"]: b["arm"] for b in plan["blocks"]}
    used, dropped, means = [], [], []
    a_scores, b_scores = [], []
    col = plan["tweak"]["column"]
    col_vals: dict[str, list[float]] = {"A": [], "B": []}
    for name, rows in blocks.items():
        sc = [v for v in (f(r) for r in rows) if v is not None]
        if len(sc) < MIN_SCORED_PER_BLOCK:
            dropped.append({"block": name, "scored": len(sc)})
            continue
        used.append(name)
        means.append(statistics.fmean(sc))
        (b_scores if arm[name] == "B" else a_scores).extend(sc)
        col_vals[arm[name]].extend(float(r[col]) for r in rows if data.finite(r.get(col)) is not None)
    arms = [arm[n] for n in used]
    out: dict[str, Any] = {"schema": SCORE_SCHEMA, "report_only": True, "plan_seal": plan["seal"],
                           "session": sess.name, "mock": sess.mock, "label": sess.label, "goal": goal,
                           "blocks_used": used, "blocks_dropped": dropped, "by_order": by_order}
    na, nb = arms.count("A"), arms.count("B")
    if na < MIN_BLOCKS or nb < MIN_BLOCKS:
        out.update(verdict="cannot score yet", passed=None,
                   why=f"{na} A blocks and {nb} B blocks have {MIN_SCORED_PER_BLOCK} or more scored drives; the plan "
                       f"needs {MIN_BLOCKS} of each")
        return out
    obs, p, perms = stats.block_perm_p(arms, means, treated="B")
    passed = p <= PLAN_ALPHA
    gain = statistics.fmean(b_scores) - statistics.fmean(a_scores)
    se = math.sqrt(statistics.variance(b_scores) / len(b_scores) + statistics.variance(a_scores) / len(a_scores))
    made = (statistics.fmean(col_vals["B"]) - statistics.fmean(col_vals["A"])
            if col_vals["A"] and col_vals["B"] else None)
    asked = plan["tweak"]["change"]
    out.update(block_diff=obs, p=p, permutations=perms, passed=passed, drives_a=len(a_scores),
               drives_b=len(b_scores), coach_gain=gain, coach_se=se, coach_beats=gain > DETECT_SE * se,
               change_made=made, change_asked=asked,
               change_made_right_way=None if made is None else (made > 0) == (asked > 0))
    if earlier is not None:
        if earlier.get("schema") != SCORE_SCHEMA or earlier.get("plan_seal") != plan["seal"]:
            raise ExperimentError("--earlier is not a score of this plan")
        if str(earlier.get("session")) >= sess.name:
            raise ExperimentError("--earlier must be a score from an earlier session (session names sort by date)")
        out["earlier"] = {"session": earlier["session"], "passed": earlier.get("passed"), "p": earlier.get("p")}
        if passed and earlier.get("passed"):
            out["verdict"] = "confirmed: beat chance in two sessions"
        elif earlier.get("passed"):
            out["verdict"] = "did not hold in the later session"
        else:
            out["verdict"] = "beat chance here, but not in the earlier session" if passed else "did not beat chance"
    else:
        out["verdict"] = "beat chance; confirm it in a later session" if passed else "did not beat chance"
    return out


__all__ = ["BLOCK_DRIVES", "EXP_MIN_D", "EXP_MIN_OWN", "ExperimentError", "MIN_BLOCKS", "PLAN_ALPHA", "block_order",
           "check_plan", "make_plan", "propose", "read_feasible", "score"]
