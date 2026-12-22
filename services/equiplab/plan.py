"""The sealed A/B plan for one kit test, written before any of its shots are played. Owner: aryan.

In the spirit of fixpolicy's experiment plan: blocks of shots, kit A and kit B in turn, the order fixed in advance
from a stated seed, and the analysis rule, the smallest effect worth calling (ASSUMED) and the shots that needs
written into the plan before any data, which is then sealed with a SHA-256 of its content. A changed plan is
refused when it is scored.

The order: the blocks come in pairs, one of each kit. Within each pair the seed draws which kit goes first, with
as many pairs starting with A as with B (one more of one when the number of pairs is odd), so a steady drift over
the session (warming up, tiring, a ball going flat) falls about equally on both kits.

The shots: shots per kit = ceil(15.7 / d^2) for the smallest effect worth calling, d = MIN_D (ASSUMED, in units of
the player's own shot-to-shot spread), the gate of fixpolicy.stats. Without --per-block, each block gets enough
for that with LOSS (ASSUMED) of the shots lost to a missed measurement.

The plan also gives a session.yaml snippet that names each block with its kit, so measure.build labels the
squash hit table's block column (and target mode its blocks), and the serve tables of a tennis session can be
told apart. Report only.
"""

from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime, timezone
from typing import Any

import numpy as np

from equiplab import stats

PLAN_SCHEMA = "ghost-equiplab-plan-v1"
SPORTS = ("squash", "tennis")
GOALS = ("pace", "zone", "depth", "consistency")
DEFAULT_GOAL = "pace"
SHOTS = {  # the shot as you name it, to what the data calls it, and its words
    "squash": {"drive": ("drive", "forehand straight drive"), "forehand drive": ("drive", "forehand straight drive"),
               "straight drive": ("drive", "forehand straight drive"),
               "forehand straight drive": ("drive", "forehand straight drive")},
    "tennis": {"first": ("first", "first serve"), "first serve": ("first", "first serve"),
               "second": ("second", "second serve"), "second serve": ("second", "second serve"),
               "flat": ("flat", "flat serve"), "flat serve": ("flat", "flat serve")},
}
DEFAULT_BLOCKS = 8
MIN_BLOCKS_EACH = 4  # of each kit: with 4 and 4 the block test's smallest two-sided p is 2 / 70
MIN_D = 0.5  # ASSUMED: the smallest effect worth calling, in units of your own shot-to-shot spread
LOSS = 0.10  # ASSUMED: the share of shots planned for that will not have the goal measured
MIN_SCORED_SHARE = 2.0 / 3.0  # ASSUMED: a block counts when this share of its planned shots has the goal measured
MIN_SCORED_FLOOR = 5
MAX_KIT_CHARS = 120
WARMUP_MIN = 5.0  # ASSUMED: minutes after the warm-up before the first block, for the warm-up check
ORDER_SHARE = 0.5  # ASSUMED: order explains the gap when allowing for it leaves less than this share of the gap


class PlanError(ValueError):
    """A plan that cannot be written or scored: bad options, or a plan changed after it was sealed."""


def shot_name(sport: str, shot: str) -> tuple[str, str]:
    """(the data's name, words) for the shot you named, or PlanError."""
    if sport not in SPORTS:
        raise PlanError(f"--sport must be squash or tennis, not {sport!r}")
    key = " ".join(str(shot).strip().lower().split())
    if key not in SHOTS[sport]:
        names = sorted({v[1] for v in SHOTS[sport].values()})
        raise PlanError(f"--shot {shot!r}: Ghost measures only {' or '.join(names)} for {sport} so far")
    return SHOTS[sport][key]


def kit_text(text: str, which: str) -> str:
    """A kit as you stated it: one line, printable, at most MAX_KIT_CHARS."""
    t = " ".join(str(text).split())
    if not t:
        raise PlanError(f"--{which.lower()}: say what kit {which} is (frame, strings, tension as you know them)")
    if len(t) > MAX_KIT_CHARS or not t.isprintable():
        raise PlanError(f"--{which.lower()}: one printable line of at most {MAX_KIT_CHARS} characters")
    return t


def block_order(seed: int, n_blocks: int) -> list[dict[str, Any]]:
    """The blocks in playing order: pairs of A and B, which goes first drawn from the seed, balanced (module doc)."""
    pairs = n_blocks // 2
    rng = np.random.default_rng(seed)
    n_a_first = pairs // 2 + (int(rng.integers(0, 2)) if pairs % 2 else 0)
    a_first = set(int(i) for i in rng.choice(pairs, n_a_first, replace=False))
    out, count = [], {"A": 0, "B": 0}
    for p in range(pairs):
        for kit in (("A", "B") if p in a_first else ("B", "A")):
            count[kit] += 1
            out.append({"block": f"{kit}{count[kit]}", "kit": kit, "pair": p + 1, "position": len(out) + 1})
    return out


def _seal(plan: dict[str, Any]) -> str:
    body = {k: v for k, v in plan.items() if k != "seal"}
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def auto_per_block(n_blocks: int, per_kit: int) -> int:
    return math.ceil(per_kit / (n_blocks / 2) / (1.0 - LOSS))


def make(a: str, b: str, sport: str, shot: str, goal: str = DEFAULT_GOAL, n_blocks: int = DEFAULT_BLOCKS,
         per_block: int | None = None, min_d: float = MIN_D, seed: int = 0, mock: bool = False,
         now: datetime | None = None) -> dict[str, Any]:
    """The plan, sealed (module doc)."""
    data_shot, words = shot_name(sport, shot)
    if goal not in GOALS:
        raise PlanError(f"--goal must be one of {', '.join(GOALS)}, not {goal!r}")
    if n_blocks % 2 or n_blocks < 2 * MIN_BLOCKS_EACH or n_blocks > 40:
        raise PlanError(f"--blocks must be even, from {2 * MIN_BLOCKS_EACH} to 40: with fewer than "
                        f"{MIN_BLOCKS_EACH} blocks of each kit the block test can never beat chance at 5%")
    if not (isinstance(min_d, (int, float)) and 0.1 <= float(min_d) <= 2.0):
        raise PlanError("--min-d must be from 0.1 to 2.0 (in units of your own shot-to-shot spread)")
    per_kit = stats.per_group_needed(float(min_d))
    auto = auto_per_block(n_blocks, per_kit)
    pb = auto if per_block is None else int(per_block)
    if not 5 <= pb <= 60:
        raise PlanError("--per-block must be from 5 to 60 shots")
    planned_per_kit = pb * n_blocks // 2
    min_scored = max(MIN_SCORED_FLOOR, math.ceil(pb * MIN_SCORED_SHARE))
    ka, kb = kit_text(a, "A"), kit_text(b, "B")
    if ka == kb:
        raise PlanError("kit A and kit B are stated the same: say what differs")
    blocks = block_order(int(seed), n_blocks)
    for blk in blocks:
        blk["shots"] = pb
    plan: dict[str, Any] = {
        "schema": PLAN_SCHEMA, "report_only": True, "mock": bool(mock), "label": "MOCK" if mock else "MEASURED",
        "sport": sport, "shot": data_shot, "shot_words": words, "goal": goal,
        "kit": {"A": ka, "B": kb, "label": "ASSUMED (MOCK)" if mock else "ASSUMED",
                "note": "as you stated them: Ghost measures no string tension, weight, balance or any other property "
                        "of the frame or strings"},
        "n_blocks": n_blocks, "per_block": pb, "per_block_auto": per_block is None, "seed": int(seed),
        "blocks": blocks,
        "order": "pairs of one A and one B block; within each pair the seed drew which kit goes first, with as many "
                 "pairs starting with A as with B (one more of one when the pairs are odd)",
        "min_d": float(min_d), "min_d_label": "ASSUMED",
        "gate": {"formula": "shots per kit = ceil(15.7 / d^2), 80% power at 5% two-sided for a difference of d "
                            "times your own shot-to-shot spread (fixpolicy.stats)",
                 "k": stats.GATE_K, "per_kit_needed": per_kit, "shots_needed": 2 * per_kit,
                 "planned_per_kit": planned_per_kit, "meets_gate": planned_per_kit >= per_kit,
                 "loss_assumed": LOSS, "per_block_for_gate": auto},
        "rule": {
            "score": "for each block, the mean of the goal over its shots with the goal measured; a block counts "
                     f"when at least {min_scored} of its shots have it",
            "test": "the B blocks' mean less the A blocks' (in the goal's better direction), two-sided block "
                    "permutation test over blocks, never over shots: every way of naming as many blocks B, exactly "
                    "(twice the smaller one-sided p)",
            "alpha": stats.ALPHA, "power": stats.POWER, "min_blocks_each": MIN_BLOCKS_EACH,
            "min_scored_per_block": min_scored,
            "call": "a kit is better when the block test gives p <= alpha AND both kits have at least ceil(15.7 / "
                    "d^2) shots for the d observed; the verdict is then 'B is better' or 'A is better'",
            "no_difference": "no call, and both kits have at least ceil(15.7 / min_d^2) shots: 'no difference bigger "
                             "than <noise floor>', the noise floor from your own block-to-block spread at 80% power",
            "not_enough": "otherwise 'not enough shots yet (need about N)': N from the gate, for the d observed when "
                          "the block test passed, else for min_d",
            "replicate": "every verdict needs a later session played to the same plan to confirm it: 'first session "
                         "only' until then",
            "checks": "block order (a steady drift), fatigue (the first half of the session against the second) and "
                      f"warm-up (the gap without the first pair, and the minutes after the warm-up, {WARMUP_MIN:g} "
                      "ASSUMED); the report says so when allowing for order leaves less than "
                      f"{ORDER_SHARE:g} of the gap",
            "other_goals": "the other goals are shown beside it, described and never called: plan another session "
                           "with that goal to test one",
        },
        "written_at": (now or datetime.now(timezone.utc)).isoformat(timespec="seconds"),
    }
    plan["session_yaml"] = snippet(plan)
    plan["how_to_run"] = how_to_run(plan)
    plan["seal"] = _seal(plan)
    return plan


def check(plan: Any) -> dict[str, Any]:
    """The plan, or PlanError when it is not an equiplab plan or was changed after it was sealed."""
    if not isinstance(plan, dict) or plan.get("schema") != PLAN_SCHEMA:
        raise PlanError("not an equiplab plan (python -m equiplab plan writes one)")
    if plan.get("seal") != _seal(plan):
        raise PlanError("the plan was changed after it was sealed: its SHA-256 no longer matches; score against the "
                        "plan as it was written")
    blocks = plan.get("blocks")
    if (not isinstance(blocks, list) or not blocks or plan.get("sport") not in SPORTS or plan.get("goal") not in GOALS
            or any(not isinstance(b, dict) or b.get("kit") not in ("A", "B") for b in blocks)):
        raise PlanError("the plan is sealed but not complete: write a new one with python -m equiplab plan")
    return plan


def kit_of(plan: dict[str, Any]) -> dict[str, str]:
    return {str(b["block"]): str(b["kit"]) for b in plan["blocks"]}


def snippet(plan: dict[str, Any]) -> str:
    """The session.yaml lines that name each block with its kit (module doc)."""
    n = len(plan["blocks"])
    head = [f"# Ghost equipment lab plan ({plan['sport']} {plan['shot_words']}, goal {plan['goal']}).",
            f"# Kit A: {plan['kit']['A']}",
            f"# Kit B: {plan['kit']['B']}",
            "# (as you stated them, ASSUMED: Ghost measures no string tension or frame property)",
            "# One clip per block, played in this order. Replace CLIP_FOR_<block> with that clip's file name"]
    if plan["sport"] == "squash":
        head += ["# (without the extension), or name the block in GhostCapture: its sidecar's block wins.",
                 "# Keep one target: for the whole session, so every block aims at the same box."]
    else:
        head += ["# (without the extension). Label each clip on the serve label page, then build its table into",
                 "# a folder named after its block: python -m serve table --labels <its labels> --out <session>/A1",
                 "# For the zone goal keep the same targets: zones for every block."]
    lines = head + ["blocks:"]
    for b in plan["blocks"]:
        lines.append(f"  CLIP_FOR_{b['block']}: {b['block']}    # block {b['position']} of {n}: kit {b['kit']}, "
                     f"{b['shots']} shots")
    return "\n".join(lines) + "\n"


def how_to_run(plan: dict[str, Any]) -> list[str]:
    """The session in plain steps (the words are the doc's, docs/frontier/EQUIPLAB.md)."""
    ball = "balls" if plan["sport"] == "tennis" else "ball"
    return [f"Warm up fully first, a few minutes with each kit, with the same {ball} you will play every block with.",
            f"Play the blocks in the plan's order, {plan['per_block']} {plan['shot_words']}s each, one clip per block.",
            f"Keep the same {ball}, the same target and the same feed in every block; only the kit changes.",
            "Swap the kit between blocks, not inside one; take the same short rest at each swap.",
            "Score it: python -m equiplab score <plan.json> <session folder>. Play the same plan again on another "
            "day to confirm the verdict."]


__all__ = ["DEFAULT_BLOCKS", "GOALS", "LOSS", "MIN_BLOCKS_EACH", "MIN_D", "ORDER_SHARE", "PLAN_SCHEMA", "PlanError",
           "SPORTS", "WARMUP_MIN", "auto_per_block", "block_order", "check", "kit_of", "make", "shot_name", "snippet"]
