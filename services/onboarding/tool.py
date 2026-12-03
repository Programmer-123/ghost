"""suggest_next_block: a coach tool, declared here and wired in nowhere, that names the block to play next. Owner: aryan.

The declaration follows the repo's tool style (proshape/tools.py TOOL_SPECS: name, description, input_schema).
It is NOT imported by the coach, the trial runner or anything else outside services/onboarding/ (a test checks
the whole services tree). Given the session's hits so far, it runs the decision-focused policy of
onboarding/policies.py one block ahead and returns:

    block                       the block to play next
    expected_information_gain   bits about which fix is best for each of the four trial faults (late, early,
                                open, closed); PREDICTED (by the Bayesian linear regression), MOCK on made-up hits
    runner_up                   the next best block, with its gain
    reason                      one line in plain words
    report_only                 always true: the tool suggests, it never changes the plan

    from onboarding.tool import SUGGEST_NEXT_BLOCK, suggest_next_block
    suggest_next_block(table)                                  # table: coach.hits.HitTable of the session so far
    suggest_next_block(table, remaining_blocks=["late", "open"])
"""

from __future__ import annotations

from typing import Any

from coach.hits import HitTable
from model.data import FEATURES, ModelDataError, dataset
from onboarding.bayes import MC, BayesError
from onboarding.engine import OUTCOMES
from onboarding.plan import FAULTS, PLAN, PlanError, wall_target
from onboarding.policies import Planner, cards_from

SUGGEST_NEXT_BLOCK: dict[str, Any] = {
    "name": "suggest_next_block",
    "description": (
        "Which block of the data-day plan to play next so that the advice for this new player can be trusted "
        "sooner. Reads the session's hits so far and returns the block, its expected information gain in bits "
        "about which fix is best for each of the four trial faults (late, early, open, closed), the runner-up "
        "block and a one-line reason. The gain is PREDICTED by a Bayesian linear regression on the hits so far "
        "(MOCK on made-up hits). Report only: quote it, never change the plan with it."),
    "input_schema": {
        "type": "object",
        "properties": {
            "remaining_blocks": {
                "type": "array", "items": {"type": "string", "enum": list(PLAN)}, "uniqueItems": True,
                "description": "The plan's blocks not played yet. Leave out to use every plan block the session "
                               "has not played."},
        },
        "additionalProperties": False,
    },
}


class SuggestError(ValueError):
    """The session so far can't support a suggestion, or the blocks asked about don't fit the plan."""


def _gain(value: float, label: str) -> dict[str, Any]:
    return {"value": round(float(value), 3), "unit": "bits", "label": label}


def suggest_next_block(table: HitTable, remaining_blocks: list[str] | None = None, seed: int = 0,
                       mc: MC = MC()) -> dict[str, Any]:
    """The block to play next, its expected information gain about the best fix per trial fault, the runner-up
    and a one-line reason. Every number is labelled; the result always carries "report_only": true."""
    label = "MOCK" if table.mock else "PREDICTED"
    try:
        ds = dataset(table, features=FEATURES, outcomes=OUTCOMES)
    except ModelDataError as exc:
        raise SuggestError(f"the session has too few clean drives with every feature and a wall point to plan "
                           f"from ({exc}); play the warm-up block first") from exc
    cards = cards_from(ds)
    played = list(cards)
    if remaining_blocks is None:
        remaining = [b for b in PLAN if b not in played]
    else:
        remaining = list(remaining_blocks)
        unknown = [b for b in remaining if b not in PLAN]
        again = [b for b in remaining if b in played]
        if unknown:
            raise SuggestError(f"{', '.join(unknown)} {'is' if len(unknown) == 1 else 'are'} not a block of the plan "
                               f"({', '.join(PLAN)})")
        if again:
            raise SuggestError(f"{', '.join(again)} {'has' if len(again) == 1 else 'have'} been played already; a "
                               "block is played once")
        if len(set(remaining)) != len(remaining):
            raise SuggestError("remaining_blocks names a block twice")
    base = {"label": label, "mock": bool(table.mock), "report_only": True, "hits_so_far": int(ds.n),
            "blocks_played": played,
            "method": "decision-focused (onboarding/policies.py): Bayesian linear regression on the hits so far, "
                      "one block ahead"}
    if not remaining:
        return {**base, "block": None, "expected_information_gain": None, "runner_up": None,
                "reason": "Every block of the plan has been played."}
    try:
        planner = Planner(target=wall_target(table.geometry), mc=mc)
        scores, detail = planner.scores("decision-focused", played, cards, remaining, seed)
    except (BayesError, PlanError) as exc:
        raise SuggestError(f"can't plan from this session yet: {exc}") from exc
    ranked = sorted(remaining, key=lambda b: (-scores[b], remaining.index(b)))
    best = ranked[0]
    runner = ranked[1] if len(ranked) > 1 else None
    entropy = float(sum(detail.get("entropy_now_bits", {}).values()))
    faults = ", ".join(FAULTS[:-1]) + " and " + FAULTS[-1]
    if detail.get("certain"):
        reason = (f"The regression already agrees on the best fix for {faults} contact on every draw, so no block "
                  f"is expected to change it; {best} is simply the plan's next block.")
    elif runner is None:
        reason = f"{best} is the only block left; it is expected to add {scores[best]:.2f} bits."
    else:
        reason = (f"Playing {best} next is expected to tell us most about which fix is best for {faults} contact "
                  f"({scores[best]:.2f} bits), more than {runner} ({scores[runner]:.2f} bits).")
    return {**base, "block": best, "expected_information_gain": _gain(scores[best], label),
            "runner_up": None if runner is None else {"block": runner,
                                                      "expected_information_gain": _gain(scores[runner], label)},
            "reason": reason, "decision_entropy_now": _gain(entropy, label)}


__all__ = ["SUGGEST_NEXT_BLOCK", "SuggestError", "suggest_next_block"]
