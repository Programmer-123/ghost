"""The AI-model coach adapter: writes prompts to files and reads replies from files. No API call, no key, no network.
Owner: aryan.

aryan runs any model he likes on his own machine: `python -m plantfault prompt` writes one prompt file per batch of
trials; he pastes each into the model (or sends it with his own script) and saves each reply as a text file; then
`python -m plantfault parse` turns the replies into one answer file for the scorer. The prompt holds only the
coach-facing deck (no truth). The reply must contain a JSON list of answers in the answers.py format; text around
it is ignored. The model's gains are PREDICTED; the swings are MOCK.
"""

from __future__ import annotations

import json
import re
from typing import Any

from plantfault import faults
from plantfault import params as P

BATCH = 25


def prompt(coach_deck: dict[str, Any], start: int = 0, size: int = BATCH) -> str:
    """The prompt for trials start .. start + size - 1 of the deck."""
    trials = coach_deck["trials"][start:start + size]
    if not trials:
        raise P.PlantError(f"the deck has {len(coach_deck['trials'])} trials; there is no batch at {start}")
    nr = coach_deck["normal_ranges"]
    lines = [
        "You are a squash coach taking a test on SIMULATED swings (MOCK data). Each trial is one forehand drive by "
        "a different simulated player. For each trial, name the ONE fault that matters most (or none), choose ONE "
        "fix, predict the gain of that fix, and say how sure you are that the fault is right.",
        "",
        f"Score rule: {coach_deck['score_rule']}. Gains are in {coach_deck['score_unit']} and may be negative "
        "(a fix the swing does not need makes it worse).",
        "",
        "Faults (name exactly one):",
        *[f"- {k}: {v}" for k, v in coach_deck["faults"].items()],
        "",
        "Fixes (choose exactly one):",
        *[f"- {k}: {v}" for k, v in coach_deck["fixes"].items()],
        "",
        "Features, with the normal range of fault-free swings (mean, sd; 5th to 95th percentile):",
        *[f"- {k}: {text}. Normal {nr[k]['mean']} (sd {nr[k]['sd']}); {nr[k]['p5']} to {nr[k]['p95']}"
          for k, text in coach_deck["features"].items()],
        "",
        "Trials:",
        *[f"{t['trial_id']}: " + ", ".join(f"{k}={v}" for k, v in t["features"].items()) for t in trials],
        "",
        "Reply with a JSON list only, one object per trial, in this form:",
        '[{"trial_id": "' + trials[0]["trial_id"] + '", "fault": "' + faults.NAMES[0] + '", "fix": "'
        + P.FIXES[0] + '", "predicted_gain": 2.0, "unit": "pts", "confidence": 0.6}]',
    ]
    return "\n".join(lines) + "\n"


def batches(coach_deck: dict[str, Any], size: int = BATCH) -> list[str]:
    return [prompt(coach_deck, i, size) for i in range(0, len(coach_deck["trials"]), size)]


def parse_reply(text: str) -> list[dict[str, Any]]:
    """The answers in one reply: the outermost JSON list in the text (code fences and prose are ignored)."""
    start, end = text.find("["), text.rfind("]")
    if start < 0 or end <= start:
        raise P.PlantError("the reply holds no JSON list of answers; ask the model to reply with the JSON list only")
    body = re.sub(r",\s*([\]}])", r"\1", text[start:end + 1])  # forgive trailing commas
    try:
        rows = json.loads(body)
    except json.JSONDecodeError as e:
        raise P.PlantError(f"the reply's JSON list can't be read ({e}); fix it by hand or ask again") from None
    if not isinstance(rows, list) or not all(isinstance(r, dict) for r in rows):
        raise P.PlantError("the reply's JSON must be a list of answer objects")
    return [r | {"unit": r.get("unit", P.SCORE_UNIT)} for r in rows]


def answer_file(replies: list[str], coach: str, run: str, deck_id: str) -> dict[str, Any]:
    """One answer file (answers.py's JSON form) from every reply's text, for answers.parse to check."""
    rows: list[dict[str, Any]] = []
    for text in replies:
        rows += parse_reply(text)
    return {"coach": coach, "run": run, "deck_id": deck_id, "label": P.PREDICTED, "report_only": True,
            "answers": rows}


__all__ = ["BATCH", "answer_file", "batches", "parse_reply", "prompt"]
