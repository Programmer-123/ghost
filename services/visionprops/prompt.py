"""The proposal prompt, the reply's JSON schema, and the parser that turns a reply into proposals. Owner: aryan.

Claude is shown a strip of skeleton key frames and asked for AT MOST three instruments, each in discovery's
instrument format (`def instrument(swing, watch, sound=None)`, numpy and math only), with a one-sentence rationale
and the fault it names. The reply is JSON: {"proposals": [{"name", "fault", "rationale", "outcome", "code"}]}.

The parser only reads text. It never runs code: every item it accepts goes to discovery's registry and sandbox
(pipeline.py), where a bad CODE is still logged as a refused proposal. An item with bad FIELDS (missing code, an
unknown outcome, a rationale of more than one sentence, too long) is not a proposal: it is dropped before anything
is logged and the drop is reported with its reason, as discovery's make_instrument treats bad fields. Items past
the third are dropped the same way.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from coach.analysis import MAX_CODE_CHARS
from discovery.tools import EXAMPLE
from model.data import OUTCOMES
from visionprops.errors import ParseError

MAX_PROPOSALS = 3
LIMITS = {"name": 80, "fault": 300, "rationale": 600}
SENTENCE_BREAK = re.compile(r"[.!?]+\s+\S")       # the same rule as coach.numbers.cue_problems

SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"proposals": {"type": "array", "items": {
        "type": "object",
        "properties": {"name": {"type": "string"}, "fault": {"type": "string"}, "rationale": {"type": "string"},
                       "outcome": {"type": "string", "enum": list(OUTCOMES)}, "code": {"type": "string"}},
        "required": ["name", "fault", "rationale", "outcome", "code"], "additionalProperties": False}}},
    "required": ["proposals"],
    "additionalProperties": False,
}

PROMPT = """These pictures are key frames of ONE squash forehand drive, drawn from its tracked skeleton: the \
player's joints and bones in orange, the time of each frame from contact written at the top. They are drawn by \
code from the measured skeleton; there is no video.

Look for something about the movement that a fixed list of measurements could miss, for example the order or \
timing in which two joints move, or one body part finishing before another. Turn each observation into an \
instrument: a small pure Python function of the swing's arrays that returns one number.

Rules:
- Propose AT MOST three instruments.
- Each instrument is Python source defining `def instrument(swing, watch, sound=None)`, using numpy (with \
numpy.fft and numpy.linalg) and math only. No files, no other imports, no global state, no classes.
- swing["times"] is (n,) seconds, 0 at contact. swing["joints"] is (n, 33, 3) metres, hip-centred, y up, \
MediaPipe pose order (11/12 shoulders, 13/14 elbows, 15/16 wrists, 19/20 index knuckles, 23/24 hips; even = \
right). swing["contact"] is the contact row and swing["hand"] is "right" or "left". watch and sound may be None.
- Give each one a short name, the fault it names, ONE sentence of rationale in plain words, and the outcome it \
is about: one of OUTCOMES_HERE.
- Do not write any number in the rationale or the fault. You have measured nothing: the code computes every \
value, and a gate fixed in advance, on hits you never see, decides whether an instrument tells us anything.

Reply with JSON only: {"proposals": [{"name": ..., "fault": ..., "rationale": ..., "outcome": ..., "code": ...}]}

An example of the code format:
EXAMPLE_HERE"""


def prompt_text() -> str:
    """The proposal prompt, with the outcomes and discovery's example instrument filled in."""
    return PROMPT.replace("OUTCOMES_HERE", ", ".join(OUTCOMES)).replace("EXAMPLE_HERE", EXAMPLE)


@dataclass(frozen=True)
class Proposal:
    """One accepted item, exactly as it will be logged."""
    name: str
    fault: str
    rationale: str
    outcome: str
    code: str


@dataclass(frozen=True)
class Parsed:
    """What the parser made of one reply."""
    proposals: tuple[Proposal, ...]
    dropped: tuple[tuple[int, str], ...]      # (item number from 1, why it is not a proposal)


def _json_part(text: str) -> Any:
    """The reply's JSON: the whole text, or the first fenced or braced block in it."""
    candidates = [text.strip()]
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if fence:
        candidates.append(fence.group(1).strip())
    first, last = text.find("{"), text.rfind("}")
    if 0 <= first < last:
        candidates.append(text[first:last + 1])
    for c in candidates:
        try:
            return json.loads(c)
        except ValueError:
            continue
    raise ParseError("the reply is not JSON: nothing was proposed and nothing was logged")


def _field(item: dict[str, Any], key: str) -> str:
    value = item.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{key} is missing or not text")
    text = " ".join(value.split())
    if key in LIMITS and len(text) > LIMITS[key]:
        raise ValueError(f"{key} has {len(text)} characters; the limit is {LIMITS[key]}")
    return text


def parse_item(item: Any) -> Proposal:
    """One item, or ValueError saying why it is not a proposal."""
    if not isinstance(item, dict):
        raise ValueError("the item is not an object")
    name, fault, rationale = _field(item, "name"), _field(item, "fault"), _field(item, "rationale")
    if SENTENCE_BREAK.search(rationale):
        raise ValueError("the rationale must be one sentence")
    outcome = item.get("outcome")
    if outcome not in OUTCOMES:
        raise ValueError(f"outcome must be one of {', '.join(OUTCOMES)}")
    code = item.get("code")
    if not isinstance(code, str) or not code.strip():
        raise ValueError("code is missing")
    if len(code) > MAX_CODE_CHARS:
        raise ValueError(f"the code has {len(code)} characters; the limit is {MAX_CODE_CHARS}")
    return Proposal(name=name, fault=fault, rationale=rationale, outcome=str(outcome), code=code)


def parse_reply(text: Any) -> Parsed:
    """The proposals in one reply (at most three) and the items dropped with their reasons."""
    if not isinstance(text, str) or not text.strip():
        raise ParseError("the reply is empty: nothing was proposed and nothing was logged")
    data = _json_part(text)
    items = data.get("proposals") if isinstance(data, dict) else data
    if not isinstance(items, list):
        raise ParseError('the reply has no "proposals" list: nothing was proposed and nothing was logged')
    kept: list[Proposal] = []
    dropped: list[tuple[int, str]] = []
    for k, item in enumerate(items, start=1):
        if len(kept) >= MAX_PROPOSALS:
            dropped.append((k, f"the prompt allows at most {MAX_PROPOSALS} proposals"))
            continue
        try:
            kept.append(parse_item(item))
        except ValueError as exc:
            dropped.append((k, str(exc)))
    return Parsed(proposals=tuple(kept), dropped=tuple(dropped))


__all__ = ["MAX_PROPOSALS", "PROMPT", "Parsed", "Proposal", "SCHEMA", "parse_item", "parse_reply", "prompt_text"]
