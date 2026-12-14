"""The prompt and the parser: at most three proposals, bad items dropped before logging, never run. Owner: aryan."""

from __future__ import annotations

import json

import pytest

from model.data import OUTCOMES
from visionprops import prompt, stub
from visionprops.errors import ParseError
from visionprops.tests.conftest import canary_in

ITEM = {"name": "n", "fault": "f", "rationale": "One sentence.", "outcome": OUTCOMES[0],
        "code": "def instrument(swing, watch, sound=None):\n    return 1.0\n"}


def _reply(items):
    return json.dumps({"proposals": items})


def test_the_prompt_asks_for_at_most_three_and_no_numbers():
    text = prompt.prompt_text()
    assert "AT MOST three" in text and "Do not write any number" in text
    assert "def instrument(swing, watch, sound=None)" in text
    assert all(o in text for o in OUTCOMES)
    assert prompt.SCHEMA["properties"]["proposals"]["items"]["required"] == ["name", "fault", "rationale",
                                                                             "outcome", "code"]


def test_the_stub_replies_parse(tmp_path):
    client = stub.StubClient(canary_in(tmp_path))
    counts = []
    for reply in client.replies:
        parsed = prompt.parse_reply(_reply([c.item for c in reply]))
        counts.append((len(parsed.proposals), len(parsed.dropped)))
    assert counts == [(3, 0), (3, 0), (1, 1)]


def test_a_fourth_proposal_is_dropped():
    items = [dict(ITEM, name=f"n{k}") for k in range(4)]
    parsed = prompt.parse_reply(_reply(items))
    assert [p.name for p in parsed.proposals] == ["n0", "n1", "n2"]
    assert parsed.dropped == ((4, "the prompt allows at most 3 proposals"),)


@pytest.mark.parametrize("change, why", [
    ({"code": ""}, "code is missing"),
    ({"outcome": "spin"}, "outcome must be one of"),
    ({"rationale": "One. Two."}, "one sentence"),
    ({"name": "x" * 81}, "limit is 80"),
    ({"fault": None}, "fault is missing"),
])
def test_bad_fields_are_dropped_with_the_reason(change, why):
    parsed = prompt.parse_reply(_reply([dict(ITEM, **change), ITEM]))
    assert len(parsed.proposals) == 1
    assert parsed.dropped[0][0] == 1 and why in parsed.dropped[0][1]


@pytest.mark.parametrize("text", ["", "   ", "no json here", '{"other": []}', "[1, 2"])
def test_a_reply_that_is_not_proposals_is_refused(text):
    with pytest.raises(ParseError):
        prompt.parse_reply(text)


def test_fenced_json_is_read():
    parsed = prompt.parse_reply("Here you are:\n```json\n" + _reply([ITEM]) + "\n```\n")
    assert len(parsed.proposals) == 1 and parsed.proposals[0].code == ITEM["code"]


def test_numbers_inside_a_float_do_not_split_the_sentence():
    parsed = prompt.parse_reply(_reply([dict(ITEM, rationale="It adds 3.7 m/s to the ball.")]))
    assert len(parsed.proposals) == 1
