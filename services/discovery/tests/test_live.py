"""The live loop on a stubbed client: tools wired, numbers checked, no real API call ever. All MOCK. Owner: aryan."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from coach.session_agent import MODEL
from discovery import live
from discovery.tests.conftest import Setup


class _Block:
    def __init__(self, text: str) -> None:
        self.type, self.text = "text", text


class _Message:
    def __init__(self, text: str, tool_use: bool) -> None:
        self.content = [_Block(text)] if text else []
        self.stop_reason = "tool_use" if tool_use else "end_turn"
        self.usage = None
        self.model = "stub"


class _Stream:
    def __init__(self, message: _Message) -> None:
        self.message = message

    def __iter__(self):
        return iter(())

    def get_final_message(self) -> _Message:
        return self.message


class _Runner:
    """Plays one pass of scripted turns. A turn is (tool calls, text); the calls run through the real tools."""

    def __init__(self, kw: dict[str, Any], turns: list[tuple[list[tuple[str, dict[str, Any]]], str]],
                 seen: list[Any]) -> None:
        self.tools = {t.name: t for t in kw["tools"]}
        self.turns = turns
        self.pending: list[tuple[str, dict[str, Any]]] = []
        self.seen = seen

    def __iter__(self):
        for calls, text in self.turns:
            self.pending = calls
            yield _Stream(_Message(text, bool(calls)))

    def generate_tool_call_response(self) -> dict[str, Any]:
        content = []
        for name, given in self.pending:
            try:
                content.append({"type": "tool_result", "content": self.tools[name].call(given)})
            except Exception as exc:  # noqa: BLE001 - the SDK turns a ToolError into an error result
                self.seen.append(str(exc))
                content.append({"type": "tool_result", "content": str(exc), "is_error": True})
        return {"role": "user", "content": content}


class StubClient:
    """Stands in for anthropic.Anthropic(): one scripted pass per call of tool_runner."""

    def __init__(self, passes: list[list[Any]]) -> None:
        self.passes = list(passes)
        self.calls: list[dict[str, Any]] = []
        self.errors: list[str] = []
        stub = self

        class _Messages:
            @staticmethod
            def tool_runner(**kw: Any) -> _Runner:
                stub.calls.append(kw)
                return _Runner(kw, stub.passes.pop(0), stub.errors)

        self.beta = type("Beta", (), {"messages": _Messages})()


def _proposal(s: Setup, role: str) -> dict[str, Any]:
    ins = s.scripted(role).instrument
    return {"name": ins.name, "description": ins.description, "hypothesis": ins.hypothesis,
            "outcome": ins.outcome, "code": ins.code}


def test_a_scripted_run_logs_its_proposals_and_says_the_gate_decided(tmp_path: Path) -> None:
    s = Setup(tmp_path, budget=3)
    true, noise = _proposal(s, "true_swing"), _proposal(s, "noise_sound")
    client = StubClient([[
        ([("describe_data", {})], "Looking at the data."),
        ([("try_instrument", {"code": true["code"]})], ""),
        ([("propose_instrument", true), ("propose_instrument", noise)], ""),
        ([("registry_summary", {})], ""),
        ([], f"I proposed 2 instruments on {s.day.n} hits; the gate screened one in. [MOCK]"),
    ]])
    log = live.run_live(s.tools, client)
    assert [p["name"] for p in s.registry.proposals()] == [true["name"], noise["name"]]
    assert log["proposals_made"] == 2 and log["proposals_left"] == 1 and not log["unsourced_numbers"]
    assert log["label"] == "MOCK" and log["report_only"] is True and "only proposed" in log["decided_by"]
    assert client.calls[0]["model"] == MODEL and {t.name for t in client.calls[0]["tools"]} == {
        "describe_data", "try_instrument", "propose_instrument", "registry_summary"}
    assert all(c["tool"] for c in log["tool_calls"]) and len(log["tool_calls"]) == 5


def test_a_number_no_tool_returned_is_caught_and_the_summary_written_again(tmp_path: Path) -> None:
    s = Setup(tmp_path, budget=1)
    client = StubClient([
        [([("describe_data", {})], ""), ([], "The wrist lag adds 0.73 m/s of launch speed.")],
        [([], "I proposed nothing; confirmation is still to come.")],
    ])
    log = live.run_live(s.tools, client)
    assert log["retried"] is True and log["summary_withheld"] is False and len(client.calls) == 2
    assert "0.73" not in log["summary"]
    assert "0.73" in client.calls[1]["messages"][-1]["content"]


def test_a_summary_that_still_invents_a_number_is_withheld(tmp_path: Path) -> None:
    s = Setup(tmp_path, budget=1)
    client = StubClient([[([], "It adds 0.73 m/s.")], [([], "Still 0.73 m/s.")]])
    log = live.run_live(s.tools, client)
    assert log["summary_withheld"] is True and log["unsourced_numbers"]
    assert log["summary"] == "" and log["withheld_summary"]["text"] == "Still 0.73 m/s."
    assert log["withheld_summary"]["label"].startswith("WITHHELD")


def test_a_number_claude_typed_into_a_proposal_does_not_come_back_as_sourced(tmp_path: Path) -> None:
    # the reviewer's launder probe: the number rides out in propose_instrument's and registry_summary's echo
    s = Setup(tmp_path, budget=3)
    ins = s.scripted("noise_skeleton").instrument
    call = {"name": "elbow snap", "description": "elbow snap; expected to add 3.7 m/s to launch speed",
            "hypothesis": ins.hypothesis, "outcome": ins.outcome, "code": ins.code}
    final = "Summary: the elbow snap adds 3.7 m/s to launch speed (MOCK)."
    client = StubClient([[([("propose_instrument", call)], ""), ([("registry_summary", {})], ""), ([], final)],
                         [([], final)]])
    log = live.run_live(s.tools, client)
    assert log["unsourced_numbers"] and "3.7" in log["unsourced_numbers"][0]
    assert log["summary_withheld"] is True and log["retried"] is True and log["summary"] == ""
    assert "3.7" in log["withheld_summary"]["text"]


def test_quotable_drops_every_field_claude_wrote_at_every_depth() -> None:
    result = {"name": "a 3.7", "proposals_left": 2, "reason": "same as 'a 3.7'", "first_error": "ValueError: 9.1",
              "rows": [{"proposal": 1, "name": "x 4.4", "description": "d 5.5", "hypothesis": "h 6.6",
                        "code": "return 7.7", "status": "screened_out"}], "example": "def instrument(): 8.8"}
    assert live.quotable(result) == {"proposals_left": 2, "rows": [{"proposal": 1, "status": "screened_out"}]}


def test_bad_tool_input_goes_back_to_claude_and_logs_nothing(tmp_path: Path) -> None:
    s = Setup(tmp_path, budget=2)
    bad = {**_proposal(s, "true_swing"), "outcome": "ball_speed"}
    client = StubClient([[([("propose_instrument", bad)], ""), ([], "Nothing was logged.")]])
    log = live.run_live(s.tools, client)
    assert not s.registry.proposals() and client.errors and "outcome" in client.errors[0]
    assert log["tool_calls"][0]["error"]


def test_the_live_module_never_builds_a_client_when_one_is_given(tmp_path: Path, monkeypatch) -> None:
    def boom() -> None:
        raise AssertionError("make_client must not be called in a test")

    monkeypatch.setattr(live, "make_client", boom)
    s = Setup(tmp_path, budget=1)
    live.run_live(s.tools, StubClient([[([], "Done.")]]))
    with pytest.raises(AssertionError):
        live.run_live(s.tools, None)
