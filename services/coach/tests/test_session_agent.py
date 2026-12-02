"""The coach agent's loop with a stubbed client: no API key, no network, no real API calls.

FakeClient stands in for anthropic.Anthropic. Its tool_runner returns a FakeRunner that plays
a script of assistant replies as streams with the same event shapes the SDK's streaming tool
runner yields (text deltas, content_block_start/stop, get_final_message), and runs the real
tools through their SDK wrappers when asked for the tool results, as the SDK runner does.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx2 as httpx
import anthropic
import pytest
from anthropic.lib.tools import ToolError

from coach import trial_log
from coach.hits import load_mock
from coach.session_agent import MODEL, SYSTEM_PROMPT, SessionAgent, TextGate
from coach.numbers import AllowedNumbers
from coach.tools import PREDICTIONS_FILE, ToolContext

LATE = [f"mock-2026-12-05-{i:03d}" for i in range(9, 17)]


# ---- the stub ------------------------------------------------------------------------------

def text(t: str) -> SimpleNamespace:
    return SimpleNamespace(type="text", text=t)


_ids = iter(range(1, 10_000))


def tool(name: str, **inp: Any) -> SimpleNamespace:
    return SimpleNamespace(type="tool_use", id=f"toolu_{next(_ids):04d}", name=name, input=inp)


def reply(*blocks: SimpleNamespace, stop: str | None = None, broken: bool = False) -> dict[str, Any]:
    if stop is None:
        stop = "tool_use" if any(b.type == "tool_use" for b in blocks) else "end_turn"
    return {"blocks": list(blocks), "stop": stop, "broken": broken}


class FakeStream:
    def __init__(self, step: dict[str, Any], chunk: int = 9) -> None:
        self.step, self.chunk = step, chunk

    def __iter__(self):
        for b in self.step["blocks"]:
            yield SimpleNamespace(type="content_block_start", content_block=b)
            if b.type == "text":
                for i in range(0, len(b.text), self.chunk):
                    yield SimpleNamespace(type="text", text=b.text[i:i + self.chunk], snapshot=b.text[:i + self.chunk])
            elif self.step["broken"]:
                raise ValueError("Unable to parse tool parameter JSON from model.")
            yield SimpleNamespace(type="content_block_stop", content_block=b)
        yield SimpleNamespace(type="message_stop")

    def get_final_message(self) -> SimpleNamespace:
        usage = SimpleNamespace(input_tokens=1000, output_tokens=100, cache_creation_input_tokens=0,
                                cache_read_input_tokens=800)
        return SimpleNamespace(content=self.step["blocks"], stop_reason=self.step["stop"], usage=usage, model=MODEL)


class FakeRunner:
    def __init__(self, steps: list[dict[str, Any]], tools: list[Any]) -> None:
        self.steps = steps
        self.tools = {t.name: t for t in tools}
        self.cached: dict[str, Any] | None = None
        self.current: dict[str, Any] | None = None
        self.tool_runs = 0

    def __iter__(self):
        for step in self.steps:
            self.cached, self.current = None, step
            yield FakeStream(step)
            if step["stop"] != "tool_use":
                return
            self.generate_tool_call_response()  # the SDK runner asks too; the cache stops a second run

    def generate_tool_call_response(self) -> dict[str, Any] | None:
        if self.cached is not None:
            return self.cached
        uses = [b for b in self.current["blocks"] if b.type == "tool_use"]
        if not uses:
            return None
        results = []
        for b in uses:
            self.tool_runs += 1
            try:
                results.append({"type": "tool_result", "tool_use_id": b.id, "content": self.tools[b.name].call(b.input)})
            except ToolError as exc:
                results.append({"type": "tool_result", "tool_use_id": b.id, "content": exc.content, "is_error": True})
            except Exception as exc:  # what the SDK does with any other exception
                results.append({"type": "tool_result", "tool_use_id": b.id, "content": repr(exc), "is_error": True})
        self.cached = {"role": "user", "content": results}
        return self.cached


class FakeClient:
    """client.beta.messages.tool_runner(...) plays one scripted pass per call."""

    def __init__(self, *passes: list[dict[str, Any]], error: Exception | None = None) -> None:
        self.passes = list(passes)
        self.calls: list[dict[str, Any]] = []
        self.runners: list[FakeRunner] = []
        self.error = error
        self.beta = SimpleNamespace(messages=SimpleNamespace(tool_runner=self._tool_runner))

    def _tool_runner(self, **kwargs: Any) -> FakeRunner:
        self.calls.append({**kwargs, "messages": json.loads(json.dumps(kwargs["messages"], default=_plain))})
        if self.error is not None:
            raise self.error
        runner = FakeRunner(self.passes.pop(0), kwargs["tools"])
        self.runners.append(runner)
        return runner


def _plain(o: Any) -> Any:
    return vars(o) if isinstance(o, SimpleNamespace) else str(o)


def make_agent(tmp_path: Path, client: FakeClient, record: bool = True) -> SessionAgent:
    ctx = ToolContext(table=load_mock(), trials_dir=tmp_path / "trials", players_dir=tmp_path / "players",
                      clock=lambda: datetime(2026, 12, 5, 10, 30, tzinfo=timezone.utc))
    return SessionAgent(ctx=ctx, client=client, record=record, runs_dir=tmp_path / "runs")


def run(agent: SessionAgent, message: str = "Coach the late block.") -> list[dict[str, Any]]:
    return list(agent.run_turn(message))


def kinds(events: list[dict[str, Any]]) -> list[str]:
    return [e["type"] for e in events]


def shown_text(events: list[dict[str, Any]]) -> str:
    """The text the browser shows after applying retracts."""
    shown: list[dict[str, Any]] = []
    for e in events:
        if e["type"] == "text":
            shown.append(e)
        elif e["type"] == "retract":
            shown = [] if e["scope"] == "turn" else [s for s in shown if s["msg"] != e["msg"]]
    return "".join(e["text"] for e in shown)


# The scripted coaching turn. Its numbers are ones the tools return for the MOCK late block: the
# change back to the Normal block's shoulder turn, its PREDICTED gain and its 5-ball retest range.
GOOD_FINAL = ("In the late block you turned your shoulders less at contact than in your Normal block, so the "
              "ball drifted across. Turning 10.4 degrees more, back to your Normal, should land it 84 cm closer: "
              "between 39 and 110 cm on a 5-ball retest. "
              "These hits are MOCK data.\nCue: Keep your chest turned to the side wall through contact.")


def coaching_pass(final: str = GOOD_FINAL, log: bool = True) -> list[dict[str, Any]]:
    steps = [
        reply(text("Let me look at the late block."), tool("find_smallest_fix", hit_ids=LATE)),
        reply(tool("simulate", hit_id=LATE[1], change="turn_shoulders_more", size=10.4)),
    ]
    if log:
        steps.append(reply(tool("log_prediction", hit_ids=LATE, fix="turn_shoulders_more", size=10.4,
                                hypothesis="Turning back to Normal should bring the ball 84 cm closer")))
    steps += [
        reply(tool("show", view="both", hit_id=LATE[1], caption="Hold the turn through contact",
                   fix="turn_shoulders_more", size=10.4)),
        reply(text(final)),
    ]
    return steps


# ---- a normal turn --------------------------------------------------------------------------

def test_a_coaching_turn_streams_tools_text_and_cue(tmp_path: Path) -> None:
    client = FakeClient(coaching_pass())
    agent = make_agent(tmp_path, client)
    events = run(agent)

    assert kinds(events)[:3] == ["session", "turn", "text"]
    assert [e["name"] for e in events if e["type"] == "tool_result"] == [
        "find_smallest_fix", "simulate", "log_prediction", "show"]
    assert kinds(events).count("tool_call") == 4
    show = next(e for e in events if e["type"] == "show")
    assert show["display"]["wall"]["predicted"]["label"] == "PREDICTED"
    assert next(e for e in events if e["type"] == "cue")["cue"] == "Keep your chest turned to the side wall through contact."
    assert "Cue:" not in shown_text(events)  # the cue is never shown as reply text
    assert "Turning 10.4 degrees more" in shown_text(events)
    done = events[-1]
    assert done["type"] == "done" and done["ok"] and not done["retried"] and done["declined"] is False
    assert done["tool_calls"] == 4 and len(done["prediction_ids"]) == 1
    assert done["usage"]["input_tokens"] == 5000 and done["usage"]["cache_read_input_tokens"] == 4000
    assert sum(r.tool_runs for r in client.runners) == 4  # every tool ran exactly once
    assert trial_log.verify_chain(tmp_path / "trials" / PREDICTIONS_FILE) == 1


def test_the_request_follows_the_plan_settings(tmp_path: Path) -> None:
    client = FakeClient(coaching_pass())
    run(make_agent(tmp_path, client))
    kw = client.calls[0]
    assert kw["model"] == "claude-opus-5-5" and kw["stream"] is True and kw["thread"] is False
    assert kw["betas"] == ["server-side-fallback-2026-07-01"] and kw["fallbacks"] == "default"
    assert kw["output_config"] == {"effort": "high"} and kw["system"] == SYSTEM_PROMPT
    assert "thinking" not in kw  # adaptive thinking is the model's default
    assert [t.name for t in kw["tools"]] == ["get_session", "get_swing", "get_history", "find_smallest_fix",
                                             "simulate", "show", "log_prediction", "compare_retest", "remember"]
    assert all(t.to_dict()["eager_input_streaming"] is True for t in kw["tools"])


def test_history_carries_over_to_the_next_turn(tmp_path: Path) -> None:
    client = FakeClient(coaching_pass(), [reply(text("Hit five more balls and I will score it."))])
    agent = make_agent(tmp_path, client)
    run(agent)
    events = run(agent, "What now?")
    assert kinds(events)[0] == "turn"  # the session event comes once
    sent = client.calls[1]["messages"]
    assert sent[0]["content"] == "Coach the late block." and sent[-1]["content"] == "What now?"
    assert [m["role"] for m in sent] == ["user"] + ["assistant", "user"] * 4 + ["assistant", "user"]
    assert events[-1]["declined"] is None  # no fix search this turn, so not a decline


# ---- the number checker -----------------------------------------------------------------------

def test_an_unsourced_number_is_never_shown_and_one_retry_fixes_it(tmp_path: Path) -> None:
    bad = GOOD_FINAL.replace("84 cm closer", "73.25 cm closer")
    retry = [reply(text(GOOD_FINAL))]
    client = FakeClient(coaching_pass(bad), retry)
    events = run(make_agent(tmp_path, client))

    first_pass = [e for e in events[: kinds(events).index("retract")] if e["type"] == "text"]
    assert not any("73.25" in e["text"] for e in first_pass)
    assert not any("MOCK data" in e["text"] for e in first_pass)  # nothing after the failing sentence
    assert "73.25" not in shown_text(events) and "84 cm closer" in shown_text(events)
    retry_msg = client.calls[1]["messages"][-1]["content"]
    assert "73.25" in retry_msg and "Do not call log_prediction again" in retry_msg
    done = events[-1]
    assert done["ok"] and done["retried"] and done["caught_unsourced"] == ["73.25"]
    assert done["first_draft_unsourced"] == ["73.25"]
    assert kinds(events).count("cue") == 1


def test_a_number_said_the_wrong_way_round_is_sent_back_with_the_tools_word(tmp_path: Path) -> None:
    bad = GOOD_FINAL.replace("84 cm closer", "84 cm further away")
    client = FakeClient(coaching_pass(bad), [reply(text(GOOD_FINAL))])
    events = run(make_agent(tmp_path, client))
    assert "further away" not in shown_text(events) and "84 cm closer" in shown_text(events)
    retry_msg = client.calls[1]["messages"][-1]["content"]
    assert "84 cm (the tool says closer)" in retry_msg and "direction word" in retry_msg
    done = events[-1]
    assert done["ok"] and done["first_draft_unsourced"] == ["84 cm (the tool says closer)"]


def test_a_second_failure_shows_an_error_not_the_reply(tmp_path: Path) -> None:
    bad = GOOD_FINAL.replace("84 cm closer", "73.25 cm closer")
    client = FakeClient(coaching_pass(bad), [reply(text(bad))])
    events = run(make_agent(tmp_path, client))
    err = next(e for e in events if e["type"] == "error")
    assert err["kind"] == "checks_failed" and "73.25" in err["problems"][0]
    assert "cue" not in kinds(events) and "73.25" not in shown_text(events)
    assert events[-1]["ok"] is False and events[-1]["cue"] is None


def test_a_cue_with_numbers_is_sent_back(tmp_path: Path) -> None:
    bad = GOOD_FINAL.replace("Cue: Keep your chest turned to the side wall through contact.",
                             "Cue: Turn twelve degrees more.")
    client = FakeClient(coaching_pass(bad), [reply(text(GOOD_FINAL))])
    events = run(make_agent(tmp_path, client))
    assert events[-1]["retried"] and events[-1]["ok"]
    assert "no numbers" in client.calls[1]["messages"][-1]["content"]


def test_a_logged_prediction_needs_a_cue_and_a_cue_needs_a_logged_prediction(tmp_path: Path) -> None:
    no_cue = GOOD_FINAL.split("\nCue:")[0]
    client = FakeClient(coaching_pass(no_cue), [reply(text(GOOD_FINAL))])
    events = run(make_agent(tmp_path, client))
    assert "must end with one line starting 'Cue: '" in client.calls[1]["messages"][-1]["content"]
    assert events[-1]["ok"]

    client = FakeClient(coaching_pass(log=False), [reply(text("I have no fix I can back yet."))])
    events = run(make_agent(tmp_path / "b", client))
    assert "no prediction was logged" in client.calls[1]["messages"][-1]["content"]
    assert events[-1]["ok"] and events[-1]["cue"] is None


# ---- declining ---------------------------------------------------------------------------------

def test_declining_is_a_finished_turn_with_no_cue(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import coach.tools as tools_module

    monkeypatch.setattr(tools_module, "smallest_fix",
                        lambda table, rows, **kw: {"candidates": [], "recommended": None, "not_checked": {},
                                                   "noise": kw["noise"]})
    client = FakeClient([reply(tool("find_smallest_fix", hit_ids=LATE)),
                         reply(text("No change has a predicted gain clear of zero, so I have no fix I can back."))])
    events = run(make_agent(tmp_path, client))
    result = next(e for e in events if e["type"] == "tool_result")["result"]
    assert result["recommended"] is None and result["decline"]
    done = events[-1]
    assert done["ok"] and done["declined"] is True and done["cue"] is None and "cue" not in kinds(events)


# ---- tool errors, broken tool input, API trouble ----------------------------------------------------

def test_a_tool_error_goes_back_to_claude(tmp_path: Path) -> None:
    client = FakeClient([reply(tool("get_swing", hit_id="h999")), reply(tool("get_history", n=3)),
                         reply(text("Here are your last hits."))])
    events = run(make_agent(tmp_path, client))
    err = next(e for e in events if e["type"] == "tool_error")
    assert err["name"] == "get_swing" and "no hit 'h999'" in err["error"]
    returned = [b for m in client.runners[0].steps for b in m["blocks"] if b.type == "tool_use"]
    assert [b.name for b in returned] == ["get_swing", "get_history"]
    assert events[-1]["ok"] and kinds(events).count("tool_result") == 1


def test_tool_errors_reach_claude_marked_as_errors(tmp_path: Path) -> None:
    client = FakeClient([reply(tool("get_swing", hit_id="h999")), reply(text("That hit does not exist."))])
    agent = make_agent(tmp_path, client)
    run(agent)
    results = [b for m in agent.messages if m["role"] == "user" and isinstance(m["content"], list)
               for b in m["content"] if b.get("type") == "tool_result"]
    assert results and results[0]["is_error"] is True and "no hit" in results[0]["content"]


def test_invalid_tool_input_is_a_tool_error_not_a_crash(tmp_path: Path) -> None:
    client = FakeClient([reply(tool("get_history", n="lots")), reply(text("Sorry, here we go."))])
    events = run(make_agent(tmp_path, client))
    err = next(e for e in events if e["type"] == "tool_error")
    assert "Invalid arguments" in err["error"]


def test_a_broken_streamed_tool_call_is_asked_for_again(tmp_path: Path) -> None:
    client = FakeClient([reply(text("Checking."), tool("get_history", n=3), broken=True)],
                        [reply(text("Checking."), tool("get_history", n=3)), reply(text("Done."))])
    events = run(make_agent(tmp_path, client))
    retract = next(e for e in events if e["type"] == "retract")
    assert retract["scope"] == "message"
    assert shown_text(events).count("Checking.") == 1
    assert events[-1]["ok"] and len(client.calls) == 2


def test_api_errors_end_the_turn_cleanly(tmp_path: Path) -> None:
    request = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    error = anthropic.RateLimitError("slow down", response=httpx.Response(429, request=request), body=None)
    agent = make_agent(tmp_path, FakeClient(error=error))
    events = run(agent)
    err = next(e for e in events if e["type"] == "error")
    assert err["kind"] == "api" and "rate limiting" in err["message"]
    assert agent.messages == []  # no half turn left in the history
    assert events[-1]["type"] == "done" and events[-1]["ok"] is False


def test_a_refusal_ends_the_turn_and_runs_no_tools(tmp_path: Path) -> None:
    client = FakeClient([reply(text("I can't help with that."), tool("get_history", n=3), stop="refusal")])
    agent = make_agent(tmp_path, client)
    events = run(agent)
    assert next(e for e in events if e["type"] == "error")["message"] == "Claude declined to answer this turn."
    assert client.runners[0].tool_runs == 0 and agent.messages == []


def test_a_missing_key_says_where_to_put_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    ctx = ToolContext(table=load_mock(), trials_dir=tmp_path / "t", players_dir=tmp_path / "p")
    agent = SessionAgent(ctx=ctx, client=None, record=False)
    events = run(agent)
    assert ".env.local" in next(e for e in events if e["type"] == "error")["message"]


# ---- recording ---------------------------------------------------------------------------------

def test_every_turn_is_recorded_for_replay_without_keys_or_emails(tmp_path: Path) -> None:
    client = FakeClient(coaching_pass(), [reply(text("Noted."))])
    agent = make_agent(tmp_path, client)
    run(agent)
    run(agent, "My key is sk-ant-api03-SECRET and my email is someone@example.com")
    index = json.loads((tmp_path / "runs" / "index.json").read_text())
    assert index["runs"][0]["run_id"] == agent.run_id and index["runs"][0]["turns"] == 2
    saved = (tmp_path / "runs" / f"{agent.run_id}.json").read_text()
    run_json = json.loads(saved)
    assert run_json["label"] == "RECORDED" and run_json["mock"] is True and run_json["player"] == "player1"
    assert run_json["live_api"] is False and index["runs"][0]["live_api"] is False  # a stub never counts as real
    assert "sk-ant" not in saved and "someone@example.com" not in saved
    assert [e["type"] for e in run_json["turns"][0]["events"]][-1] == "done"
    assert all("t" in e for e in run_json["turns"][0]["events"])


# ---- the gate on its own ----------------------------------------------------------------------------

def test_the_gate_lets_through_whole_checked_sentences_only() -> None:
    gate = TextGate(AllowedNumbers([42.2]))
    out = []
    for piece in ["The ball left at 4", "2 m/s. It landed", " wide.\nCu", "e: Hold the turn.\n"]:
        out += gate.feed(piece)
    out += gate.end_block()
    assert out[0] == "The ball left at 42 m/s. " and "".join(out).startswith("The ball left at 42 m/s. It landed wide.")
    assert gate.cue == "Hold the turn." and not gate.failed


def test_the_gate_stops_at_the_first_unsourced_number() -> None:
    gate = TextGate(AllowedNumbers([42.2]))
    out = gate.feed("Fine at 42 m/s. Then 55 m/s. Then 42 again. ")
    out += gate.end_block()
    assert out == ["Fine at 42 m/s. "] and gate.unsourced == ["55"]


def test_the_gate_finds_a_bold_cue_after_a_sentence() -> None:
    gate = TextGate(AllowedNumbers())
    out = gate.feed("That should help. **Cue:** Keep the turn.") + gate.end_block()
    assert "".join(out).strip() == "That should help." and gate.cue == "Keep the turn."
