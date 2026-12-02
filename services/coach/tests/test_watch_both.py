"""Watch both, then check (coach/watch_both.py), with the stubbed client from test_session_agent: no API key,
no network, no real API calls. MOCK DATA: the MOCK hit table against the MOCK reference set."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from coach import agent_api
from coach import reference_tools as rt
from coach import watch_both as wb
from coach.hits import load_mock
from coach.tests.test_agent_api import sse_events
from coach.tests.test_blind_trials import clock
from coach.tests.test_session_agent import FakeClient, kinds, reply, shown_text, text, tool
from coach.tools import CoachTools, ToolContext
from pipeline.server import app

HIT = "mock-2026-12-05-009"  # the first hit of the MOCK table's late block


@pytest.fixture(autouse=True)
def _isolated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(rt, "MOCK_SHEETS", tmp_path / "sheets")  # sheets go to the test's folder
    for name in (rt.REFERENCE_ENV, rt.SESSION_ENV, rt.PLAYER_ENV):
        monkeypatch.delenv(name, raising=False)


def context(tmp_path: Path) -> ToolContext:
    return ToolContext(table=load_mock(), trials_dir=tmp_path / "trials", players_dir=tmp_path / "players",
                       clock=clock)


def reference(ctx: ToolContext, tmp_path: Path) -> rt.ReferenceTools:
    return rt.ReferenceTools(ctx, CoachTools(ctx), rt.ReferenceSource.mock_set(), sheets_dir=tmp_path / "sheets",
                             pro_template=None, results_path=tmp_path / "no-results.json")


def make(tmp_path: Path, client: FakeClient, **kw: Any) -> wb.WatchBothAgent:
    ctx = context(tmp_path)
    kw.setdefault("reference", reference(ctx, tmp_path))
    return wb.WatchBothAgent(ctx=ctx, client=client, runs_dir=tmp_path / "runs", log_path=tmp_path / "looks.jsonl",
                             **kw)


def late_clean() -> list[str]:
    rows = load_mock().rows
    block = next(r["block"] for r in rows if r["hit_id"] == HIT)
    return [r["hit_id"] for r in rows if r["block"] == block and r["clean"] is True]


@pytest.fixture
def expected(tmp_path: Path) -> dict[str, dict[str, Any]]:
    """What the code measures for the three differences the scripted Claude names, worked out beforehand."""
    ref = reference(context(tmp_path / "x"), tmp_path / "x")
    hits = late_clean()
    out = {"elbow": ref.check_difference("elbow_at_contact_deg", "contact", "more", hit_ids=hits),
           "shoulder": ref.check_difference("shoulder_turn_top_deg", "top", "more", hit_ids=hits),
           "roll": ref.check_difference("forearm_roll_range_150ms_deg", "contact", "more", hit_ids=hits)}
    # The MOCK hits' elbow is clearly straighter than the reference's; the shoulder turn is inside the noise.
    assert [v["verdict"] for v in out.values()] == [wb.SUPPORTED, wb.NOT_SUPPORTED, wb.CANNOT]
    return out


def checks() -> list[Any]:
    return [tool("check_difference", feature="elbow_at_contact_deg", phase="contact", direction="more"),
            tool("check_difference", feature="shoulder_turn_top_deg", phase="top", direction="more"),
            tool("check_difference", feature="forearm_roll_range_150ms_deg", phase="contact", direction="more")]


def good_reply(expected: dict[str, dict[str, Any]]) -> str:
    d = expected["elbow"]["difference"]
    return (f"MOCK hits. At contact your elbow is {abs(d['value'])} degrees {d['direction']} than the reference's. "
            "The bigger shoulder turn at the top did not hold up when measured, and the forearm's roll can't be "
            "checked.\nCue: Keep a little bend in the elbow as you meet the ball.")


def look_pass(sheet_id: str, final: str) -> list[dict[str, Any]]:
    return [reply(text("Contact first."), tool("zoom", sheet_id=sheet_id, panel="you:contact")),
            reply(*checks()), reply(text(final))]


def sheet_id(agent: wb.WatchBothAgent) -> str:
    return agent._look["sheet"]["sheet_id"]


# ---- one look -------------------------------------------------------------------------------------

def test_a_look_sends_the_sheet_checks_each_difference_and_gives_one_cue(tmp_path: Path,
                                                                        expected: dict[str, Any]) -> None:
    client = FakeClient()
    agent = make(tmp_path, client)
    events = agent.look(HIT)
    client.passes.append(look_pass(sheet_id(agent), good_reply(expected)))
    events = list(events)
    k = kinds(events)
    assert k[:3] == ["session", "turn", "sheet"] and k[-2:] == ["cue", "done"]
    sheet = events[2]
    assert sheet["url"] == f"/agent/reference/sheets/{sheet['sheet_id']}" and sheet["label"] == "MOCK"
    assert (tmp_path / "sheets" / f"{sheet['sheet_id']}.png").is_file()
    diffs = [e["difference"] for e in events if e["type"] == "difference"]
    assert [d["verdict"] for d in diffs] == [wb.SUPPORTED, wb.NOT_SUPPORTED, wb.CANNOT]
    assert [d["on_screen"] for d in diffs] == ["measured", "looked different, measurement says no",
                                               "looked different, can't be measured"]
    assert diffs[0]["difference"] == expected["elbow"]["difference"]
    assert events[-1]["ok"] is True and events[-1]["cue"] == "Keep a little bend in the elbow as you meet the ball."
    assert "degrees" in shown_text(events)
    # What Claude was sent: its own prompt, two tools, and the sheet as an image block before the words.
    call = client.calls[0]
    assert call["system"] == wb.WATCH_BOTH_PROMPT
    assert [t.name for t in call["tools"]] == ["zoom", "check_difference"]
    first = call["messages"][0]["content"]
    assert first[0]["type"] == "image" and first[0]["source"]["media_type"] == "image/jpeg"
    assert first[1]["type"] == "text" and HIT in first[1]["text"] and "MOCK" in first[1]["text"]
    # The zoom picture went back to Claude as an image block in its tool result.
    results = [b for m in agent.messages if m["role"] == "user" and isinstance(m["content"], list)
               for b in m["content"] if isinstance(b, dict) and b.get("type") == "tool_result"]
    zoomed = results[0]["content"]
    assert [b["type"] for b in zoomed] == ["text", "image"] and json.loads(zoomed[0]["text"])["panel"] == "you:contact"


def test_the_look_is_logged_and_recorded_apart_from_the_coaching_runs(tmp_path: Path, expected: dict[str, Any]) -> None:
    client = FakeClient()
    agent = make(tmp_path, client)
    events = agent.look(HIT)
    client.passes.append(look_pass(sheet_id(agent), good_reply(expected)))
    list(events)
    line = json.loads((tmp_path / "looks.jsonl").read_text(encoding="utf-8").splitlines()[-1])
    assert line["hit_id"] == HIT and line["hit_ids"] == late_clean() and line["sheet_id"] == sheet_id(agent)
    assert (line["proposed"], line["supported"], line["not_supported"], line["cannot_measure"]) == (3, 1, 1, 1)
    assert [d["verdict"] for d in line["differences"]] == [wb.SUPPORTED, wb.NOT_SUPPORTED, wb.CANNOT]
    assert line["ok"] is True and line["live_api"] is False and line["mock"] is True and line["label"] == "MOCK"
    run = json.loads((tmp_path / "runs" / f"{agent.run_id}.json").read_text(encoding="utf-8"))
    assert run["mode"] == "watch_both" and run["label"] == "RECORDED"
    index = json.loads((tmp_path / "runs" / "index.json").read_text(encoding="utf-8"))
    assert index["runs"][0]["mode"] == "watch_both"
    assert wb.WATCH_RUNS_DIR.name == "watch-both" and wb.WATCH_RUNS_DIR.parent.name == "agent-runs"


def test_an_unsourced_number_is_never_shown_and_one_retry_fixes_it(tmp_path: Path, expected: dict[str, Any]) -> None:
    client = FakeClient()
    agent = make(tmp_path, client)
    events = agent.look(HIT)
    bad = "At contact your elbow is 9.9 degrees straighter than the reference's.\nCue: Keep the elbow bent."
    client.passes.append(look_pass(sheet_id(agent), bad))
    client.passes.append([reply(text(good_reply(expected)))])
    events = list(events)
    assert "retract" in kinds(events) and "9.9" not in shown_text(events)
    done = events[-1]
    assert done["ok"] is True and done["retried"] is True and any("9.9" in u for u in done["first_draft_unsourced"])
    retry = client.calls[1]["messages"][-1]["content"]
    retry_text = retry if isinstance(retry, str) else " ".join(b.get("text", "") for b in retry)
    assert "9.9" in retry_text and "Do not call check_difference again" in retry_text


def test_a_second_failure_shows_an_error_and_no_cue(tmp_path: Path) -> None:
    client = FakeClient()
    agent = make(tmp_path, client)
    events = agent.look(HIT)
    bad = "Your elbow is 9.9 degrees straighter.\nCue: Keep the elbow bent."
    client.passes.append(look_pass(sheet_id(agent), bad))
    client.passes.append([reply(text(bad))])
    events = list(events)
    assert events[-1]["ok"] is False and "cue" not in kinds(events)
    assert any(e["type"] == "error" and e["kind"] == "checks_failed" for e in events)
    line = json.loads((tmp_path / "looks.jsonl").read_text(encoding="utf-8"))
    assert line["ok"] is False and line["cue"] is None


@pytest.mark.parametrize("first, problem", [
    ("Nothing to add.", "must end with one line starting 'Cue: '"),  # a difference was supported: a cue is due
    ("Elbow.\nCue: Keep the elbow bent for 2 seconds.", "number"),  # a cue with a number
    ("Elbow.\nCue: Bend it.\nCue: Bend it more.", "more than one cue"),
])
def test_the_cue_rules(tmp_path: Path, expected: dict[str, Any], first: str, problem: str) -> None:
    client = FakeClient()
    agent = make(tmp_path, client)
    events = agent.look(HIT)
    client.passes.append(look_pass(sheet_id(agent), first))
    client.passes.append([reply(text(good_reply(expected)))])
    events = list(events)
    assert events[-1]["ok"] is True and events[-1]["retried"] is True
    retry = client.calls[1]["messages"][-1]["content"]
    retry_text = retry if isinstance(retry, str) else " ".join(b.get("text", "") for b in retry)
    assert problem in retry_text


def test_no_cue_when_nothing_held_up(tmp_path: Path) -> None:
    client = FakeClient()
    agent = make(tmp_path, client)
    events = agent.look(HIT)
    only_noise = [reply(tool("check_difference", feature="shoulder_turn_top_deg", phase="top", direction="more")),
                  reply(text("The shoulder turn looked bigger, but it did not hold up when measured.\n"
                             "Cue: Turn your shoulders a bit more."))]
    client.passes.append(only_noise)
    client.passes.append([reply(text("The shoulder turn looked bigger, but it did not hold up when measured."))])
    events = list(events)
    assert events[-1]["ok"] is True and events[-1]["cue"] is None and "cue" not in kinds(events)
    retry = client.calls[1]["messages"][-1]["content"]
    retry_text = retry if isinstance(retry, str) else " ".join(b.get("text", "") for b in retry)
    assert "supported nothing" in retry_text


def test_at_most_three_differences(tmp_path: Path, expected: dict[str, Any]) -> None:
    client = FakeClient()
    agent = make(tmp_path, client)
    events = agent.look(HIT)
    fourth = tool("check_difference", feature="wall_y_m", phase="contact", direction="more")
    client.passes.append([reply(*checks(), fourth), reply(text(good_reply(expected)))])
    events = list(events)
    errors = [e for e in events if e["type"] == "tool_error"]
    assert len(errors) == 1 and "at most 3 differences" in errors[0]["error"]
    assert sum(e["type"] == "difference" for e in events) == 3 and events[-1]["ok"] is True


# ---- when there is no look -------------------------------------------------------------------------

def test_no_reference_no_look(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(rt.REFERENCE_ENV, "0")
    with pytest.raises(wb.WatchBothError, match="no reference"):
        wb.WatchBothAgent(ctx=context(tmp_path), client=FakeClient(), runs_dir=tmp_path / "runs")


def test_on_the_mock_table_watch_both_asks_for_the_mock_reference(tmp_path: Path) -> None:
    agent = wb.WatchBothAgent(ctx=context(tmp_path), client=FakeClient(), runs_dir=tmp_path / "runs",
                              log_path=tmp_path / "looks.jsonl")
    assert agent.reference is not None and agent.reference.mock and agent.reference.max_checks == 3
    assert [t.name for t in agent.tools] == ["zoom", "check_difference"]
    assert wb.log_path_for(agent.ctx) == wb.MOCK_LOG


def test_an_unknown_hit_or_a_second_look_is_refused_before_claude_is_called(tmp_path: Path,
                                                                            expected: dict[str, Any]) -> None:
    client = FakeClient()
    agent = make(tmp_path, client)
    with pytest.raises(wb.WatchBothError):
        agent.look("mock-2026-12-05-999")
    events = agent.look(HIT)
    client.passes.append(look_pass(sheet_id(agent), good_reply(expected)))
    list(events)
    with pytest.raises(wb.WatchBothError, match="one look per"):
        agent.look(HIT)
    assert len(client.calls) == 1


def test_given_hits_are_the_ones_measured(tmp_path: Path) -> None:
    client = FakeClient()
    agent = make(tmp_path, client)
    hits = late_clean()[:5]
    agent.look(HIT, hit_ids=hits)
    assert agent._look["hit_ids"] == hits


# ---- the tally for c5.vision -----------------------------------------------------------------------

def _looks(path: Path, *looks: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(x) + "\n" for x in looks) + "not json\n", encoding="utf-8")


def _line(live: bool, mock: bool, verdicts: list[str], at: str, ok: bool = True) -> dict[str, Any]:
    return {"at": at, "live_api": live, "mock": mock, "session": "2026-12-05-data1", "ok": ok,
            "cue": "Bend it." if wb.SUPPORTED in verdicts else None,
            "differences": [{"feature": "elbow_at_contact_deg", "phase": "contact", "direction": "more",
                             "against": "reference", "verdict": v} for v in verdicts]}


def test_the_tally_counts_only_live_looks_at_real_hits(tmp_path: Path) -> None:
    sessions = tmp_path / "sessions"
    _looks(sessions / "2026-12-05-data1" / wb.LOG_NAME,
           _line(True, False, [wb.SUPPORTED, wb.NOT_SUPPORTED, wb.CANNOT], "2026-12-07T10:00:00+00:00"),
           _line(False, False, [wb.SUPPORTED], "2026-12-07T10:05:00+00:00"),  # the stubbed client
           _line(True, True, [wb.SUPPORTED], "2026-12-07T10:06:00+00:00"))  # MOCK hits
    entry = wb.tally(wb.read_looks(sessions))
    assert (entry["looks"], entry["proposed"], entry["supported"], entry["not_supported"],
            entry["cannot_measure"]) == (1, 3, 1, 1, 1)
    assert entry["supported_of_measurable_pct"] == 50.0 and entry["not_counted"] == {"stubbed_or_mock": 2}
    assert entry["by_feature"]["elbow_at_contact_deg"] == {"proposed": 3, "supported": 1, "not_supported": 1,
                                                          "cannot_measure": 1}
    assert entry["result"].startswith("1 of 3 differences") and entry["label"] == "MEASURED"
    assert wb.tally([])["result"] == "no live looks at real hits yet"


def test_the_tally_writes_c5_vision_and_keeps_the_rest(tmp_path: Path) -> None:
    results = tmp_path / "results.json"
    results.write_text(json.dumps({"c1": {"result": "x"}, "c5": {"result": "y", "turns": 3}}), encoding="utf-8")
    sessions = tmp_path / "sessions"
    _looks(sessions / "2026-12-05-data1" / wb.LOG_NAME, _line(True, False, [wb.SUPPORTED], "2026-12-07T10:00:00Z"))
    assert wb.main(["tally", "--sessions", str(sessions), "--results", str(results), "--write"]) == 0
    data = json.loads(results.read_text(encoding="utf-8"))
    assert data["c1"] == {"result": "x"} and data["c5"]["result"] == "y" and data["c5"]["turns"] == 3
    assert data["c5"]["vision"]["supported"] == 1 and data["c5"]["vision"]["script"].startswith("python -m")
    before = results.read_text(encoding="utf-8")
    assert wb.main(["tally", "--sessions", str(sessions), "--results", str(results)]) == 0  # no --write
    assert json.loads(results.read_text(encoding="utf-8"))["c5"]["vision"]["supported"] == 1
    assert results.read_text(encoding="utf-8") == before


# ---- the routes -----------------------------------------------------------------------------------

@pytest.fixture
def http(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, expected: dict[str, Any]):
    client = FakeClient()
    made: list[wb.WatchBothAgent] = []

    def new_look_agent() -> wb.WatchBothAgent:
        agent = make(tmp_path, client)
        made.append(agent)
        original = agent.look

        def look_and_script(hit_id: str, hit_ids: Any = None, ref_hit_id: Any = None):
            events = original(hit_id, hit_ids, ref_hit_id)
            client.passes.append(look_pass(sheet_id(agent), good_reply(expected)))
            return events

        agent.look = look_and_script  # type: ignore[method-assign]
        return agent

    monkeypatch.setattr(agent_api, "_new_look_agent", new_look_agent)
    monkeypatch.setattr(agent_api, "load_env", lambda: None)
    monkeypatch.setattr(agent_api, "load_table", lambda: load_mock())  # never a real session on this computer
    yield TestClient(app), made


def test_the_watch_both_route_streams_one_look(http) -> None:
    api, made = http
    r = api.post("/agent/watch_both", json={"hit_id": HIT, "pro_group": "women"})
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
    events = sse_events(r.text)
    assert events[0] == {"type": "session_id", "session_id": made[0].run_id}
    assert events[1]["type"] == "session" and events[1]["mode"] == "watch_both"
    assert sum(e["type"] == "difference" for e in events) == 3 and events[-1]["type"] == "done"
    assert events[-1]["ok"] is True and made[0].reference.pro_group == "women"
    sheet = next(e for e in events if e["type"] == "sheet")
    png = api.get(sheet["url"])
    assert png.status_code == 200 and png.headers["content-type"] == "image/png" and png.content[:4] == b"\x89PNG"


@pytest.mark.parametrize("body", [{}, {"hit_id": ""}, {"hit_id": HIT, "extra": 1}, {"hit_id": HIT, "hit_ids": []},
                                  {"hit_id": HIT, "pro_group": "juniors"}])
def test_bad_watch_both_requests_are_refused(http, body: dict[str, Any]) -> None:
    api, _ = http
    assert api.post("/agent/watch_both", json=body).status_code == 422


def test_a_look_that_cant_be_made_is_a_clear_error_not_a_stream(http) -> None:
    api, _ = http
    r = api.post("/agent/watch_both", json={"hit_id": "mock-2026-12-05-999"})
    assert r.status_code == 422 and r.json()["detail"].startswith("No look:")


def test_a_second_look_while_one_runs_is_told_so(http) -> None:
    api, _ = http
    agent_api._looks_lock.acquire()
    try:
        events = sse_events(api.post("/agent/watch_both", json={"hit_id": HIT}).text)
    finally:
        agent_api._looks_lock.release()
    assert events[0]["kind"] == "busy" and events[-1] == {"type": "done", "ok": False}


@pytest.mark.parametrize("sid", ["0" * 16, "nothex-nothex-00", "..%2F..%2Fetc"])
def test_an_unknown_or_bad_sheet_id_is_not_found(http, sid: str) -> None:
    api, _ = http
    assert api.get(f"/agent/reference/sheets/{sid}").status_code == 404


def test_status_says_whether_watch_both_can_run(http, monkeypatch: pytest.MonkeyPatch) -> None:
    api, _ = http
    assert api.get("/agent/status").json()["watch_both"] is True  # the MOCK reference on the MOCK table
    monkeypatch.setenv(rt.REFERENCE_ENV, "0")
    assert api.get("/agent/status").json()["watch_both"] is False
