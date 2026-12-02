"""The agent's HTTP routes, with the stubbed client from test_session_agent (no API calls)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from coach import agent_api
from coach.hits import load_mock
from coach.session_agent import SessionAgent
from coach.tests.test_session_agent import FakeClient, coaching_pass, reply, text
from coach.tools import ToolContext
from pipeline.server import app


def sse_events(body: str) -> list[dict]:
    return [json.loads(line[len("data: "):]) for line in body.splitlines() if line.startswith("data: ")]


@pytest.fixture
def api(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    client = FakeClient(coaching_pass(), [reply(text("Hit five more and I will score it."))])

    def new_agent() -> SessionAgent:
        ctx = ToolContext(table=load_mock(), trials_dir=tmp_path / "trials", players_dir=tmp_path / "players",
                          clock=lambda: datetime(2026, 12, 5, tzinfo=timezone.utc))
        return SessionAgent(ctx=ctx, client=client, runs_dir=tmp_path / "runs")

    monkeypatch.setattr(agent_api, "_new_agent", new_agent)
    monkeypatch.setattr(agent_api, "load_env", lambda: None)  # tests never load the real .env.local
    monkeypatch.setattr(agent_api, "load_table", lambda: load_mock())  # nor a real session's hit table
    agent_api._sessions.clear()
    yield TestClient(app), client
    agent_api._sessions.clear()


def test_status_names_the_table_and_never_a_key(api, monkeypatch: pytest.MonkeyPatch) -> None:
    http, _ = api
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test-not-real")
    body = http.get("/agent/status").json()
    assert body["available"] is True and body["mock"] is True and body["hits"] == 24
    assert body["fix_finder"] == "RULES, not learned"
    assert "sk-ant" not in json.dumps(body)


def test_hits_lists_the_players_hits_for_the_pickers_and_no_numbers(api) -> None:
    http, _ = api
    body = http.get("/agent/hits").json()
    table = load_mock()
    assert body["mock"] is True and body["session"] == table.session
    assert [h["hit_id"] for h in body["hits"]] == [str(r["hit_id"]) for r in table.rows]
    assert all(set(h) == {"hit_id", "block", "clean"} for h in body["hits"])
    assert {h["clean"] for h in body["hits"]} <= {True, False}


def test_a_turn_streams_server_sent_events(api) -> None:
    http, _ = api
    r = http.post("/agent/turn", json={"message": "Coach the late block."})
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
    events = sse_events(r.text)
    assert events[0]["type"] == "session_id" and events[1]["type"] == "session"
    assert events[-1]["type"] == "done" and events[-1]["ok"] is True
    assert any(e["type"] == "cue" for e in events)


def test_the_next_turn_goes_to_the_same_session(api) -> None:
    http, client = api
    first = sse_events(http.post("/agent/turn", json={"message": "Coach the late block."}).text)
    sid = first[0]["session_id"]
    second = sse_events(http.post("/agent/turn", json={"message": "What now?", "session_id": sid}).text)
    assert second[0]["session_id"] == sid and second[1]["type"] == "turn" and second[1]["turn"] == 2
    assert len(client.calls[1]["messages"]) > 1  # the history came along


def test_one_turn_at_a_time_per_session(api) -> None:
    http, _ = api
    sid = sse_events(http.post("/agent/turn", json={"message": "Coach the late block."}).text)[0]["session_id"]
    agent_api._sessions[sid].lock.acquire()
    try:
        r = http.post("/agent/turn", json={"message": "again", "session_id": sid})
        assert r.status_code == 409
    finally:
        agent_api._sessions[sid].lock.release()


@pytest.mark.parametrize("body", [{"message": ""}, {"message": "x" * 2001}, {"message": "hi", "extra": 1}, {}])
def test_bad_requests_are_refused(api, body: dict) -> None:
    http, _ = api
    assert http.post("/agent/turn", json=body).status_code == 422
