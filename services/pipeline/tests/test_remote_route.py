"""POST /remote/coach: the phone asks the coach about the clip it just sent.

No network and no key anywhere here. The coach is either the real SessionAgent driven by the stubbed client
from coach/tests/test_session_agent.py (a scripted Claude, the real tools, the MOCK hit table), or a scripted
stand-in that plays a list of events. The voice is a fake that returns bytes naming what it was asked to say.
Every file goes to a temp folder: nothing reaches data/, public/agent-runs/ or the trial log.
"""

from __future__ import annotations

import asyncio
import base64
import dataclasses
import json
import math
import re
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from coach import baseline, tools, trial_log
from coach.hits import HitTable, HitTableError, load_mock
from coach.session_agent import SessionAgent
from coach.tests.test_session_agent import GOOD_FINAL, LATE, FakeClient, coaching_pass, reply, text
from coach.tools import PREDICTIONS_FILE
from pipeline import remote_route

TOKEN = "test-token"
DATA_SESSION = "2026-12-05-data1"
FAR_SESSION = "2031-03-08-data1"  # named by the rule, and no such folder will ever be on a real disk
CUE = "Keep your chest turned to the side wall through contact."
PLANTED = "sk-ant-api03-PLANTED-not-a-real-key"
REPLY_KEYS = {"ok", "session", "label", "basis", "hit_ids", "cue", "fix", "prediction", "declined", "message",
              "text", "shown_hit_id", "audioUrl", "audio_note", "ghost_path", "ghost_note", "run_id", "rehearsal",
              "note", "seconds"}


class ScriptedAgent:
    """Stands in for SessionAgent: run_turn plays a list of events. "WAIT" blocks, the way a slow API call does."""

    run_id = "20261205-101500-abc123"

    def __init__(self, events: list[Any], hold: threading.Event | None = None) -> None:
        self.events, self.hold = events, hold
        self.messages: list[str] = []
        self.closed = False

    def run_turn(self, message: str):
        self.messages.append(message)
        try:
            for event in self.events:
                if event == "WAIT":
                    assert self.hold is not None
                    self.hold.wait(10)
                    continue
                yield event
        finally:
            self.closed = True


def done(ok: bool = True, cue: str | None = None, ids: tuple[str, ...] = (), declined: bool | None = None) -> dict:
    return {"type": "done", "turn": 1, "ok": ok, "seconds": 1.0, "usage": {}, "tool_calls": 0, "retried": False,
            "cue": cue, "prediction_ids": list(ids), "declined": declined, "decline_id": None, "served_models": []}


@pytest.fixture
def phone(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """The route on its own app: a scripted coach on the MOCK table, a fake voice, temp folders."""
    monkeypatch.setenv("GHOST_CAPTURE_TOKEN", TOKEN)
    monkeypatch.setenv("GHOST_REMOTE_DIR", str(tmp_path / "remote"))
    for name in ("GHOST_BLIND", "GHOST_REMOTE_TIMEOUT_S", "ANTHROPIC_API_KEY", "ELEVENLABS_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    state = SimpleNamespace(
        tmp=tmp_path, agents=[], tables=[], said=[], passes=[coaching_pass()], table=load_mock(),
        agent=None,  # a ready-made stand-in agent, instead of the scripted Claude
        voice_key=True, voice_error=None, voice_bytes=None)

    def load_hits(session: str) -> HitTable:
        state.tables.append(session)
        if state.table is None:
            raise HitTableError(f"no hits.parquet for session {session!r}")
        return state.table

    def new_agent(table: HitTable) -> Any:
        if isinstance(state.agent, Exception):
            raise state.agent
        if state.agent is not None:
            agent = state.agent
        else:
            ctx = remote_route.phone_context(table, trials_dir=tmp_path / "trials", players_dir=tmp_path / "players")
            agent = SessionAgent(ctx=ctx, client=FakeClient(*state.passes), runs_dir=tmp_path / "runs")
        state.agents.append(agent)
        return agent

    def synthesize(said: str) -> bytes:
        state.said.append(said)
        if state.voice_error is not None:
            raise state.voice_error
        return b"ID3 fake mp3 saying: " + said.encode() if state.voice_bytes is None else state.voice_bytes

    monkeypatch.setattr(remote_route, "load_hits", load_hits)
    monkeypatch.setattr(remote_route, "new_agent", new_agent)
    monkeypatch.setattr(remote_route, "synthesize", synthesize)
    monkeypatch.setattr(remote_route, "has_key", lambda name: state.voice_key)
    app = FastAPI()
    app.include_router(remote_route.router)
    state.http = TestClient(app)
    yield state
    assert free_lock(), "a turn was left running"


def post(phone: SimpleNamespace, body: Any = None, token: str | None = TOKEN, **kwargs: Any):
    headers = {} if token is None else {"X-Ghost-Token": token}
    if body is None and not kwargs:
        body = {"session": DATA_SESSION, "hit_ids": LATE}
    if body is not None:
        kwargs["json"] = body
    return phone.http.post("/remote/coach", headers=headers, **kwargs)


def free_lock(wait_s: float = 5.0) -> bool:
    """True once no turn holds the route's lock."""
    end = time.monotonic() + wait_s
    while time.monotonic() < end:
        if remote_route._TURN_LOCK.acquire(blocking=False):
            remote_route._TURN_LOCK.release()
            return True
        time.sleep(0.02)
    return False


def quantities(x: Any) -> list[dict]:
    """Every {"value", "unit", "label"} number inside x."""
    if isinstance(x, dict):
        if {"value", "unit", "label"} <= set(x):
            return [x]
        return [q for v in x.values() for q in quantities(v)]
    if isinstance(x, list):
        return [q for v in x for q in quantities(v)]
    return []


def bare_numbers(x: Any) -> list[float]:
    """Every number inside x that is not part of a {"value", "unit", "label"} quantity."""
    if isinstance(x, bool):
        return []
    if isinstance(x, (int, float)):
        return [x]
    if isinstance(x, dict):
        return [] if {"value", "unit", "label"} <= set(x) else [n for v in x.values() for n in bare_numbers(v)]
    if isinstance(x, list):
        return [n for v in x for n in bare_numbers(v)]
    return []


def tool_results(agent: SessionAgent, name: str) -> list[dict]:
    return [e["result"] for e in agent.turns[-1]["events"] if e["type"] == "tool_result" and e["name"] == name]


# ---- who may ask ------------------------------------------------------------------------------------

def test_the_token_is_required_and_no_coach_runs_without_it(phone, monkeypatch):
    for token in (None, "wrong"):
        r = post(phone, token=token)
        assert r.status_code == 401
        assert r.json() == {"ok": False, "stage_failed": "token",
                            "detail": "the upload token doesn't match GHOST_CAPTURE_TOKEN"}
    monkeypatch.delenv("GHOST_CAPTURE_TOKEN")
    r = post(phone)
    assert r.status_code == 503 and "set GHOST_CAPTURE_TOKEN" in r.json()["detail"]
    assert post(phone, {"rehearsal": True}).status_code == 503
    assert phone.agents == [] and phone.tables == []  # nothing was read, nobody was asked


def test_the_token_check_is_the_capture_routes_own():
    from pipeline import capture_route

    assert remote_route.token_refusal is capture_route.token_refusal


# ---- trials -----------------------------------------------------------------------------------------

@pytest.mark.parametrize("session", ["2026-12-09-trial", "2026-12-09-trial2", "2026-12-09-trial-am"])
def test_a_trial_session_is_refused_before_anything_is_read(phone, session):
    r = post(phone, {"session": session, "hit_ids": LATE})
    assert r.status_code == 409
    body = r.json()
    assert body["ok"] is False and body["stage_failed"] == "trial"
    assert "trial session" in body["detail"] and "blind trial routine" in body["detail"]
    assert phone.tables == [] and phone.agents == [] and phone.said == []
    assert not list(phone.tmp.iterdir())  # no log, no notebook, no recording


def test_a_blind_table_is_refused_before_an_agent_is_made(phone, monkeypatch):
    table = load_mock()
    phone.table = dataclasses.replace(table, rows=[{**r, "block": "T01"} for r in table.rows])
    r = post(phone)
    assert r.status_code == 409 and r.json()["stage_failed"] == "trial"
    assert phone.tables == [DATA_SESSION] and phone.agents == []

    phone.table = load_mock()
    monkeypatch.setenv("GHOST_BLIND", "1")  # the laptop is set for blind trials
    assert post(phone).status_code == 409
    r = post(phone, {"rehearsal": True})
    assert r.status_code == 409 and "GHOST_BLIND" in r.json()["detail"]
    assert phone.agents == [] and not list(phone.tmp.iterdir())


def test_a_table_that_turns_blind_while_the_turn_starts_stops_it(phone, monkeypatch):
    client = FakeClient(coaching_pass())
    ctx = remote_route.phone_context(load_mock(), trials_dir=phone.tmp / "trials", players_dir=phone.tmp / "players")
    phone.agent = SessionAgent(ctx=ctx, client=client, runs_dir=phone.tmp / "runs")
    real_pick = remote_route.pick_hits

    def pick_then_turn_blind(ask):
        picked = real_pick(ask)
        monkeypatch.setenv("GHOST_BLIND", "1")  # after the route's own check, before the agent's turn
        return picked

    monkeypatch.setattr(remote_route, "pick_hits", pick_then_turn_blind)
    r = post(phone)
    assert r.status_code == 409 and r.json()["stage_failed"] == "trial"
    assert client.calls == []  # Claude was never asked
    assert not (phone.tmp / "trials").exists()  # and nothing was logged


def test_the_phones_coach_never_points_at_the_trial_log(phone, monkeypatch):
    real = dataclasses.replace(load_mock(), mock=False, session=FAR_SESSION,
                               source=str(phone.tmp / "sessions" / FAR_SESSION / "hits.parquet"))
    ctx = remote_route.phone_context(real, baselines_dir=phone.tmp / "baselines")
    assert ctx.trials_dir == phone.tmp / "remote" / "trials" and ctx.players_dir == phone.tmp / "remote" / "players"
    assert ctx.trials_dir != tools.TRIALS_DIR and ctx.players_dir != tools.PLAYERS_DIR
    assert isinstance(ctx, remote_route.PhoneContext) and ctx.blind is False

    mock_ctx = remote_route.phone_context(load_mock())
    assert mock_ctx.trials_dir == tools.MOCK_DIR / "trials" != tools.TRIALS_DIR

    monkeypatch.setattr(remote_route, "TRIALS_DIR", phone.tmp / "remote" / "trials")  # as if it were the trial log
    with pytest.raises(RuntimeError, match="must not write the trial log"):
        remote_route.phone_context(real, baselines_dir=phone.tmp / "baselines")
    # Through the route, with the context made the way the real factory makes it: no turn, a plain error.
    phone.table = real
    monkeypatch.setattr(remote_route, "new_agent",
                        lambda table: remote_route.phone_context(table, baselines_dir=phone.tmp / "baselines"))
    r = post(phone, {"session": FAR_SESSION, "hit_ids": LATE})
    assert r.status_code == 502
    assert r.json() == {"ok": False, "stage_failed": "coach", "detail": "the coach could not run: RuntimeError"}
    assert not (phone.tmp / "remote").exists()


def test_a_real_sessions_turn_logs_in_the_phones_own_log(phone, monkeypatch):
    real = dataclasses.replace(load_mock(), mock=False, session=FAR_SESSION,
                               source=str(phone.tmp / "sessions" / FAR_SESSION / "hits.parquet"))
    phone.table = real

    def new_agent(table: HitTable) -> SessionAgent:
        # A real table with the MOCK table's own baseline, so the scripted turn's numbers are the tools' numbers.
        ctx = remote_route.phone_context(table, baseline=baseline.for_table(load_mock()), vision=False,
                                         analysis=False, own_swing=False, baselines_dir=phone.tmp / "baselines")
        agent = SessionAgent(ctx=ctx, client=FakeClient(coaching_pass()), runs_dir=phone.tmp / "runs")
        phone.agents.append(agent)
        return agent

    monkeypatch.setattr(remote_route, "new_agent", new_agent)
    r = post(phone, {"session": FAR_SESSION, "hit_ids": LATE})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["session"] == FAR_SESSION and body["label"] == "MEASURED" and body["rehearsal"] is False
    assert body["prediction"]["miss_before"]["label"] == "MEASURED"  # each number keeps its own label
    assert body["prediction"]["miss_after"]["label"] == "PREDICTED"
    log = phone.tmp / "remote" / "trials" / PREDICTIONS_FILE
    assert trial_log.verify_chain(log) == 1
    line = json.loads(log.read_text(encoding="utf-8"))
    assert line["id"] == body["prediction"]["prediction_id"] and line["session"] == FAR_SESSION
    assert line["trial"] is None
    assert not (phone.tmp / "trials").exists()


def test_the_route_keeps_away_from_the_trial_routine():
    source = Path(remote_route.__file__).read_text(encoding="utf-8")
    modules = re.findall(r"^\s*(?:from|import)\s+([\w.]+)", source, re.MULTILINE)
    assert modules and not [m for m in modules if "trial" in m]  # not trial_run, trial_score, trial_court...
    assert "order" not in " ".join(modules)


# ---- the reply --------------------------------------------------------------------------------------

def test_the_reply_has_the_cue_the_fix_and_the_prediction(phone):
    r = post(phone)
    assert r.status_code == 200, r.text
    body = r.json()
    assert set(body) == REPLY_KEYS
    agent = phone.agents[0]
    assert body["ok"] is True and body["session"] == "mock-2026-12-05" and body["label"] == "MOCK"
    assert body["basis"] == "RULES, not learned" and body["hit_ids"] == LATE and body["rehearsal"] is False
    assert body["cue"] == CUE and body["declined"] is False and "named one fix" in body["message"]
    assert body["fix"] == {"id": "turn_shoulders_more", "name": "turn shoulders more",
                           "size": {"value": 10.4, "unit": "deg", "label": "PREDICTED", "direction": "more"},
                           "caption": "Hold the turn through contact"}
    pred = body["prediction"]
    assert set(pred) == {"label", "prediction_id", "basis", "gain", "hits_used", "retest_range", "miss_before",
                         "miss_after", "detectable"}
    assert pred["label"] == "PREDICTED" and pred["basis"] == "RULES, not learned"
    assert pred["gain"]["middle"] == {"value": 84, "unit": "cm", "label": "PREDICTED", "direction": "closer"}
    assert pred["gain"]["low"]["value"] < pred["gain"]["middle"]["value"] < pred["gain"]["high"]["value"]
    assert [pred["retest_range"][k]["value"] for k in ("low", "high")] == [39, 110]
    assert "Turning 10.4 degrees more" in body["text"] and "Cue:" not in body["text"]
    assert body["shown_hit_id"] == LATE[1] and body["note"] is None
    assert body["ghost_path"] == "/ghost#agent-heading" and "coach panel" in body["ghost_note"]
    assert body["run_id"] == agent.run_id and (phone.tmp / "runs" / f"{agent.run_id}.json").is_file()
    assert isinstance(body["seconds"], float) and 0 <= body["seconds"] < 60
    assert agent.turns[0]["user"] == "Coach me on these hits: " + ", ".join(LATE) + "."
    # The voice says exactly the cue, and comes back as an mp3 data URL.
    assert phone.said == [CUE] and body["audio_note"] is None
    head, _, b64 = body["audioUrl"].partition(",")
    assert head == "data:audio/mpeg;base64" and base64.b64decode(b64) == b"ID3 fake mp3 saying: " + CUE.encode()


def test_only_numbers_the_turns_tools_computed_appear(phone):
    body = post(phone).json()
    logged, = tool_results(phone.agents[0], "log_prediction")
    from_tool = quantities(logged)
    shown = quantities(body["fix"]) + quantities(body["prediction"])
    assert len(shown) == 9  # the size, three of the gain, two of the retest range, two misses, detectable
    assert all(q in from_tool for q in shown)  # value, unit, label and direction word, as the tool gave them
    # The one bare number is the tool's own count of the hits it used.
    assert bare_numbers(body["fix"]) == []
    assert bare_numbers(body["prediction"]) == [logged["predicted_gain"]["hits_used"]]
    assert body["prediction"]["prediction_id"] == logged["prediction_id"]


def test_a_number_that_is_not_a_tools_quantity_is_dropped_not_guessed(phone):
    odd = {"logged": True, "prediction_id": "pred-odd", "basis": "RULES, not learned", "fix": "close_face",
           "size": {"value": "about 5", "unit": "deg", "label": "PREDICTED"},  # not a number
           "predicted_gain": {"middle": {"value": 12, "unit": "cm", "label": "PREDICTED", "direction": "closer",
                                         "made_up": 99},
                              "low": {"value": math.nan, "unit": "cm", "label": "PREDICTED"},
                              "high": {"value": True, "unit": "cm", "label": "PREDICTED"}, "hits_used": "seven"},
           "retest_range": "soon", "miss_before": {"value": 1.0, "unit": "m"}, "miss_after": None}
    phone.agent = ScriptedAgent([
        {"type": "tool_result", "name": "log_prediction", "input": {}, "result": odd},
        {"type": "cue", "cue": "Close the face."}, done(cue="Close the face.", ids=("pred-odd",), declined=False)])
    body = post(phone).json()
    assert body["fix"] == {"id": "close_face", "name": "close face", "size": None, "caption": None}
    assert body["prediction"] == {
        "label": "PREDICTED", "prediction_id": "pred-odd", "basis": "RULES, not learned",
        "gain": {"middle": {"value": 12, "unit": "cm", "label": "PREDICTED", "direction": "closer"},
                 "low": None, "high": None},
        "hits_used": None, "retest_range": {"low": None, "high": None},
        "miss_before": None, "miss_after": None, "detectable": None}


def test_a_prediction_from_another_turn_is_not_passed_off_as_this_one(phone):
    old = {"logged": True, "prediction_id": "pred-old", "fix": "close_face",
           "size": {"value": 5, "unit": "deg", "label": "PREDICTED"}}
    phone.agent = ScriptedAgent([{"type": "tool_result", "name": "log_prediction", "input": {}, "result": old},
                                 done(ids=())])  # the turn itself says it logged nothing
    body = post(phone).json()
    assert body["fix"] is None and body["prediction"] is None and body["cue"] is None


def test_no_fix_is_said_plainly(phone):
    phone.passes = [coaching_pass(final="None of these changes is one I can back, so there is nothing to test yet.",
                                  log=False)]
    r = post(phone)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["ok"] is True and body["cue"] is None and body["fix"] is None and body["prediction"] is None
    assert body["declined"] is True and body["message"].startswith("The coach named no fix")
    assert "nothing to test yet" in body["text"]
    assert body["audioUrl"] is None and body["audio_note"] == "no cue, so nothing to say" and phone.said == []
    assert not (phone.tmp / "trials").exists()  # a decline off the trial days writes nothing

    phone.passes = [[reply(text("There is nothing here to coach yet."))]]  # no fix search at all
    body = post(phone).json()
    assert body["declined"] is False and body["message"] == "The coach named no fix this turn."
    assert body["fix"] is None and body["prediction"] is None and body["cue"] is None


# ---- the voice --------------------------------------------------------------------------------------

def test_audio_failing_leaves_the_cue(phone):
    phone.voice_error = RuntimeError(f"ElevenLabs said no to {PLANTED}")
    r = post(phone)
    assert r.status_code == 200
    body = r.json()
    assert body["cue"] == CUE and body["fix"]["id"] == "turn_shoulders_more"  # the coaching is all still there
    assert body["audioUrl"] is None and body["audio_note"] == "the voice call failed, so the cue is a caption only"
    assert phone.said == [CUE] and PLANTED not in r.text

    phone.voice_error, phone.voice_bytes = None, b""  # an empty answer is no audio either
    body = post(phone).json()
    assert body["cue"] == CUE and body["audioUrl"] is None and "returned nothing" in body["audio_note"]


def test_no_voice_key_or_no_voice_wanted_means_no_voice_call(phone):
    phone.voice_key = False
    body = post(phone).json()
    assert body["cue"] == CUE and body["audioUrl"] is None and "ELEVENLABS_API_KEY" in body["audio_note"]
    phone.voice_key = True
    body = post(phone, {"session": DATA_SESSION, "hit_ids": LATE, "voice": False}).json()
    assert body["cue"] == CUE and body["audioUrl"] is None and "did not ask" in body["audio_note"]
    assert phone.said == []


# ---- failures ---------------------------------------------------------------------------------------

def test_a_coach_that_cannot_run_is_a_json_error_with_no_stack_trace_and_no_key(phone, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", PLANTED)
    phone.agent = RuntimeError(f"could not start with {PLANTED}")
    r = post(phone)
    assert r.status_code == 502 and r.headers["content-type"].startswith("application/json")
    assert r.json() == {"ok": False, "stage_failed": "coach", "detail": "the coach could not run: RuntimeError"}
    assert PLANTED not in r.text and "Traceback" not in r.text

    class Breaks(ScriptedAgent):
        def run_turn(self, message: str):
            yield {"type": "turn", "turn": 1}
            raise ValueError(PLANTED)

    phone.agent = Breaks([])
    r = post(phone)
    assert r.status_code == 502 and r.json()["detail"] == "the coach could not run: ValueError"
    assert PLANTED not in r.text


def test_a_turn_that_cannot_start_says_why_when_the_reason_was_written_for_a_person(phone, monkeypatch):
    from coach.height_lock import HeightLockError
    from coach.tools import BlindTrialError

    monkeypatch.setenv("ANTHROPIC_API_KEY", PLANTED)
    phone.agent = HeightLockError("aryan.height-slope.json is for sam, not aryan")
    r = post(phone)
    assert r.status_code == 502
    assert r.json() == {"ok": False, "stage_failed": "coach", "detail":
                        "the height-slope lock can't be used: aryan.height-slope.json is for sam, not aryan"}

    phone.agent = HitTableError(f"hits.parquet has no player column ({PLANTED})")
    r = post(phone)
    assert r.status_code == 502 and r.json()["stage_failed"] == "hits"
    assert "the hit table can't be used: hits.parquet has no player column" in r.json()["detail"]
    assert PLANTED not in r.text  # a configured key is cut out of a passed-on reason too

    # A table that is a blind trial's by the time the tools are made is a trial: 409, in the route's own words.
    phone.agent = BlindTrialError("blind trial: every block must be named T01 to T99 (or warmup)")
    r = post(phone)
    assert r.status_code == 409
    assert r.json() == {"ok": False, "stage_failed": "trial", "detail": remote_route.TRIAL_REASON}
    assert phone.agents == [] and phone.said == []


def test_an_api_failure_is_a_json_error_in_the_agents_own_words(phone, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", PLANTED)
    message = "Could not reach the Claude API. Check the internet connection."
    phone.agent = ScriptedAgent([{"type": "error", "kind": "api", "message": message}, done(ok=False)])
    r = post(phone)
    assert r.status_code == 502
    assert r.json() == {"ok": False, "stage_failed": "coach", "detail": message}

    # Whatever an error says, a configured key is cut out of it before it leaves.
    phone.agent = ScriptedAgent([{"type": "error", "kind": "api", "message": f"bad key {PLANTED}"}, done(ok=False)])
    r = post(phone)
    assert r.status_code == 502 and PLANTED not in r.text and "[hidden]" in r.json()["detail"]

    phone.agent = ScriptedAgent([{"type": "turn", "turn": 1}])  # the turn never finished
    r = post(phone)
    assert r.status_code == 502 and "before the turn finished" in r.json()["detail"]
    assert phone.said == []


def test_a_reply_that_fails_the_number_check_twice_is_an_error_not_a_cue(phone):
    bad = GOOD_FINAL.replace("84 cm closer", "73.25 cm closer")
    phone.passes = [coaching_pass(bad), [reply(text(bad))]]
    r = post(phone)
    assert r.status_code == 502
    body = r.json()
    assert body["stage_failed"] == "coach" and "number check twice" in body["detail"]
    assert "73.25" not in r.text and phone.said == []  # the unchecked reply never leaves, and nothing is spoken


def test_a_turn_over_the_time_limit_is_a_504_and_the_next_one_waits_its_turn(phone, monkeypatch):
    monkeypatch.setenv("GHOST_REMOTE_TIMEOUT_S", "0.3")
    hold = threading.Event()
    slow = ScriptedAgent([{"type": "turn", "turn": 1}, "WAIT", {"type": "text", "text": "late", "msg": 1}, done()],
                         hold)
    phone.agent = slow
    try:
        started = time.monotonic()
        r = post(phone)
        assert r.status_code == 504 and time.monotonic() - started < 5
        body = r.json()
        assert body["ok"] is False and body["stage_failed"] == "timeout" and "try again" in body["detail"]
        again = post(phone)  # the slow turn has not let go yet
        assert again.status_code == 429 and again.json()["stage_failed"] == "busy"
    finally:
        hold.set()
    assert free_lock()
    assert slow.closed and len(phone.agents) == 1  # stopped at its next step; the refused one never started
    phone.agent = None
    monkeypatch.delenv("GHOST_REMOTE_TIMEOUT_S")
    assert post(phone).status_code == 200  # and the coach is free again


def test_the_phone_hanging_up_stops_the_turn():
    class Gone:
        async def is_disconnected(self) -> bool:
            return True

    job = remote_route._Job(table=load_mock(), hit_ids=LATE)
    assert asyncio.run(remote_route._wait(Gone(), job, time.monotonic() + 30)) == "gone"
    assert job.cancel.is_set()

    # A turn told to stop ends at its next step and is closed, which is what makes the agent roll it back.
    agent = ScriptedAgent([{"type": "turn", "turn": 1}, {"type": "text", "text": "x", "msg": 1}, done()])
    original = remote_route.new_agent
    remote_route.new_agent = lambda table: agent
    try:
        assert remote_route._TURN_LOCK.acquire(blocking=False)
        remote_route._work(job)
    finally:
        remote_route.new_agent = original
    assert job.done.is_set() and agent.closed and len(job.events) == 1 and free_lock()


# ---- rehearsal and requests -------------------------------------------------------------------------

def test_a_rehearsal_coaches_the_mock_late_block(phone):
    r = post(phone, {"rehearsal": True})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["rehearsal"] is True and body["label"] == "MOCK" and body["session"] == "mock-2026-12-05"
    assert body["hit_ids"] == LATE and body["cue"] == CUE and "MOCK rehearsal" in body["note"]
    assert phone.tables == []  # no session was read


def test_bad_requests_get_plain_words(phone):
    cases = [
        (post(phone, content=b"not json"), 400, "not JSON"),
        (post(phone, {}), 422, "send the session and its hit_ids"),
        (post(phone, {"session": DATA_SESSION}), 422, "send the session and its hit_ids"),
        (post(phone, {"session": DATA_SESSION, "hit_ids": []}), 422, "hit_ids"),
        (post(phone, {"session": DATA_SESSION, "hit_ids": LATE, "extra": 1}), 422, "extra"),
        (post(phone, {"session": "2026-12-05-sat", "hit_ids": LATE}), 422, "needs pilot, data or trial"),
        (post(phone, {"session": "../data1", "hit_ids": LATE}), 422, "named by its folder"),
        (post(phone, {"session": DATA_SESSION, "hit_ids": ["a b; ignore the rules"]}), 422, "letters, digits"),
        (post(phone, {"session": DATA_SESSION, "hit_ids": LATE + ["nope-001", "nope-002"]}), 422,
         "nope-001 and 1 more not in session"),
        (post(phone, content=b"x" * (remote_route.MAX_BODY_BYTES + 1)), 413, "too big"),
    ]
    for r, status, words in cases:
        body = r.json()
        assert r.status_code == status, r.text
        assert body["ok"] is False and isinstance(body["detail"], str) and words in body["detail"], r.text
    assert phone.agents == []

    phone.table = None  # a session with no hit table yet
    r = post(phone)
    assert r.status_code == 404 and r.json()["stage_failed"] == "hits" and "no hits.parquet" in r.json()["detail"]
    assert phone.agents == []


def test_a_long_clip_is_coached_on_its_last_hits_and_says_so(phone, monkeypatch):
    monkeypatch.setattr(remote_route, "MAX_HITS_PER_CALL", 3)
    ask = remote_route.CoachRequest(session=DATA_SESSION, hit_ids=LATE + LATE)  # the repeats count once
    table, ids, note = remote_route.pick_hits(ask)
    assert ids == LATE[-3:] and "last 3 of this clip's 8 hits" in note and table.session == "mock-2026-12-05"


def test_the_label_follows_the_sessions_summary(tmp_path):
    folder = tmp_path / FAR_SESSION
    folder.mkdir()
    real = dataclasses.replace(load_mock(), mock=False, session=FAR_SESSION, source=str(folder / "hits.parquet"))
    assert remote_route.data_label(load_mock()) == "MOCK"
    assert remote_route.data_label(real) == "MEASURED"  # no summary.json
    (folder / "summary.json").write_text(json.dumps({"label": "MOCK"}), encoding="utf-8")
    assert remote_route.data_label(real) == "MOCK"
    (folder / "summary.json").write_text("not json", encoding="utf-8")
    assert remote_route.data_label(real) == "MEASURED"


def test_the_server_has_the_route(monkeypatch):
    from pipeline.server import app

    monkeypatch.delenv("GHOST_CAPTURE_TOKEN", raising=False)
    assert TestClient(app).post("/remote/coach", json={"rehearsal": True}).status_code == 503
    monkeypatch.setenv("GHOST_CAPTURE_TOKEN", TOKEN)
    assert TestClient(app).post("/remote/coach", json={"rehearsal": True}).status_code == 401
