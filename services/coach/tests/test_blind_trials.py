"""Blind trials (audit C4), the retest the code picks (H7) and straight drives only (L3), on the MOCK
hit table dressed as a trial session (no API, no real data).

The trial table names the MOCK's normal block T01 and puts its late and retest blocks together in
T02, as on trial day, where the retest balls follow the faulted ones in the same trial. The frozen
baseline comes from the MOCK table with its own block names, as the real one comes from the
training days.
"""

from __future__ import annotations

import copy
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest
from anthropic.lib.tools import ToolError

from coach import tools as tools_module
from coach import trial_log
from coach.baseline import Baseline, build
from coach.baseline import for_table as baseline_for_table
from coach.hits import REPO_ROOT, HitTable, HitTableError, load_mock
from coach.session_agent import SessionAgent, build_tools
from coach.tests.test_session_agent import FakeClient, kinds, reply, text, tool
from coach.tools import (
    CONDITION_WORDS, PREDICTIONS_FILE, TOOL_NAMES, BlindTrialError, CoachTools, ToolContext, ToolInputError,
    is_blind_table, source_label,
)

NORMAL = [f"mock-2026-12-05-{i:03d}" for i in range(1, 9)]
LATE = [f"mock-2026-12-05-{i:03d}" for i in range(9, 17)]
RETEST = [f"mock-2026-12-05-{i:03d}" for i in range(17, 22)]
TRIALS = {"normal": "T01", "late": "T02", "retest": "T02"}
TRIAL_SESSION = "2026-12-09-trial"


def clock() -> datetime:
    return datetime(2026, 12, 9, 10, 30, tzinfo=timezone.utc)


def dressed(table: HitTable, *, blocks: dict[str, str] = TRIALS, session: str | None = None, mock: bool = True,
            source: str | None = None, keep: int | None = None) -> HitTable:
    """The table with its blocks renamed (and, for the real-table paths, a real session's name)."""
    rows = copy.deepcopy(table.rows[:keep])
    for r in rows:
        r["block"] = blocks.get(r["block"], r["block"])
        if session:
            r["session"] = session
    return HitTable(session=session or table.session, rows=rows, source=source or table.source, mock=mock,
                    geometry=table.geometry, geometry_label=table.geometry_label, player=table.player)


def real_trial(keep: int | None = None) -> HitTable:
    return dressed(load_mock(), session=TRIAL_SESSION, mock=False, source="test", keep=keep)


@pytest.fixture(scope="module")
def base() -> Baseline:
    return baseline_for_table(load_mock())


def blind_tools(tmp_path: Path, base: Baseline, table: HitTable | None = None, **kw: Any) -> CoachTools:
    ctx = ToolContext(table=table or dressed(load_mock()), baseline=base, trials_dir=tmp_path / "trials",
                      players_dir=tmp_path / "players", clock=clock, **kw)
    return CoachTools(ctx)


def call(tools: CoachTools, name: str, **kwargs: Any) -> dict[str, Any]:
    result = getattr(tools, name)(**kwargs)
    tools.ctx.allowed.add_result(result)
    return result


def every_tool(tools: CoachTools) -> dict[str, Any]:
    """Run each of the nine tools once, the way a coaching turn and its retest would."""
    out: dict[str, Any] = {"get_session": call(tools, "get_session"),
                           "get_history": call(tools, "get_history", n=30),
                           "get_swing": call(tools, "get_swing", hit_id=LATE[3])}
    found = out["find_smallest_fix"] = call(tools, "find_smallest_fix", hit_ids=LATE)
    fix, size = found["recommended"]["fix"], found["recommended"]["size"]["value"]
    out["simulate"] = call(tools, "simulate", hit_id=LATE[1], change=fix, size=size)
    out["show"] = call(tools, "show", view="both", hit_id=LATE[1], caption="Hold the turn through contact",
                       fix=fix, size=size)
    out["log_prediction"] = call(tools, "log_prediction", hit_ids=LATE, fix=fix, size=size,
                                 hypothesis="Holding the turn should bring the ball back to the target")
    tools.ctx.new_turn()
    out["compare_retest"] = call(tools, "compare_retest", prediction_id=out["log_prediction"]["prediction_id"])
    try:
        out["remember"] = call(tools, "remember", note="Holds the turn better after a cue")
    except ToolInputError as exc:
        out["remember"] = {"error": str(exc)}
    return out


# ---- which sessions are blind --------------------------------------------------------------------

def test_a_trial_session_is_blind(base: Baseline, monkeypatch: pytest.MonkeyPatch) -> None:
    mock = load_mock()
    assert not is_blind_table(mock) and is_blind_table(dressed(mock))
    assert is_blind_table(dressed(mock, blocks={}, session=TRIAL_SESSION))  # by its name, before the blocks
    monkeypatch.setenv("GHOST_BLIND", "1")
    assert is_blind_table(mock)
    with pytest.raises(BlindTrialError, match="T01 to T99"):
        ToolContext(table=mock, baseline=base)


# ---- C4: nothing in the table may name the condition ---------------------------------------------

def test_a_block_name_that_could_name_the_condition_is_refused(base: Baseline) -> None:
    mock = load_mock()
    with pytest.raises(BlindTrialError, match="T01 to T99.*'late'"):
        ToolContext(table=dressed(mock, blocks={"normal": "T01"}), baseline=base)
    table = dressed(mock)
    table.rows[3]["clip"] = "late-04.mov"
    with pytest.raises(BlindTrialError, match="clip 'late-04.mov'"):
        ToolContext(table=table, baseline=base)
    with pytest.raises(BlindTrialError, match="session name"):
        ToolContext(table=dressed(mock, session="2026-12-09-open-trial"), baseline=base)


def test_a_blind_trial_needs_a_frozen_baseline_from_other_sessions(base: Baseline) -> None:
    with pytest.raises(BlindTrialError, match="no frozen baseline"):
        ToolContext(table=real_trial(), baseline=None)
    own = build(real_trial().rows, player="player1", sessions=["2026-12-05-sat", TRIAL_SESSION], mock=False)
    with pytest.raises(BlindTrialError, match="built from this trial session"):
        ToolContext(table=real_trial(), baseline=own)


def test_no_tool_result_names_the_condition(tmp_path: Path, base: Baseline) -> None:
    """The audit's leak test: every tool, run on a trial session, returns no condition word."""
    plain = every_tool(CoachTools(ToolContext(table=load_mock(), baseline=base, trials_dir=tmp_path / "plain",
                                              players_dir=tmp_path / "plain", clock=clock)))
    assert CONDITION_WORDS.search(json.dumps(plain["get_session"]))  # the test bites: the MOCK's block names
    results = every_tool(blind_tools(tmp_path, base))
    assert set(results) == set(TOOL_NAMES)
    for name, result in results.items():
        found = CONDITION_WORDS.findall(json.dumps(result, ensure_ascii=False))
        assert found == [], f"{name} returned {found}"
    assert results["find_smallest_fix"]["recommended"]["fix"] == "turn_shoulders_more"
    assert "change_from_usual" in results["find_smallest_fix"]["candidates"][0]
    assert "notebook is off" in results["remember"]["error"]


def test_a_result_holding_a_condition_word_is_withheld(tmp_path: Path, base: Baseline) -> None:
    tools = blind_tools(tmp_path, base)
    tools.t.rows[10]["clip"] = "late-11.mov"  # slipped into the table after it was checked
    with pytest.raises(ToolInputError, match="withheld"):
        call(tools, "get_swing", hit_id=tools.t.rows[10]["hit_id"])
    with pytest.raises(ToolInputError, match="withheld"):
        call(tools, "simulate", hit_id=LATE[1], change="late", size=1.0)  # an error that echoes the word
    shown = call(tools, "show", view="wall", hit_id=LATE[1], caption="You met the ball late")
    assert shown["display"]["caption"] == "You met the ball late"  # Claude's own words are not a leak


# ---- C4: one conversation is one trial -------------------------------------------------------------

def test_one_conversation_is_one_trial(tmp_path: Path, base: Baseline) -> None:
    players = tmp_path / "players"
    players.mkdir()
    (players / "player1.json").write_text(json.dumps({"player": "player1", "notes": [{"note": "a note"}]}),
                                          encoding="utf-8")
    tools = blind_tools(tmp_path, base)
    s = call(tools, "get_session")
    assert tools.ctx.trial_block == "T02" and [b["block"] for b in s["blocks"]] == ["T02"]
    assert s["hits"] == 16 and s["trial"]["block"] == "T02"
    h = call(tools, "get_history", n=200)
    assert {x["block"] for x in h["hits"]} == {"T02"} and h["notebook"] == []
    with pytest.raises(ToolInputError, match="trial T02, so hits from T01"):
        call(tools, "get_swing", hit_id=NORMAL[0])
    with pytest.raises(ToolInputError, match="T01"):
        call(tools, "find_smallest_fix", hit_ids=[NORMAL[0], *LATE])
    with pytest.raises(ToolInputError, match="notebook is off"):
        call(tools, "remember", note="a line")
    other = blind_tools(tmp_path, base)
    assert other.ctx.pin_trial("t01") == "T01" and other.ctx.pin_trial("T02") == "T01"  # fixed once set
    assert {x["block"] for x in call(other, "get_history", n=200)["hits"]} == {"T01"}


def test_the_first_message_names_the_trial_and_a_condition_word_is_never_sent(tmp_path: Path,
                                                                               base: Baseline) -> None:
    client = FakeClient([reply(tool("get_history", n=8)), reply(text("Here is trial one."))])
    ctx = ToolContext(table=dressed(load_mock()), baseline=base, trials_dir=tmp_path / "trials",
                      players_dir=tmp_path / "players", clock=clock)
    agent = SessionAgent(ctx=ctx, client=client, record=False)
    refused = list(agent.run_turn("Coach the late block"))
    assert kinds(refused) == ["session", "turn", "error", "done"] and refused[2]["kind"] == "blind_trial"
    assert client.calls == [] and agent.messages == [] and refused[-1]["ok"] is False
    events = list(agent.run_turn("Trial T01: coach these hits."))
    assert ctx.trial_block == "T01" and events[-1]["ok"]
    history = next(e for e in events if e["type"] == "tool_result")["result"]
    assert {x["block"] for x in history["hits"]} == {"T01"}


def test_an_unexpected_tool_failure_hands_claude_no_error_text(tmp_path: Path, base: Baseline,
                                                               monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(hit_id: str) -> dict[str, Any]:
        raise KeyError("late")

    for blind in (True, False):
        impl = blind_tools(tmp_path, base) if blind else CoachTools(ToolContext(table=load_mock(), baseline=base))
        monkeypatch.setattr(impl, "get_swing", boom)
        get_swing = next(t for t in build_tools(impl) if t.name == "get_swing")
        if blind:
            with pytest.raises(ToolError) as caught:
                get_swing.call({"hit_id": LATE[0]})
            assert "KeyError" in str(caught.value.content) and "late" not in str(caught.value.content)
        else:
            with pytest.raises(KeyError):
                get_swing.call({"hit_id": LATE[0]})


# ---- the retest balls appear: each turn reads the hit table again -----------------------------------

def test_each_turn_reads_the_hit_table_again(tmp_path: Path, base: Baseline, monkeypatch: pytest.MonkeyPatch) -> None:
    source = tmp_path / "sessions" / TRIAL_SESSION / "hits.parquet"
    before, after = real_trial(keep=16), real_trial()
    before.source = after.source = str(source)
    ctx = ToolContext(table=before, baseline=base, trials_dir=tmp_path / "trials", clock=clock)
    asked: list[tuple[str, Path]] = []

    def load(session: str, sessions_dir: Path, player: str | None = None) -> HitTable:
        asked.append((session, sessions_dir))
        return after

    monkeypatch.setattr(tools_module, "load_table", load)
    assert ctx.refresh() and len(ctx.table.rows) == 24 and asked == [(TRIAL_SESSION, tmp_path / "sessions")]
    assert not ToolContext(table=load_mock(), baseline=base).refresh()  # the MOCK table never changes

    def missing(*args: Any, **kwargs: Any) -> HitTable:
        raise HitTableError("not there right now")

    monkeypatch.setattr(tools_module, "load_table", missing)
    assert not ctx.refresh() and ctx.table is after  # keeps the table it has
    renamed = real_trial()
    renamed.rows[20]["block"] = "retest"
    monkeypatch.setattr(tools_module, "load_table", lambda *a, **k: renamed)
    client = FakeClient()
    agent = SessionAgent(ctx=ctx, client=client, record=False)
    events = list(agent.run_turn("The retest balls are in."))
    assert events[2]["kind"] == "hit_table" and "T01 to T99" in events[2]["message"] and client.calls == []


# ---- H7: the code picks the retest ----------------------------------------------------------------

def test_the_code_picks_the_retest(tmp_path: Path, base: Baseline) -> None:
    tools = CoachTools(ToolContext(table=load_mock(), baseline=base, trials_dir=tmp_path / "trials", clock=clock))
    pid = call(tools, "log_prediction", hit_ids=LATE, fix="turn_shoulders_more", size=10.0,
               hypothesis="hold the turn")["prediction_id"]
    tools.ctx.new_turn()
    with pytest.raises(ToolInputError, match="picked by the code: mock-2026-12-05-017"):
        call(tools, "compare_retest", prediction_id=pid, hit_ids=LATE[:3])
    out = call(tools, "compare_retest", prediction_id=pid, hit_ids=list(reversed(RETEST)))  # the same set is fine
    assert out["retest_hits"]["hit_ids"] == RETEST and out["retest_hits"]["after_hit"] == LATE[-1]
    assert out["retest_hits"]["note"].startswith("MOCK")
    line = trial_log.read_log(tmp_path / "trials" / PREDICTIONS_FILE)[-1]
    assert line["picked_by"] == "code" and line["retest_hit_ids"] == RETEST


def test_on_a_real_table_the_retest_is_played_after_the_prediction(tmp_path: Path, base: Baseline) -> None:
    tools = blind_tools(tmp_path, base, table=real_trial(keep=16))
    pid = call(tools, "log_prediction", hit_ids=LATE, fix="turn_shoulders_more", size=10.0,
               hypothesis="hold the turn")["prediction_id"]
    line = trial_log.find(tmp_path / "trials" / PREDICTIONS_FILE, pid)
    assert line["last_hit_at_log"] == LATE[-1] and line["trial"] == "T02" and line["hits_in_table_at_log"] == 16
    with pytest.raises(ToolInputError, match="needs 5 drives.*0 are in the hit table"):
        call(tools, "compare_retest", prediction_id=pid)
    tools.ctx.table = real_trial()
    tools.ctx.table.rows[17]["miss_m"] = None  # one retest ball's wall point wasn't found
    out = call(tools, "compare_retest", prediction_id=pid)
    assert out["retest_hits"]["hit_ids"] == [RETEST[0], *RETEST[2:], "mock-2026-12-05-022"]
    assert out["retest_hits"]["skipped_no_wall_point"] == [RETEST[1]] and out["measured"]["hits_after"] == 5
    tools.ctx.table = real_trial()
    del tools.ctx.table.rows[15]  # measured again, and the hits were renumbered
    with pytest.raises(ToolInputError, match="has changed since the prediction"):
        call(tools, "compare_retest", prediction_id=pid)


def test_retest_balls_hit_before_the_prediction_never_count(tmp_path: Path, base: Baseline) -> None:
    tools = blind_tools(tmp_path, base, table=real_trial())  # the retest balls are already in the table
    pid = call(tools, "log_prediction", hit_ids=LATE, fix="turn_shoulders_more", size=10.0,
               hypothesis="hold the turn")["prediction_id"]
    with pytest.raises(ToolInputError, match="0 are in the hit table"):
        call(tools, "compare_retest", prediction_id=pid, hit_ids=RETEST)


# ---- L3: straight drives only ------------------------------------------------------------------------

def test_shots_past_the_middle_of_the_front_wall_are_not_coached(tmp_path: Path, base: Baseline) -> None:
    cross = load_mock()
    cross = dressed(cross, blocks={})
    for r in cross.rows[8:16]:
        r["wall_x_m"] = 4.0  # the late block went cross-court
    tools = CoachTools(ToolContext(table=cross, baseline=base, trials_dir=tmp_path / "trials", clock=clock))
    for name, kw in (("find_smallest_fix", {"hit_ids": LATE}),
                     ("simulate", {"hit_id": LATE[0], "change": "turn_shoulders_more", "size": 5.0}),
                     ("show", {"view": "wall", "hit_id": LATE[0], "caption": "This one", "fix": "turn_shoulders_more",
                               "size": 5.0}),
                     ("log_prediction", {"hit_ids": LATE, "fix": "turn_shoulders_more", "size": 5.0,
                                         "hypothesis": "test"})):
        with pytest.raises(ToolInputError, match="not a straight drive, not coached"):
            call(tools, name, **kw)
    assert call(tools, "show", view="wall", hit_id=LATE[0], caption="This one went across")["shown"]
    stray = dressed(load_mock(), blocks={})
    stray.rows[8]["wall_x_m"] = 4.5  # one stray ball doesn't drop the block
    tools = CoachTools(ToolContext(table=stray, baseline=base, trials_dir=tmp_path / "trials2", clock=clock))
    assert call(tools, "find_smallest_fix", hit_ids=LATE)["recommended"] is not None


# ---- H7: the chain's last hash goes outside this computer ---------------------------------------------

def test_the_trial_log_verify_and_anchor_commands(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    log = tmp_path / "predictions.jsonl"
    assert trial_log.main(["anchor", "--log", str(log)]) == 1 and "empty" in capsys.readouterr().err
    trial_log.append(log, {"kind": "prediction", "id": "pred-1", "time": "2026-12-09T10:30:00+00:00"})
    last = trial_log.append(log, {"kind": "retest", "id": "retest-1", "time": "2026-12-09T10:34:00+00:00"})
    assert trial_log.main(["verify", "--log", str(log)]) == 0 and "2 lines" in capsys.readouterr().out
    assert trial_log.main(["anchor", "--log", str(log)]) == 0
    printed = capsys.readouterr()
    assert last["hash"] in printed.out and "retest-1" in printed.out and "private GitHub repo" in printed.err
    log.write_text(log.read_text(encoding="utf-8").replace("pred-1", "pred-2"), encoding="utf-8")
    assert trial_log.main(["verify", "--log", str(log)]) == 1 and "Not OK" in capsys.readouterr().err


def test_results_and_recordings_name_no_home_folder() -> None:
    mock = load_mock()
    assert source_label(mock) == mock.source  # already relative to the repo
    inside = dressed(mock, source=str(REPO_ROOT / "data" / "processed" / "sessions" / "s" / "hits.parquet"))
    assert source_label(inside) == "data/processed/sessions/s/hits.parquet"
    assert source_label(dressed(mock, source="/somewhere/else/hits.parquet")) == "hits.parquet"
