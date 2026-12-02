"""scripts/agent_eval.py (claim C5) on recordings made with the stubbed client: no API calls."""

from __future__ import annotations

import copy
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import pytest

from coach.tests.test_session_agent import LATE, FakeClient, coaching_pass, make_agent, reply, run, text, tool

SCRIPT = Path(__file__).resolve().parents[3] / "scripts" / "agent_eval.py"


@pytest.fixture(scope="module")
def ev():
    spec = importlib.util.spec_from_file_location("agent_eval", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        del sys.modules[spec.name]
    return module


def recorded(tmp_path: Path, *passes: list[dict[str, Any]], messages: int = 1) -> dict[str, Any]:
    agent = make_agent(tmp_path, FakeClient(*passes))
    for i in range(messages):
        run(agent, f"Coach me, take {i + 1}.")
    return json.loads((tmp_path / "runs" / f"{agent.run_id}.json").read_text(encoding="utf-8"))


def as_real(run_json: dict[str, Any]) -> dict[str, Any]:
    """The same recording as if it had come from the real API on a real hit table."""
    out = copy.deepcopy(run_json)
    out["live_api"], out["mock"] = True, False
    return out


def test_stub_and_mock_turns_never_count(ev, tmp_path: Path) -> None:
    rec = recorded(tmp_path, coaching_pass(), [reply(text("Hit eight more and I will score them."))], messages=2)
    entry = ev.c5(ev.load_runs(tmp_path / "runs"))
    assert entry["turns"] == 0 and entry["result"] == "not measured yet"
    assert entry["not_counted"]["stub"]["turns"] == 2 and entry["not_counted"]["stub"]["unsourced_shown"] == 0
    live_mock = copy.deepcopy(rec)
    live_mock["live_api"] = True
    assert ev.c5([live_mock])["not_counted"]["mock"]["turns"] == 2
    older = {k: v for k, v in rec.items() if k != "live_api"}  # a recording from before the flag
    assert ev.c5([older])["not_counted"]["unknown"]["turns"] == 2


def test_a_clean_real_turn_is_scored_from_the_recording(ev, tmp_path: Path) -> None:
    entry = ev.c5([as_real(recorded(tmp_path, coaching_pass()))])
    assert entry["turns"] == 1 and entry["unsourced_numbers"]["shown"] == 0
    assert entry["tool_calls_per_turn"]["median"] == 4 and entry["predictions_logged"] == 1
    assert entry["declines"] == {"declined": 0, "nothing_cleared_zero": 0, "declined_when_nothing_cleared_zero": 0}
    assert entry["tokens"]["input"] == 5000 and entry["tokens"]["cache_read"] == 4000
    assert entry["result"].startswith("not measured yet: 1 of 20 turns")


def test_the_recheck_catches_a_number_the_page_showed(ev, tmp_path: Path) -> None:
    rec = as_real(recorded(tmp_path, coaching_pass()))
    events = rec["turns"][0]["events"]
    events.insert(-2, {"type": "text", "text": "It will land 93 cm closer.", "msg": 99, "t": 1.0})
    entry = ev.c5([rec])
    assert entry["unsourced_numbers"]["shown"] == 1 and entry["unsourced_numbers"]["shown_examples"] == ["93"]
    assert entry["result"] == "missed: 1 unsourced numbers shown"


def test_retracted_text_and_caught_numbers_are_not_counted_as_shown(ev, tmp_path: Path) -> None:
    bad = coaching_pass().copy()
    bad[-1] = reply(text("Turning 10.4 degrees more should land it 93 cm closer.\nCue: Keep your chest turned."))
    good = [reply(text("Turning 10.4 degrees more should land it 84 cm closer, between 43 and 102 cm.\n"
                       "Cue: Keep your chest turned to the side wall through contact."))]
    entry = ev.c5([as_real(recorded(tmp_path, bad, good))])
    assert entry["unsourced_numbers"]["shown"] == 0
    assert entry["unsourced_numbers"]["caught_before_showing"] == 1 and entry["unsourced_numbers"]["turns_rewritten"] == 1


def test_numbers_in_show_captions_are_rechecked(ev, tmp_path: Path) -> None:
    rec = as_real(recorded(tmp_path, coaching_pass()))
    show = next(e for e in rec["turns"][0]["events"] if e["type"] == "show")
    show["display"]["caption"] = "Gain of 77 cm"
    assert ev.c5([rec])["unsourced_numbers"]["shown"] == 1


def test_declines_are_checked_against_the_fix_finder(ev, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import coach.tools as tools_module

    monkeypatch.setattr(tools_module, "smallest_fix",
                        lambda table, rows, **kw: {"candidates": [], "recommended": None, "not_checked": {},
                                                   "noise": kw["noise"]})
    rec = as_real(recorded(tmp_path, [reply(tool("find_smallest_fix", hit_ids=LATE)),
                                      reply(text("No change clears zero, so I have no fix I can back."))]))
    entry = ev.c5([rec])
    assert entry["declines"] == {"declined": 1, "nothing_cleared_zero": 1, "declined_when_nothing_cleared_zero": 1}
    offered = copy.deepcopy(rec)
    offered["turns"][0]["events"].insert(-1, {"type": "cue", "cue": "Turn more.", "t": 2.0})
    assert ev.c5([offered])["result"] == "missed: offered a fix in 1 turns where nothing cleared zero"


def test_twenty_clean_real_turns_meet_the_target(ev, tmp_path: Path) -> None:
    rec = as_real(recorded(tmp_path, coaching_pass()))
    runs = []
    for i in range(20):
        r = copy.deepcopy(rec)
        r["run_id"] = f"run-{i:02d}"
        runs.append(r)
    entry = ev.c5(runs)
    assert entry["turns"] == 20 and entry["result"] == "met" and len(entry["runs"]) == 20


def test_results_json_keeps_the_other_claims(ev, tmp_path: Path) -> None:
    path = tmp_path / "results.json"
    path.write_text(json.dumps({"c3": {"result": "met"}}), encoding="utf-8")
    ev.write_results(path, {"result": "not measured yet"})
    assert json.loads(path.read_text(encoding="utf-8")) == {"c3": {"result": "met"}, "c5": {"result": "not measured yet"}}


def test_the_command_line_scores_without_the_api(ev, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    recorded(tmp_path, coaching_pass())
    results = tmp_path / "results.json"
    assert ev.main(["--runs-dir", str(tmp_path / "runs"), "--results", str(results)]) == 0
    assert json.loads(results.read_text(encoding="utf-8"))["c5"]["not_counted"]["stub"]["turns"] == 1
    with pytest.raises(SystemExit):
        ev.main(["--hits", "a,b"])  # choosing hits without --live is a mistake, not a silent no-op
    import coach.env

    monkeypatch.setattr(coach.env, "load_env", lambda: None)  # never the real .env.local
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(SystemExit, match="ANTHROPIC_API_KEY is not set"):
        ev.main(["--live", "--hits", "a,b", "--runs-dir", str(tmp_path / "runs"), "--no-write"])
