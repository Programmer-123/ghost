"""scripts/agent_eval.py (claim C5) on recordings made with the stubbed client: no API calls.

C5 is scored on the first-draft catch rate (how often the number checker sent Claude's first draft
back) and a hand check of 50 shown sentences, not on the shown numbers the live checker already
stopped (audit H6)."""

from __future__ import annotations

import copy
import csv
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
    assert entry["turns"] == 1 and entry["shown_recheck"]["unsourced"] == 0
    assert entry["first_draft"]["turns_caught"] == 0 and entry["first_draft"]["catch_rate"] == 0
    assert entry["tool_calls_per_turn"]["median"] == 4 and entry["predictions_logged"] == 1
    assert entry["declines"] == {"declined": 0, "nothing_backed": 0, "declined_when_nothing_backed": 0}
    assert entry["tokens"]["input"] == 5000 and entry["tokens"]["cache_read"] == 4000
    assert entry["result"].startswith("not measured yet: 1 of 20 turns")


def test_the_recheck_catches_a_number_the_page_showed(ev, tmp_path: Path) -> None:
    rec = as_real(recorded(tmp_path, coaching_pass()))
    events = rec["turns"][0]["events"]
    events.insert(-2, {"type": "text", "text": "It will land 93 cm closer.", "msg": 99, "t": 1.0})
    entry = ev.c5([rec])
    assert entry["shown_recheck"]["unsourced"] == 1 and entry["shown_recheck"]["examples"] == ["93"]
    assert entry["result"] == "missed: 1 unsourced numbers shown"


def test_the_first_draft_catch_rate_counts_turns_the_checker_sent_back(ev, tmp_path: Path) -> None:
    bad = coaching_pass().copy()
    bad[-1] = reply(text("Turning 10.4 degrees more should land it 93 cm closer.\nCue: Keep your chest turned."))
    good = [reply(text("Turning 10.4 degrees more should land it 84 cm closer, between 43 and 102 cm.\n"
                       "Cue: Keep your chest turned to the side wall through contact."))]
    rec = recorded(tmp_path, bad, good, coaching_pass(), messages=2)  # the first turn rewritten, the second clean
    assert rec["turns"][0]["events"][-1]["first_draft_unsourced"] == ["93"]
    assert rec["turns"][1]["events"][-1]["first_draft_unsourced"] == []
    entry = ev.c5([as_real(rec)])
    assert entry["shown_recheck"]["unsourced"] == 0
    assert entry["first_draft"] == {**entry["first_draft"], "turns_caught": 1, "catch_rate": 0.5, "numbers_caught": 1,
                                    "examples": ["93"], "turns_rewritten": 1}


def test_a_flipped_direction_in_a_first_draft_is_caught(ev, tmp_path: Path) -> None:
    bad = coaching_pass().copy()
    bad[-1] = reply(text("Turning 10.4 degrees less should land it 84 cm closer.\nCue: Keep your chest turned."))
    entry = ev.c5([as_real(recorded(tmp_path, bad, coaching_pass()[-1:]))])
    assert entry["first_draft"]["examples"] == ["10.4 degrees (the tool says more)"]


def test_older_recordings_count_what_was_caught_when_the_turn_was_rewritten(ev, tmp_path: Path) -> None:
    rec = as_real(recorded(tmp_path, coaching_pass()))
    done = rec["turns"][0]["events"][-1]
    del done["first_draft_unsourced"]
    done.update(retried=True, caught_unsourced=["73.25"])
    assert ev.c5([rec])["first_draft"]["turns_caught"] == 1


def test_numbers_in_show_captions_are_rechecked(ev, tmp_path: Path) -> None:
    rec = as_real(recorded(tmp_path, coaching_pass()))
    show = next(e for e in rec["turns"][0]["events"] if e["type"] == "show")
    show["display"]["caption"] = "Gain of 77 cm"
    assert ev.c5([rec])["shown_recheck"]["unsourced"] == 1


def test_declines_are_checked_against_the_fix_finder(ev, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import coach.tools as tools_module

    monkeypatch.setattr(tools_module, "smallest_fix",
                        lambda table, rows, **kw: {"candidates": [], "recommended": None, "not_checked": {},
                                                   "noise": kw["noise"]})
    rec = as_real(recorded(tmp_path, [reply(tool("find_smallest_fix", hit_ids=LATE)),
                                      reply(text("No change clears zero, so I have no fix I can back."))]))
    entry = ev.c5([rec])
    assert entry["declines"] == {"declined": 1, "nothing_backed": 1, "declined_when_nothing_backed": 1}
    offered = copy.deepcopy(rec)
    offered["turns"][0]["events"].insert(-1, {"type": "cue", "cue": "Turn more.", "t": 2.0})
    assert ev.c5([offered])["result"] == "missed: offered a fix in 1 turns where nothing was backed"


def twenty_runs(tmp_path: Path) -> list[dict[str, Any]]:
    rec = as_real(recorded(tmp_path, coaching_pass()))
    runs = []
    for i in range(20):
        r = copy.deepcopy(rec)
        r["run_id"] = f"run-{i:02d}"
        runs.append(r)
    return runs


def set_verdicts(path: Path, verdict: str, first: str | None = None) -> None:
    with path.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    for i, row in enumerate(rows):
        row["verdict"] = first if (i == 0 and first) else verdict
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def test_twenty_clean_real_turns_meet_the_target_once_the_hand_check_is_done(ev, tmp_path: Path) -> None:
    runs, blind = twenty_runs(tmp_path), tmp_path / "blind_check.csv"
    entry = ev.c5(runs, blind_path=blind, write_blind_file=True)
    assert entry["turns"] == 20 and len(entry["runs"]) == 20
    assert entry["result"] == "not measured yet: 20 turns; hand check 0 of 20 sentences done"
    assert entry["blind_check"]["sentences"] == entry["blind_check"]["sentences_available"] == 20
    set_verdicts(blind, "right")
    assert ev.c5(runs, blind_path=blind)["result"] == "met"
    set_verdicts(blind, "right", first="wrong")
    entry = ev.c5(runs, blind_path=blind)
    assert entry["result"] == "missed: 1 of 20 hand-checked sentences have a wrong number"
    assert entry["blind_check"]["wrong_examples"][0].startswith("Turning 10.4 degrees more")


def test_the_hand_check_sample_is_stable_and_shows_the_tool_numbers_near_each_number(ev, tmp_path: Path) -> None:
    runs, blind = twenty_runs(tmp_path), tmp_path / "blind_check.csv"
    ev.c5(runs[:10], blind_path=blind, write_blind_file=True)
    set_verdicts(blind, "right")
    ev.c5(runs, blind_path=blind, write_blind_file=True)  # ten more turns: the first ten keep their verdicts
    with blind.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 20 and [r["verdict"] for r in rows].count("right") == 10
    assert rows[0]["sentence"].startswith("Turning 10.4 degrees more, back to your Normal, should land it 84 cm closer")
    near = rows[0]["tool_numbers_near"]
    assert "84 cm: 84 cm closer (find_smallest_fix.candidates[0].gain.middle)" in near
    assert "10.4 degrees: 10.4 deg more (find_smallest_fix.candidates[0].size)" in near
    many = []
    for i in range(30):  # more than 50 sentences available: 50 are picked
        r = copy.deepcopy(runs[0])
        r["run_id"] = f"more-{i:02d}"
        many.append(r)
    entry = ev.c5(runs + many, blind_path=blind)
    assert entry["blind_check"]["sentences"] == 50 and entry["blind_check"]["sentences_available"] == 50
    assert entry["blind_check"]["checked"] == 10


def test_results_json_keeps_the_other_claims(ev, tmp_path: Path) -> None:
    path = tmp_path / "results.json"
    path.write_text(json.dumps({"c3": {"result": "met"}}), encoding="utf-8")
    ev.write_results(path, {"result": "not measured yet"})
    assert json.loads(path.read_text(encoding="utf-8")) == {"c3": {"result": "met"}, "c5": {"result": "not measured yet"}}


def test_rescoring_c5_keeps_the_watch_both_tally(ev, tmp_path: Path) -> None:
    path = tmp_path / "results.json"
    vision = {"looks": 0, "result": "no live looks at real hits yet"}  # written by python -m coach.watch_both tally
    path.write_text(json.dumps({"c5": {"result": "old", "vision": vision}}), encoding="utf-8")
    ev.write_results(path, {"result": "new"})
    assert json.loads(path.read_text(encoding="utf-8")) == {"c5": {"result": "new", "vision": vision}}


def test_the_command_line_scores_without_the_api(ev, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    recorded(tmp_path, coaching_pass())
    results = tmp_path / "results.json"
    assert ev.main(["--runs-dir", str(tmp_path / "runs"), "--results", str(results),
                    "--blind-file", str(tmp_path / "blind.csv")]) == 0
    assert json.loads(results.read_text(encoding="utf-8"))["c5"]["not_counted"]["stub"]["turns"] == 1
    with pytest.raises(SystemExit):
        ev.main(["--hits", "a,b"])  # choosing hits without --live is a mistake, not a silent no-op
    import coach.env

    monkeypatch.setattr(coach.env, "load_env", lambda: None)  # never the real .env.local
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(SystemExit, match="ANTHROPIC_API_KEY is not set"):
        ev.main(["--live", "--hits", "a,b", "--runs-dir", str(tmp_path / "runs"), "--no-write"])
