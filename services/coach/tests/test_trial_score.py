"""C1's scoring rules (audit C2, H8), on made-up trial logs and on lines the real tools write. No API.

The made-up logs check the rules one at a time: a coach that names the same fix every time can't
pass even when every retest shrinks the miss, a decline or no answer on a fault trial is a miss, the
first decision is the one scored, and the bars in docs/showcase/CLAIMS.md are the ones the code uses.
"""

from __future__ import annotations

import importlib.util
import json
import re
import statistics
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from coach import trial_log
from coach.baseline import Baseline
from coach.hits import HitTable, load_mock
from coach.rules_fix import RULES_BASIS
from coach.session_agent import SessionAgent
from coach.tests.test_blind_trials import LATE, TRIAL_SESSION, blind_tools, call, clock, dressed, real_trial
from coach.tests.test_blind_trials import base as base  # noqa: F401 - the module's baseline fixture
from coach.tests.test_session_agent import FakeClient, reply, text, tool
from coach.tools import PREDICTIONS_FILE, ToolContext, ToolInputError
from coach.trial_design import FAULT_FIXES
from coach.trial_score import (
    CHANCE_SHRANK, RULES_LABEL, TrialScoreError, bar, binomial_tail, check_order, summarise, targets,
    trial_records, wilson,
)

ROOT = Path(__file__).resolve().parents[3]
CLAIMS = ROOT / "docs" / "showcase" / "CLAIMS.md"
SCRIPT = ROOT / "scripts" / "trial_report.py"

# Trials T01 to T20: four of each condition, in this made-up secret order.
ORDER = {f"T{i + 1:02d}": c for i, c in enumerate(["late", "early", "open", "closed", "normal"] * 4)}
FAULTS = [t for t, c in ORDER.items() if c != "normal"]
NORMALS = [t for t, c in ORDER.items() if c == "normal"]
RIGHT_FIX = {c: (fixes[0] if fixes else None) for c, fixes in FAULT_FIXES.items()}
WRONG_FIX = {"late": "contact_back", "early": "contact_forward", "open": "open_face", "closed": "close_face"}


def prediction(trial: str, fix: str, *, gain: float = 40.0, naive: float | None = 70.0, n: int = 0,
               session: str = TRIAL_SESSION, mock: bool = False, basis: str = RULES_BASIS) -> dict[str, Any]:
    return {"kind": "prediction", "id": f"pred-{trial}-{n}", "trial": trial, "session": session, "mock": mock,
            "fix": fix, "basis": basis, "gain_cm": {"middle": gain, "low": gain / 2, "high": gain * 1.5},
            "naive": None if naive is None else {"gain_cm": naive}, "speed_change_mps": None}


def decline(trial: str, *, session: str = TRIAL_SESSION) -> dict[str, Any]:
    return {"kind": "decline", "id": f"decline-{trial}", "trial": trial, "session": session, "mock": False,
            "basis": RULES_BASIS}


def retest(pred: dict[str, Any], measured: float, share: float | None = 0.6) -> dict[str, Any]:
    return {"kind": "retest", "id": f"retest-{pred['id']}", "prediction_id": pred["id"], "session": pred["session"],
            "measured_gain_cm": measured, "change_made_share": share}


def score(entries: list[dict[str, Any]], played: set[str] | None = None, **kw: Any) -> dict[str, Any]:
    return summarise(trial_records(ORDER, entries, played=played, **kw))


# ---- the bars ----------------------------------------------------------------------------------------

def test_the_bars_are_the_ones_claims_md_states() -> None:
    assert bar(16, 0.25) == 8 and binomial_tail(8, 16, 0.25) < 0.05 <= binomial_tail(7, 16, 0.25)
    assert bar(16, 0.5) == 12 and bar(12, 0.5) == 10  # the audit's 10 of 12
    assert binomial_tail(14, 20, 0.5) > 0.05  # the old target, 14 of 20, happens by luck 5.8% of the time
    t = targets()
    assert (t["named_fault"]["bar"], t["named_fault"]["of"], t["miss_shrank"]["bar"]) == (8, 16, 12)
    table = CLAIMS.read_text(encoding="utf-8")
    heads = re.search(r"^\| Fault trials played \|(.+)\|$", table, re.M)
    assert heads, "CLAIMS.md has the table of bars"
    counts = [int(x) for x in heads.group(1).split("|")]
    for label, chance in (("Named the fault", 0.25), ("Miss shrank", CHANCE_SHRANK)):
        row = re.search(rf"^\| {label}[^|]*\|(.+)\|$", table, re.M)
        assert row, label
        assert [int(x) for x in row.group(1).split("|")] == [bar(n, chance) for n in counts], label


def test_wilson_interval() -> None:
    lo, hi = wilson(14, 20) or (0, 0)
    assert round(lo, 2) == 0.48 and round(hi, 2) == 0.85  # the audit's 48% to 86%, give or take rounding
    assert wilson(0, 0) is None


# ---- the order ---------------------------------------------------------------------------------------

def test_the_order_must_match_the_design() -> None:
    assert check_order({k.lower(): v.upper() for k, v in ORDER.items()}) == ORDER
    with pytest.raises(TrialScoreError, match="4 of each condition"):
        check_order({**ORDER, "T20": "late"})
    with pytest.raises(TrialScoreError, match="not a trial id"):
        check_order({"trial 1": "late"})
    with pytest.raises(TrialScoreError, match="not one of"):
        check_order({**ORDER, "T01": "slow"})
    with pytest.raises(TrialScoreError, match="twice"):
        check_order({**ORDER, "t01": "late"})


# ---- the rules ---------------------------------------------------------------------------------------

def test_a_coach_that_names_the_same_fix_every_time_cannot_pass() -> None:
    """The audit's C2: every retest shrinks the miss (the old "direction right" would pass with 16 of 16),
    but a coach that always says "meet it further in front" names the fault only on the late trials."""
    entries = []
    for t in FAULTS:
        p = prediction(t, "contact_forward")
        entries += [p, retest(p, measured=35.0)]
    s = score(entries)
    assert s["named_fault"]["right"] == 4 and s["named_fault"]["of"] == 16 and s["named_fault"]["met"] is False
    assert s["miss_shrank"]["right"] == 16 and s["result"].startswith("missed (RULES baseline): named the injected "
                                                                      "fault in 4 of 16 fault trials")
    assert "the bar for 16 is 8" in s["result"]


def test_a_coach_that_names_the_fault_passes_and_declines_count_as_misses() -> None:
    entries: list[dict[str, Any]] = []
    for i, t in enumerate(FAULTS):
        c = ORDER[t]
        if i < 9:
            entries.append(prediction(t, RIGHT_FIX[c]))
        elif i < 12:
            entries.append(decline(t))
        else:
            entries.append(prediction(t, WRONG_FIX[c]))
    entries += [decline(t) for t in NORMALS[:3]] + [prediction(NORMALS[3], "turn_shoulders_more")]
    s = score(entries)
    n = s["named_fault"]
    assert (n["right"], n["of"], n["declines"], n["met"]) == (9, 16, 3, True)
    assert n["p_value"] == round(binomial_tail(9, 16, 0.25), 4) and s["result"].startswith("met (RULES baseline)")
    assert sum(v["of"] for v in n["by_condition"].values()) == 16
    assert s["play_normally"] == {**s["play_normally"], "of": 4, "declined": 3, "false_alarms": ["turn_shoulders_more"]}
    assert s["miss_shrank"]["right"] == 0 and s["miss_shrank"]["no_retest"] == 13  # no retests in this log


def test_a_trial_gets_one_decision_the_first() -> None:
    late, early = FAULTS[0], FAULTS[1]
    entries = [decline(late), prediction(late, "contact_forward"),  # declined first: a miss
               prediction(early, "contact_forward", n=1), prediction(early, "contact_back", n=2)]  # wrong first
    s = score(entries)
    assert s["named_fault"]["right"] == 0 and s["trials_played"] == 2
    assert [t["answer"] for t in s["trials"]] == ["decline", "fix"] and s["trials"][1]["fix"] == "contact_forward"


def test_a_trial_played_with_no_answer_is_a_miss_and_trials_not_played_are_left_out() -> None:
    first, second, third = FAULTS[:3]
    s = score([prediction(first, RIGHT_FIX[ORDER[first]])], played={first, second, third, NORMALS[0]})
    assert s["trials_played"] == 4 and s["named_fault"]["right"] == 1 and s["named_fault"]["of"] == 3
    assert s["named_fault"]["no_answer"] == 2 and s["play_normally"]["no_answer"] == 1
    assert s["result"].endswith("; 4 of 20 trials played") and s["played_from"] == "log"
    assert {t["trial"] for t in s["trials"]} == {first, second, third, NORMALS[0]}  # the rest stay secret
    assert score([])["result"] == "not measured yet"


def test_the_error_is_claimed_only_when_it_beats_the_naive_guess() -> None:
    a, b, c = FAULTS[:3]
    pa = prediction(a, RIGHT_FIX[ORDER[a]], gain=40, naive=90)
    pb = prediction(b, RIGHT_FIX[ORDER[b]], gain=30, naive=20)
    pc = prediction(c, RIGHT_FIX[ORDER[c]], gain=50, naive=None)
    entries = [pa, retest(pa, 30.0), pb, retest(pb, -10.0, share=-0.2), pc, retest(pc, 45.0)]
    e = score(entries)["error"]
    assert (e["trials"], e["paired_trials"], e["agent_mae"]) == (3, 2, round((10 + 40 + 5) / 3, 1))
    assert (e["agent_mae_paired"], e["naive_mae_paired"], e["agent_closer_in"]) == (25.0, 45.0, 1)
    assert e["beats_naive"] is True and e["claimed"] is True
    worse = [pa, retest(pa, 85.0)]
    assert score(worse)["error"]["beats_naive"] is False and score(worse)["error"]["claimed"] is False
    s = score(entries)
    assert s["miss_shrank"]["right"] == 2 and s["compliant_only"]["trials"] == 2  # b moved away from the ghost
    assert s["compliant_only"]["miss_shrank"]["right"] == 2


def test_rules_predictions_are_labelled_and_speed_is_not_scored() -> None:
    s = score([prediction(FAULTS[0], "contact_forward")])
    assert s["label"] == RULES_LABEL and s["speed"] == {"scored": False, "why": "RULES predicts no change in speed "
                                                                                "(audit H8)"}
    learned = score([prediction(FAULTS[0], "contact_forward", basis="learned: own swings")])
    assert learned["label"] == "learned" and "RULES" not in learned["result"]


def test_mock_lines_and_other_sessions() -> None:
    mock = [prediction(FAULTS[0], "contact_forward", mock=True)]
    assert score(mock)["result"] == "not measured yet" and score(mock, allow_mock=True)["trials_played"] == 1
    two = [prediction(FAULTS[0], "contact_forward"), prediction(FAULTS[1], "contact_back", session="practice-trial")]
    with pytest.raises(TrialScoreError, match="more than one session"):
        score(two)
    assert score(two, session="practice-trial")["trials_played"] == 1


# ---- the lines the real tools write -----------------------------------------------------------------

def test_a_blind_trial_gets_one_prediction(tmp_path: Path, base: Baseline) -> None:
    tools = blind_tools(tmp_path, base)
    call(tools, "log_prediction", hit_ids=LATE, fix="turn_shoulders_more", size=10.0, hypothesis="hold the turn")
    tools.ctx.new_turn()
    with pytest.raises(ToolInputError, match="trial T02 already has its prediction.*the first one is the one scored"):
        call(tools, "log_prediction", hit_ids=LATE, fix="turn_shoulders_more", size=8.0, hypothesis="again")
    practice = blind_tools(tmp_path, base, blind=False, table=load_mock())
    practice.ctx.trials_dir = tmp_path / "practice"
    for _ in range(2):  # outside a blind trial, one per turn is the only limit
        call(practice, "log_prediction", hit_ids=LATE, fix="turn_shoulders_more", size=10.0, hypothesis="hold it")
        practice.ctx.new_turn()


def test_a_declined_trial_turn_writes_a_decline_line(tmp_path: Path, base: Baseline) -> None:
    client = FakeClient([reply(tool("find_smallest_fix", hit_ids=LATE)),
                         reply(text("I have no change I can back for these hits."))])
    ctx = ToolContext(table=dressed(load_mock()), baseline=base, trials_dir=tmp_path / "trials",
                      players_dir=tmp_path / "players", clock=clock)
    agent = SessionAgent(ctx=ctx, client=client, record=False)
    done = list(agent.run_turn("Trial T02: coach these hits."))[-1]
    assert done["ok"] and done["declined"] is True and done["decline_id"].startswith("decline-")
    lines = trial_log.read_log(tmp_path / "trials" / PREDICTIONS_FILE)
    assert [(e["kind"], e["trial"], e["id"]) for e in lines] == [("decline", "T02", done["decline_id"])]
    assert lines[0]["hit_ids"] == LATE and lines[0]["why"] == "Claude logged none of the changes"
    assert trial_log.verify_chain(tmp_path / "trials" / PREDICTIONS_FILE) == 1
    ctx.new_turn()
    with pytest.raises(ToolInputError, match="already has its decline"):
        agent.impl.log_prediction(LATE, "turn_shoulders_more", 10.0, "hold the turn")
    # outside a blind trial a decline writes nothing
    client = FakeClient([reply(tool("find_smallest_fix", hit_ids=LATE)), reply(text("No fix I can back."))])
    open_ctx = ToolContext(table=load_mock(), baseline=base, trials_dir=tmp_path / "open", clock=clock)
    done = list(SessionAgent(ctx=open_ctx, client=client, record=False).run_turn("Coach these."))[-1]
    assert done["declined"] is True and done["decline_id"] is None and not (tmp_path / "open").exists()


def test_the_naive_guess_is_written_before_the_retest(tmp_path: Path, base: Baseline) -> None:
    tools = blind_tools(tmp_path, base, table=real_trial(keep=16))
    pid = call(tools, "log_prediction", hit_ids=LATE, fix="turn_shoulders_more", size=10.0,
               hypothesis="hold the turn")["prediction_id"]
    line = trial_log.find(tmp_path / "trials" / PREDICTIONS_FILE, pid)
    before = statistics.mean(r["miss_m"] for r in real_trial().rows if r["hit_id"] in LATE and r["miss_m"] is not None)
    assert base.normal_miss_m is not None
    assert line["naive"]["gain_cm"] == round(100 * (before - base.normal_miss_m), 1)
    assert "Normal" not in json.dumps(line["naive"]) and line["naive"]["label"] == "MOCK"
    tools.ctx.table = real_trial()
    tools.ctx.new_turn()
    out = call(tools, "compare_retest", prediction_id=pid)
    r = trial_log.read_log(tmp_path / "trials" / PREDICTIONS_FILE)[-1]
    measured = r["measured_gain_cm"]
    assert out["naive"]["gain"]["value"] == round(line["naive"]["gain_cm"])
    assert out["verdict"]["beats_naive"] is r["beats_naive"] is (abs(line["gain_cm"]["middle"] - measured) <
                                                                 abs(line["naive"]["gain_cm"] - measured))
    assert r["kind"] == "retest" and r["miss_before_m"] == round(before, 3) and r["miss_after_m"] > 0


def test_the_usual_miss_survives_a_save_and_load(base: Baseline) -> None:
    again = Baseline.from_json(json.loads(json.dumps(base.to_json())))
    assert again.normal_miss_m == base.normal_miss_m and base.normal_miss_m is not None
    old = base.to_json()
    del old["normal_miss_m"]  # a baseline saved before the field existed
    assert Baseline.from_json(old).normal_miss_m is None


# ---- scripts/trial_report.py --------------------------------------------------------------------------

def load_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("trial_report", SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_trial_report_writes_c1(tmp_path: Path, base: Baseline, monkeypatch: pytest.MonkeyPatch,
                                capsys: pytest.CaptureFixture[str]) -> None:
    report = load_script()
    log = tmp_path / "trials" / PREDICTIONS_FILE
    order, results = log.parent / "order.json", tmp_path / "results.json"
    results.write_text(json.dumps({"c5": {"result": "not measured yet"}}), encoding="utf-8")
    assert report.main(["--log", str(log), "--results", str(results)]) == 0
    written = json.loads(results.read_text(encoding="utf-8"))
    assert list(written) == ["c1", "c5"] and written["c1"]["result"] == "not measured yet"
    assert written["c1"]["target"]["named_fault"]["bar"] == 8 and "Prompt 12" in written["c1"]["why"]

    tools = blind_tools(tmp_path, base, table=real_trial(keep=16))  # T01 the usual swing, T02 the faulted balls
    call(tools, "log_prediction", hit_ids=LATE, fix="turn_shoulders_more", size=10.0, hypothesis="hold the turn")
    order.write_text(json.dumps({**ORDER, "T01": "normal", "T02": "late", "T05": "early"}), encoding="utf-8")

    def table(session: str, sessions_dir: Path | None = None) -> HitTable:
        assert session == TRIAL_SESSION
        return real_trial()

    monkeypatch.setattr(report, "load_table", table)
    assert report.main(["--log", str(log), "--results", str(results)]) == 0
    c1 = json.loads(results.read_text(encoding="utf-8"))["c1"]
    assert c1["session"] == TRIAL_SESSION and c1["played_from"] == "hit table" and c1["trials_played"] == 2
    assert c1["named_fault"]["of"] == 1 and c1["named_fault"]["right"] == 0  # turning the shoulders isn't the fix
    assert c1["play_normally"]["no_answer"] == 1 and c1["label"] == RULES_LABEL
    assert c1["result"] == ("not measured yet: 1 fault trial played, too few for any count to beat chance; "
                            "2 of 20 trials played")

    lines = log.read_text(encoding="utf-8").splitlines()
    log.write_text("\n".join([lines[0].replace("turn_shoulders_more", "contact_forward"), *lines[1:]]) + "\n",
                   encoding="utf-8")
    assert report.main(["--log", str(log), "--results", str(results)]) == 1
    assert "changed after it was written" in capsys.readouterr().err
    assert report.main(["--mock", "--log", str(log), "--results", str(results)]) == 1  # a broken log is never scored
