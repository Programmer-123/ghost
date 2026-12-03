"""Eyes against instruments (coach/eyes_score.py, written by scripts/vision_eval.py): C1's fault trials scored twice.

Everything here is made up for the tests: the trial logs, the orders, the vision answers and the results files,
all under pytest's temporary folder. No API calls: the script's client and contact sheets are the stubs
test_vision_eval.py uses.
"""

from __future__ import annotations

import importlib.util
import json
import math
import re
from pathlib import Path
from types import ModuleType
from typing import Any

import anthropic
import httpx2 as httpx
import pytest

from coach import eyes_score, trial_log, trial_run, trial_score
from coach.eyes_score import EyesScoreError, c1_mismatch, compare, mcnemar_exact, pairs
from coach.rules_fix import RULES_BASIS
from coach.tests.test_vision_eval import ORDER, TRIAL_IDS, TRIAL_SESSION, WRONG, Court, StubSheets, message
from coach.tests.test_vision_eval import ve as ve  # noqa: F401 - the script, loaded once as a fixture
from coach.tools import PREDICTIONS_FILE
from coach.trial_design import CHANCE_NAMED, FAULT_CONDITIONS, FAULT_FIXES
from coach.trial_score import bar, binomial_tail, summarise, trial_records, wilson

ROOT = Path(__file__).resolve().parents[3]
TRIAL_REPORT = ROOT / "scripts" / "trial_report.py"
CLAIMS = ROOT / "docs" / "showcase" / "CLAIMS.md"
TRIAL_RULES = ROOT / "docs" / "showcase" / "TRIAL_RULES.md"

FAULTS = [t for t in TRIAL_IDS if ORDER[t] != "normal"]  # 16: T01-T04, T06-T09, T11-T14, T16-T19
NORMALS = [t for t in TRIAL_IDS if ORDER[t] == "normal"]
RIGHT_FIX = {c: fixes[0] for c, fixes in FAULT_FIXES.items() if fixes}
WRONG_FIX = {"late": "contact_back", "early": "contact_forward", "open": "open_face", "closed": "close_face"}

# One made-up day. The coach names 9 of the 16 faults: a wrong fix on six and a decline on T19.
COACH_RIGHT = ("T01", "T02", "T03", "T04", "T06", "T07", "T08", "T09", "T11")
COACH_DECLINES = ("T19",)
# The eyes name 7: "play normally" on T03, a refusal on T04, the wrong instruction on the rest.
EYES_RIGHT = ("T01", "T02", "T06", "T07", "T11", "T12", "T16")
EYES_SAY_NORMAL = ("T03",)
EYES_REFUSE = ("T04",)


# ---- made-up trials ---------------------------------------------------------------------------------

def coach_lines(right: tuple[str, ...] = COACH_RIGHT, declines: tuple[str, ...] = COACH_DECLINES,
                trials: list[str] = TRIAL_IDS, **extra: Any) -> list[dict[str, Any]]:
    """Each trial's decision: the fix that names its fault, a wrong one, or a decline (always on play normally)."""
    out = []
    for t in trials:
        c = ORDER[t]
        if c == "normal" or t in declines:
            out.append({"kind": "decline", "id": f"decline-{t}", "trial": t, "session": TRIAL_SESSION, "mock": False,
                        "basis": RULES_BASIS, **extra})
        else:
            out.append({"kind": "prediction", "id": f"pred-{t}", "trial": t, "session": TRIAL_SESSION, "mock": False,
                        "fix": RIGHT_FIX[c] if t in right else WRONG_FIX[c], "basis": RULES_BASIS, **extra})
    return out


def eyes_answer(trial: str, right: tuple[str, ...] = EYES_RIGHT) -> str | None:
    """What the eyes say on a trial: None is a refusal. On play normally they are right on T05 only."""
    c = ORDER[trial]
    if c == "normal":
        return "normal" if trial == "T05" else WRONG[c]
    if trial in right:
        return c
    if trial in EYES_REFUSE:
        return None
    return "normal" if trial in EYES_SAY_NORMAL else WRONG[c]


def vision_rows(right: tuple[str, ...] = EYES_RIGHT, trials: list[str] = TRIAL_IDS) -> list[dict[str, Any]]:
    """The `trials` rows scripts/vision_eval.py's score() writes."""
    rows = []
    for t in trials:
        said = eyes_answer(t, right)
        rows.append({"trial": t, "given": ORDER[t], "said": said, "status": "answered" if said else "refused",
                     "right": said == ORDER[t], "hits_shown": 5})
    return rows


def records(**kw: Any) -> list[trial_score.Trial]:
    return trial_records(ORDER, coach_lines(**kw))


# ---- the McNemar p ----------------------------------------------------------------------------------

def two_sided_by_hand(b: int, c: int) -> float:
    """Every split of b + c discordant trials that is no more likely than the one seen, each side 1 in 2."""
    n = b + c
    seen = math.comb(n, b)
    return sum(math.comb(n, i) for i in range(n + 1) if math.comb(n, i) <= seen) / 2**n


def test_the_exact_mcnemar_p() -> None:
    assert mcnemar_exact(0, 0) == 1.0  # they never disagreed
    assert mcnemar_exact(5, 0) == pytest.approx(2 / 32)  # all five one way: 2 x (1/2)^5
    assert mcnemar_exact(6, 0) == pytest.approx(2 / 64) and mcnemar_exact(6, 0) < 0.05 < mcnemar_exact(5, 0)
    assert mcnemar_exact(3, 1) == pytest.approx(10 / 16)  # 2 x (4 + 1) / 16
    assert mcnemar_exact(2, 2) == 1.0 and mcnemar_exact(1, 1) == 1.0  # an even split, capped at 1
    assert mcnemar_exact(10, 2) == pytest.approx(2 * (66 + 12 + 1) / 4096)
    for b in range(0, 9):
        for c in range(0, 9):
            assert mcnemar_exact(b, c) == pytest.approx(mcnemar_exact(c, b))  # two-sided: the order doesn't matter
            assert mcnemar_exact(b, c) == pytest.approx(two_sided_by_hand(b, c)), (b, c)
    with pytest.raises(ValueError, match="negative"):
        mcnemar_exact(-1, 2)


def test_the_count_is_in_trial_scores_own_shape() -> None:
    for right, n, chance in [(0, 0, 0.25), (1, 2, 0.25), (7, 16, 0.25), (8, 16, 0.25), (7, 16, 0.2), (12, 12, 0.5)]:
        assert eyes_score.count(right, n, chance) == trial_score._count(right, n, chance)


# ---- which trials, and who was right ----------------------------------------------------------------

def test_the_trials_and_the_coachs_score_are_c1s_own() -> None:
    recs = records()
    c1 = summarise(recs)
    e = compare(recs, vision_rows())
    assert [t["trial"] for t in e["trials"]] == FAULTS and e["fault_trials"] == 16 and e["trials_played"] == 20
    assert all(t["condition"] in FAULT_CONDITIONS for t in e["trials"])  # no play-normally trial is in it
    named = c1["named_fault"]
    for key in ("right", "of", "chance", "p_value", "bar", "met", "wilson_95", "declines", "no_answer"):
        assert e["instruments"][key] == named[key], key
    assert (e["instruments"]["right"], e["instruments"]["of"], e["instruments"]["met"]) == (9, 16, True)
    assert e["instruments"]["same_as"] == "c1.named_fault" and e["instruments"]["label"] == c1["label"]
    by_trial = {t.trial: t for t in recs}
    for row in e["trials"]:  # right or wrong on each trial is the record's own named_fault, never worked out again
        assert row["instruments_right"] is by_trial[row["trial"]].named_fault
        assert (row["instruments_answer"], row["instruments_fix"]) == (by_trial[row["trial"]].answer,
                                                                       by_trial[row["trial"]].fix)
    assert e["label"] == "MEASURED" and "result" in e and e["rule"] == eyes_score.RULE
    assert "met" not in e  # it has no bar of its own: the page's chip must not say met or missed


def test_the_eyes_are_right_only_when_they_name_the_trials_own_condition() -> None:
    e = compare(records(), vision_rows())
    rows = {t["trial"]: t for t in e["trials"]}
    assert [t for t in FAULTS if rows[t]["eyes_right"]] == list(EYES_RIGHT)
    assert rows["T03"]["eyes_said"] == "normal" and rows["T03"]["eyes_right"] is False  # "play normally": a miss
    assert rows["T04"]["eyes_said"] is None and rows["T04"]["eyes_status"] == "refused"  # a refusal: a miss
    assert rows["T08"]["eyes_said"] == WRONG[ORDER["T08"]] and rows["T08"]["eyes_right"] is False
    assert (e["eyes"]["right"], e["eyes"]["of"]) == (7, 16)
    assert (e["eyes"]["said_play_normally"], e["eyes"]["no_answer"]) == (1, 1)
    # the eyes' right answer on a play-normally trial (T05) is in vision_eval's all-20 score, never in this one
    assert "T05" not in rows and sum(r["right"] for r in vision_rows()) == 8


def test_the_bar_is_c1s_at_1_in_4_and_chance_is_given_both_ways() -> None:
    eyes = compare(records(), vision_rows())["eyes"]
    assert (eyes["bar"], eyes["chance"]) == (bar(16, CHANCE_NAMED), 0.25) == (8, 0.25)
    assert eyes["met"] is False  # 7 of 16: under C1's bar of 8, though an even guess's bar is 7
    assert eyes["even_guess"]["chance"] == 0.2 and eyes["even_guess"]["bar"] == bar(16, 0.2) == 7
    assert eyes["p_value"] == round(binomial_tail(7, 16, 0.25), 4)
    assert eyes["even_guess"]["p_value"] == round(binomial_tail(7, 16, 0.2), 4)
    assert eyes["even_guess"]["p_value"] < 0.05 < eyes["p_value"]  # why the two chances are both reported
    lo, hi = wilson(7, 16) or (0, 0)
    assert eyes["wilson_95"] == [round(lo, 3), round(hi, 3)]
    assert compare(records(), vision_rows(right=(*EYES_RIGHT, "T13")))["eyes"]["met"] is True  # 8 of 16 reaches it


def test_fewer_fault_trials_played_use_c1s_bar_for_that_many() -> None:
    played = [t for t in TRIAL_IDS if t <= "T15"]  # 12 fault trials and 3 play normally
    recs = records(trials=played)
    e = compare(recs, vision_rows())
    assert (e["trials_played"], e["fault_trials"]) == (15, 12)
    assert e["instruments"]["bar"] == e["eyes"]["bar"] == bar(12, CHANCE_NAMED) == 7
    assert [t["trial"] for t in e["trials"]] == [t for t in FAULTS if t <= "T15"]
    none = compare(records(trials=[]), vision_rows())  # nothing played: nothing to count, and nothing invented
    assert (none["fault_trials"], none["eyes"]["bar"], none["eyes"]["met"], none["paired"]["mcnemar_p"]) == (0, None,
                                                                                                             None, 1.0)
    assert "too few" in none["reading"]


def test_the_paired_table_counts_the_same_trials_four_ways() -> None:
    p = compare(records(), vision_rows())["paired"]
    assert (p["both_right"], p["only_instruments_right"], p["only_eyes_right"], p["both_wrong"]) == (5, 4, 2, 5)
    assert p["of"] == 16 == p["both_right"] + p["only_instruments_right"] + p["only_eyes_right"] + p["both_wrong"]
    assert p["discordant"] == 6 and p["mcnemar_p"] == round(mcnemar_exact(4, 2), 4) == 0.6875
    assert p["differ"] is False and p["alpha"] == 0.05
    wide = compare(records(right=tuple(FAULTS), declines=()), vision_rows(right=tuple(FAULTS[:8])))["paired"]
    assert (wide["only_instruments_right"], wide["only_eyes_right"]) == (8, 0)
    assert wide["mcnemar_p"] == round(2 / 256, 4) and wide["differ"] is True
    by = compare(records(), vision_rows())["by_condition"]
    assert list(by) == list(FAULT_CONDITIONS) and all(v["of"] == 4 for v in by.values())
    assert sum(v["instruments_right"] for v in by.values()) == 9 and sum(v["eyes_right"] for v in by.values()) == 7


def test_the_reading_says_so_when_the_eyes_alone_reach_the_bar() -> None:
    def reading(coach: tuple[str, ...], eyes: tuple[str, ...]) -> str:
        return compare(records(right=coach, declines=()), vision_rows(right=eyes))["reading"]

    nine, three = tuple(FAULTS[:9]), tuple(FAULTS[:3])
    both = reading(nine, nine)
    assert both.startswith("Both reached the bar of 8. The eyes alone named the fault")
    assert "right and wrong on the same trials" in both
    assert reading(three, nine).startswith("The eyes alone named the fault: they reached the bar of 8")
    only_coach = reading(nine, three)
    assert only_coach.startswith("The instruments reached the bar of 8 and the eyes alone did not")
    assert "the instruments named more faults, by more than chance would explain (exact McNemar p = 0.031)" in only_coach
    assert "can't tell them apart" not in only_coach  # 6 trials to 0
    assert reading(three, three).startswith("Neither reached the bar of 8.")
    apart = compare(records(), vision_rows())["reading"]
    assert "can't tell them apart on 16 trials (exact McNemar p = 0.688), which doesn't show they are equal" in apart
    assert reading(tuple(FAULTS[:8]), tuple(FAULTS[8:])).count("eyes named more") == 0  # 8 against 8: an even split


def test_it_refuses_to_compare_trials_the_two_do_not_share() -> None:
    recs = records()
    with pytest.raises(EyesScoreError, match="T19 has no vision answer line"):
        compare(recs, vision_rows(trials=TRIAL_IDS[:18]))
    other = vision_rows()
    other[0] = {**other[0], "given": "early"}
    with pytest.raises(EyesScoreError, match="T01 was scored against two different orders"):
        compare(recs, other)
    bent = vision_rows()
    bent[2] = {**bent[2], "right": True}  # "normal" on an open-face trial marked right
    with pytest.raises(EyesScoreError, match="T03: the vision eval's own row"):
        pairs(recs, bent)
    assert compare(recs, vision_rows(), mock=True)["label"] == "MOCK"
    assert compare(recs, vision_rows(), mock=True)["result"].startswith("MOCK: On the same 16 fault trials")


def test_c1_in_results_must_be_the_same_count() -> None:
    recs = records()
    e = {**compare(recs, vision_rows()), "session": TRIAL_SESSION}
    c1 = {**json.loads(json.dumps(summarise(recs))), "session": TRIAL_SESSION}
    assert c1_mismatch(c1, e) is None
    assert c1_mismatch(None, e) == c1_mismatch({"result": "not measured yet"}, e) == "results.json has no scored c1 yet"
    assert "session 2026-12-08-trial, not 2026-12-09-trial" in (c1_mismatch({**c1, "session": "2026-12-08-trial"}, e) or "")
    assert "a dry run" in (c1_mismatch({**c1, "dry_run": True}, e) or "")
    early = {**json.loads(json.dumps(summarise(records(trials=TRIAL_IDS[:10])))), "session": TRIAL_SESSION}
    assert "8 fault trials named with 10 trials played" in (c1_mismatch(early, e) or "")
    flipped = json.loads(json.dumps(c1))
    for row in flipped["trials"]:  # the same count, but T01 and T12 swapped
        if row["trial"] in ("T01", "T12"):
            row["named_fault"] = not row["named_fault"]
    assert "scores a fault trial differently" in (c1_mismatch(flipped, e) or "")


def test_the_rule_is_in_the_docs_before_the_trials() -> None:
    claims = CLAIMS.read_text(encoding="utf-8")
    c1 = claims.split("## C1 ")[1].split("\n## ")[0]
    [para] = [line for line in c1.splitlines() if line.startswith("- Beside C1: eyes against instruments")]
    for words in ("never instead of it", "1 time in 5", "1 time in 4", f"{bar(16, CHANCE_NAMED)} of 16", "McNemar",
                  "the eyes alone named the fault", "`eyes_vs_instruments`", "play normally"):
        assert words in para, words
    rules = TRIAL_RULES.read_text(encoding="utf-8")
    beside = rules.split("### Beside the main result, never instead of it")[1].split("\n### ")[0]
    [bullet] = re.findall(r"^- \*\*Eyes against instruments.*?(?=^- |\Z)", beside, re.M | re.S)
    for words in ("trial_score.bar", "1 in 4", "1 time in 5", "McNemar", "check_commitment", "MOCK",
                  "play normally", "the eyes alone named the fault"):
        assert words in bullet, words


# ---- scripts/vision_eval.py writes it ------------------------------------------------------------------

@pytest.fixture(scope="module")
def tr() -> ModuleType:
    spec = importlib.util.spec_from_file_location("trial_report", TRIAL_REPORT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


SALT = "5a" * 16


def commit(tmp_path: Path, order: dict[str, str] = ORDER, **extra: Any) -> None:
    """The order's commitment as the trial log's first line, with its salt beside it (scripts/blind_trial.py draw)."""
    trials = tmp_path / "trials"
    trial_log.append(trials / PREDICTIONS_FILE, {
        "kind": trial_run.ORDER_KIND, "id": "order-test", "time": "2026-12-04T18:00:00+00:00",
        "session": TRIAL_SESSION, "trials": len(order), "sha256": trial_run.commitment(order, SALT), **extra})
    (trials / trial_run.SALT_FILE).write_text(SALT + "\n", encoding="utf-8")


def court_for(ve: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, **kw: Any) -> Court:  # noqa: F811
    """The made-up day as a trial log: the coach's fixes and declines of COACH_RIGHT and COACH_DECLINES."""
    fixes = {t: {"fix": RIGHT_FIX[ORDER[t]] if t in COACH_RIGHT else WRONG_FIX[ORDER[t]], "basis": RULES_BASIS}
             for t in FAULTS}
    kw.setdefault("declines", (*NORMALS, *COACH_DECLINES))
    return Court(ve, tmp_path, monkeypatch, prediction=fixes, **kw)


def eyes_replies(trials: list[str] = TRIAL_IDS) -> list[Any]:
    return [message(stop="refusal") if eyes_answer(t) is None else message(eyes_answer(t)) for t in trials]


def report(tr: ModuleType, court: Court, tmp_path: Path) -> int:
    """scripts/trial_report.py on the court's log: writes c1 the way aryan's first command does."""
    return tr.main(["--log", str(court.log), "--results", str(court.results), "--sessions-dir",
                    str(tmp_path / "no-sessions")])


def results(court: Court) -> dict[str, Any]:
    return json.loads(court.results.read_text(encoding="utf-8"))


def test_trial_report_then_vision_eval_writes_it_beside_c1(ve: ModuleType, tr: ModuleType, tmp_path: Path,  # noqa: F811
                                                           monkeypatch: pytest.MonkeyPatch,
                                                           capsys: pytest.CaptureFixture[str]) -> None:
    commit(tmp_path)
    court = court_for(ve, tmp_path, monkeypatch)
    assert report(tr, court, tmp_path) == 0
    c1 = results(court)["c1"]
    assert c1["named_fault"]["right"] == 9 and c1["order_commitment"]["status"] == "verified"
    court.replies(eyes_replies())
    assert court.main() == 0
    assert court.order_reads == [20]  # the order is still read once, and only after all 20 answers were logged
    written = results(court)
    assert list(written) == ["c1", "eyes_vs_instruments", "vision_eval"] and written["c1"] == c1  # c1 untouched
    lines = {line["trial"]: line for line in court.lines()}
    alone = ve.score(lines, ORDER, session=TRIAL_SESSION, answers_path=court.answers)
    vision = written["vision_eval"]
    assert {k: v for k, v in vision.items() if k != "scored_at"} == {k: v for k, v in alone.items() if k != "scored_at"}
    assert (vision["right"], vision["of"], vision["chance"]) == (8, 20, 0.2)  # the all-20 score is as it was

    e = written["eyes_vs_instruments"]
    assert (e["label"], e["session"], e["dry_run"], e["script"]) == ("MEASURED", TRIAL_SESSION, False,
                                                                    "scripts/vision_eval.py")
    assert (e["instruments"]["right"], e["eyes"]["right"], e["fault_trials"]) == (9, 7, 16)
    assert {k: e["instruments"][k] for k in ("right", "of", "bar", "met", "p_value", "wilson_95")} == \
        {k: c1["named_fault"][k] for k in ("right", "of", "bar", "met", "p_value", "wilson_95")}
    assert (e["paired"]["both_right"], e["paired"]["only_instruments_right"], e["paired"]["only_eyes_right"],
            e["paired"]["both_wrong"], e["paired"]["mcnemar_p"]) == (5, 4, 2, 5, 0.6875)
    assert e["order_commitment"] == c1["order_commitment"] and e["order_commitment"]["verified"] is True
    assert e["answers_last_hash"] == court.lines()[-1]["hash"] == vision["answers_last_hash"]
    assert e["trial_log_last_hash"] == trial_log.read_log(court.log)[-1]["hash"]
    assert [t["trial"] for t in e["trials"]] == FAULTS and e["model"] == vision["model"]
    out = capsys.readouterr().out
    assert "Eyes against instruments: On the same 16 fault trials" in out and "wrote eyes_vs_instruments" in out
    assert "The instruments reached the bar of 8 and the eyes alone did not" in out


def test_run_the_other_way_round_it_waits_for_c1(ve: ModuleType, tr: ModuleType, tmp_path: Path,  # noqa: F811
                                                 monkeypatch: pytest.MonkeyPatch,
                                                 capsys: pytest.CaptureFixture[str]) -> None:
    court = court_for(ve, tmp_path, monkeypatch)  # no commitment line: an order made before commitments
    court.replies(eyes_replies())
    assert court.main() == 0
    assert list(results(court)) == ["c1", "vision_eval"]  # the placeholder c1 is no count to stand beside
    out = capsys.readouterr().out
    assert "eyes_vs_instruments not written yet: results.json has no scored c1 yet" in out
    assert "run scripts/trial_report.py first" in out

    assert report(tr, court, tmp_path) == 0
    court.no_client()  # the second run asks nothing: every trial has its answer line
    assert court.main() == 0
    e = results(court)["eyes_vs_instruments"]
    assert (e["instruments"]["right"], e["eyes"]["right"]) == (9, 7)
    assert e["order_commitment"]["status"] == "no commitment in the trial log" and len(court.lines()) == 20

    stale = results(court)
    stale["c1"]["named_fault"]["right"] = 10  # c1 no longer the count the log gives
    del stale["eyes_vs_instruments"]
    court.results.write_text(json.dumps(stale), encoding="utf-8")
    assert court.main() == 0 and "eyes_vs_instruments" not in results(court)
    assert "c1 in results.json has 10 of 16 fault trials named" in capsys.readouterr().out


def test_nothing_is_written_from_mock(ve: ModuleType, tr: ModuleType, tmp_path: Path,  # noqa: F811
                                      monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    court = court_for(ve, tmp_path, monkeypatch, sheets=StubSheets(mock=True))
    assert report(tr, court, tmp_path) == 0  # a real c1 is there, so only MOCK is holding the comparison back
    before = court.results.read_text(encoding="utf-8")
    court.replies(eyes_replies())
    assert court.main() == 0
    assert court.results.read_text(encoding="utf-8") == before
    out = capsys.readouterr().out
    assert "Eyes against instruments: MOCK: On the same 16 fault trials" in out and "results.json not touched" in out

    court.no_client()
    assert court.main("--no-write") == 0 and court.results.read_text(encoding="utf-8") == before

    mock_dir = tmp_path / "mock"
    monkeypatch.setattr(ve, "MOCK_DIR", mock_dir)
    for line in coach_lines():
        trial_log.append(mock_dir / "trials" / PREDICTIONS_FILE, {**line, "session": "mock-2026-12-05", "mock": True})
        if line["kind"] == "prediction":
            trial_log.append(mock_dir / "trials" / PREDICTIONS_FILE, {
                "kind": "retest", "id": f"retest-{line['trial']}", "prediction_id": line["id"],
                "session": "mock-2026-12-05", "mock": True})
    (mock_dir / "trials" / "order.json").write_text(json.dumps(ORDER), encoding="utf-8")
    for trial in TRIAL_IDS:
        trial_log.append(mock_dir / "trials" / "vision_eval.jsonl", {
            "kind": "vision_answer", "id": f"v-{trial}", "session": "mock-2026-12-05", "trial": trial, "mock": True,
            "status": "answered" if eyes_answer(trial) else "refused", "answer": eyes_answer(trial), "hit_ids": [],
            "sheets": [], "no_sheet": [], "reference": {}})
    assert ve.main(["--mock", "--results", str(court.results)]) == 0  # the MOCK practice log, already answered
    assert court.results.read_text(encoding="utf-8") == before
    assert "Eyes against instruments: MOCK:" in capsys.readouterr().out


def test_nothing_is_written_before_the_trials_and_the_answers_are_complete(
        ve: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    court = court_for(ve, tmp_path, monkeypatch, trials=TRIAL_IDS[:19])  # T20 not played yet
    c1 = {**json.loads(json.dumps(summarise(trial_records(ORDER, trial_log.read_log(court.log))))),
          "session": TRIAL_SESSION}
    court.results.write_text(json.dumps({"c1": c1}), encoding="utf-8")  # c1 scored partway, as trial_report would
    before = court.results.read_text(encoding="utf-8")
    court.no_client()
    assert court.main() == 2 and court.results.read_text(encoding="utf-8") == before and court.order_reads == []

    trial_log.append(court.log, {"kind": "decline", "id": "decline-T20", "session": TRIAL_SESSION, "mock": False,
                                 "trial": "T20", "hit_ids": []})
    down = anthropic.APIConnectionError(request=httpx.Request("POST", "https://api.anthropic.com/v1/messages"))
    court.replies([*eyes_replies(TRIAL_IDS[:12]), down])
    assert court.main() == 1  # 12 answers logged, 8 to go: the order is not read and nothing is compared
    assert court.results.read_text(encoding="utf-8") == before and court.order_reads == []
    assert len(court.lines()) == 12

    court.replies(eyes_replies(TRIAL_IDS[12:]))
    assert court.main() == 0  # finished now, but c1 in results.json is still the count from 19 trials
    assert "eyes_vs_instruments" not in results(court) and court.order_reads == [20]


def test_an_order_that_does_not_match_its_commitment_is_never_compared(
        ve: ModuleType, tr: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,  # noqa: F811
        capsys: pytest.CaptureFixture[str]) -> None:
    swapped = {**ORDER, "T01": ORDER["T02"], "T02": ORDER["T01"]}  # still four of each, but not the order played
    commit(tmp_path, swapped)
    court = court_for(ve, tmp_path, monkeypatch)
    assert report(tr, court, tmp_path) == 1  # trial_report refuses too, so c1 stays the placeholder
    court.replies(eyes_replies())
    assert court.main() == 1
    err = capsys.readouterr().err
    assert "eyes_vs_instruments not written: the secret order does not match its commitment" in err
    assert list(results(court)) == ["c1", "vision_eval"]

    # even with a c1 that agrees, a mismatched order is refused: the commitment is checked first
    good = {**json.loads(json.dumps(summarise(trial_records(ORDER, trial_log.read_log(court.log))))),
            "session": TRIAL_SESSION}
    court.results.write_text(json.dumps({"c1": good}), encoding="utf-8")
    court.no_client()
    assert court.main() == 1 and "eyes_vs_instruments" not in results(court)

    (court.log.parent / trial_run.SALT_FILE).unlink()  # no salt: it can't be checked, and the entry says so
    assert court.main() == 0
    assert results(court)["eyes_vs_instruments"]["order_commitment"]["status"] == "can't check: the salt file is missing"


def test_a_dry_run_is_never_written(ve: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,  # noqa: F811
                                    capsys: pytest.CaptureFixture[str]) -> None:
    commit(tmp_path, dry_run=True)
    court = court_for(ve, tmp_path, monkeypatch)
    c1 = {**json.loads(json.dumps(summarise(trial_records(ORDER, trial_log.read_log(court.log))))),
          "session": TRIAL_SESSION}
    court.results.write_text(json.dumps({"c1": c1}), encoding="utf-8")
    court.replies(eyes_replies())
    assert court.main() == 0
    assert "eyes_vs_instruments" not in results(court)
    out = capsys.readouterr().out
    assert "Eyes against instruments: DRY RUN on made-up or old hits, not a result" in out
    assert "a dry run or MOCK never goes into results.json" in out
