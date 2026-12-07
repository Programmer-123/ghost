"""What each sensor buys, the scoring (sensors/score.py): counts, comparisons, the reading and the figure.

Everything here is made up for the tests: the order, the coach's decisions and each world's answers. Nothing is
replayed, so these run at once. The replay itself is in test_sensor_replay.py.
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import pytest

from coach.eyes_score import c1_mismatch, mcnemar_exact
from coach.rules_fix import RULES_BASIS
from coach.trial_design import CHANCE_NAMED, CONDITIONS, FAULT_CONDITIONS, FAULT_FIXES
from coach.trial_score import bar, binomial_tail, summarise, trial_records, wilson
from sensors import replay as sr
from sensors import score as ss

ROOT = Path(__file__).resolve().parents[3]
CLAIMS = ROOT / "docs" / "showcase" / "CLAIMS.md"
TRIAL_RULES = ROOT / "docs" / "showcase" / "TRIAL_RULES.md"
DECISIONS = ROOT / "docs" / "showcase" / "DECISIONS.md"

SESSION = "2026-12-09-trial"
TRIAL_IDS = [f"T{i:02d}" for i in range(1, 21)]
# late, early, open, closed, normal, four times over: T01 late, T02 early, T03 open, T04 closed, T05 normal, ...
ORDER = {t: CONDITIONS[i % len(CONDITIONS)] for i, t in enumerate(TRIAL_IDS)}
FAULTS = [t for t in TRIAL_IDS if ORDER[t] != "normal"]
NORMALS = [t for t in TRIAL_IDS if ORDER[t] == "normal"]
CONTACT = [t for t in FAULTS if ORDER[t] in ("late", "early")]
FACE = [t for t in FAULTS if ORDER[t] in ("open", "closed")]
RIGHT_FIX = {c: fixes[0] for c, fixes in FAULT_FIXES.items() if fixes}
SHOULDER = "turn_shoulders_more"  # a real fix that names none of the four faults
DECLINE, NOTHING, MISSING = "decline", "no answer", "not replayed"


def coach_lines(right: list[str], declines: list[str] = (), silent: list[str] = ()) -> list[dict[str, Any]]:
    """The court's decisions: the fix that names the fault on `right`, a decline on `declines` and every play
    normally, nothing logged on `silent`, and the shoulder fix on the rest."""
    out = []
    for t in TRIAL_IDS:
        if t in silent:
            continue
        base = {"trial": t, "session": SESSION, "mock": False, "basis": RULES_BASIS}
        if ORDER[t] == "normal" or t in declines:
            out.append({"kind": "decline", "id": f"decline-{t}", **base})
        else:
            out.append({"kind": "prediction", "id": f"pred-{t}", **base,
                        "fix": RIGHT_FIX[ORDER[t]] if t in right else SHOULDER})
    return out


def records(right: list[str], *, played: list[str] = TRIAL_IDS, **kw: Any) -> list[Any]:
    lines = [e for e in coach_lines(right, **kw) if e["trial"] in played]
    return trial_records(ORDER, lines, session=SESSION, played=set(played))


def answer(trial: str, what: str) -> dict[str, Any]:
    if what in (DECLINE, NOTHING):
        return {"answer": what, "fix": None, "found_by": None}
    by = "change from the usual swing" if what.startswith("contact") else "height rule"
    return {"answer": "prediction", "fix": what, "found_by": by if what != SHOULDER else "aim rule"}


def answers(right: dict[str, list[str]], other: dict[str, dict[str, str]] | None = None,
            trials: list[str] = TRIAL_IDS) -> dict[str, Any]:
    """Each world's answers: the fix that names the fault on its `right` trials, a decline on play normally, the
    shoulder fix on the rest, and whatever `other` says for single trials (MISSING leaves the trial out)."""
    worlds = {}
    for w in sr.WORLDS:
        got = {}
        for t in trials:
            what = (other or {}).get(w.key, {}).get(t)
            if what is None:
                what = (DECLINE if ORDER[t] == "normal" else RIGHT_FIX[ORDER[t]] if t in right[w.key] else SHOULDER)
            if what != MISSING:
                got[t] = answer(t, what)
        worlds[w.key] = {"name": w.name, "what": w.what, "hidden": list(w.hidden), "trials": got}
    record = {"format": sr.FORMAT, "session": SESSION, "decider": sr.DECIDER, "worlds": worlds,
              "decided_at": "2026-12-09T20:00:00+00:00",
              "baseline": {"baseline_reproduces_frozen": True, "tables_copy_exactly": True},
              "trials_without_baseline": [t for t in TRIAL_IDS if t not in trials]}
    return {**record, "sha256": sr.digest(record)}


# One made-up day. The ball alone names seven of the eight face faults and no contact fault. The skeleton adds
# every contact fault but two faces go; the watch adds one face fault to the ball and skeleton.
DAY = {"ball": FACE[:7], "camera": CONTACT + FACE[:5], "watch": FACE[:7], "both": CONTACT + FACE[:6]}
COURT_RIGHT = CONTACT[:6] + FACE[:4]


def day_entry(**kw: Any) -> dict[str, Any]:
    return ss.score(records(COURT_RIGHT), answers(DAY, **kw))


# ---- the counts ---------------------------------------------------------------------------------------

def test_each_world_is_counted_on_c1s_own_trials_against_c1s_bar() -> None:
    e = day_entry()
    assert (e["label"], e["replayed"], e["fault_trials"], e["trials_played"]) == ("REPLAYED", True, 16, 20)
    assert e["bar"] == bar(16, CHANCE_NAMED) == 8 and e["chance"] == CHANCE_NAMED
    assert e["p_at_bar"] == round(binomial_tail(8, 16, CHANCE_NAMED), 4)
    want = {"ball": 7, "camera": 13, "watch": 7, "both": 14}
    for key, right in want.items():
        named = e["worlds"][key]["named_fault"]
        assert (named["right"], named["of"], named["bar"], named["met"]) == (right, 16, 8, right >= 8), key
        assert named["p_value"] == round(binomial_tail(right, 16, CHANCE_NAMED), 4)
        lo, hi = wilson(right, 16)
        assert named["wilson_95"] == [round(lo, 3), round(hi, 3)]
        assert sum(c["right"] for c in named["by_condition"].values()) == right
        assert named["by_family"]["contact"]["right"] + named["by_family"]["face"]["right"] == right
        assert named["by_family"]["contact"]["of"] == named["by_family"]["face"]["of"] == 8
    assert e["worlds"]["ball"]["named_fault"]["by_family"] == {"contact": {"right": 0, "of": 8},
                                                               "face": {"right": 7, "of": 8}}
    assert e["worlds"]["camera"]["named_fault"]["by_family"]["contact"] == {"right": 8, "of": 8}
    assert (e["named_ball_only"], e["named_ball_and_skeleton"], e["named_ball_and_watch"], e["named_all_three"]) == (
        7, 13, 7, 14)
    assert e["worlds"]["both"]["hidden_columns"] == [] and "elbow_deg" in e["worlds"]["watch"]["hidden_columns"]


def test_the_count_on_court_is_c1s_own_and_is_never_changed() -> None:
    recs = records(COURT_RIGHT, declines=[FAULTS[-1]], silent=[FAULTS[-2]])
    c1 = summarise(recs)
    e = ss.score(recs, answers(DAY))
    court = e["on_court"]
    for k in ("right", "of", "chance", "p_value", "bar", "met", "wilson_95", "declines", "no_answer"):
        assert court[k] == c1["named_fault"][k], k
    assert (court["right"], court["declines"], court["no_answer"], court["same_as"]) == (10, 1, 1, "c1.named_fault")
    assert court["by_family"] == {"contact": {"right": 6, "of": 8}, "face": {"right": 4, "of": 8}}
    assert e["named_on_court"] == 10 and court["label"] == c1["label"] and court["decided_by"] == c1["decided_by"]
    # the check scripts/vision_eval.py uses says results.json's c1 is the same count, and notices when it isn't
    c1["session"] = e["session"] = SESSION
    assert c1_mismatch(c1, ss.c1_view(e)) is None
    other = summarise(records(COURT_RIGHT[:-1]))
    other["session"] = SESSION
    assert "9 of 16" in c1_mismatch(other, ss.c1_view(e))
    assert "session" in c1_mismatch({**c1, "session": "2026-12-08-trial"}, ss.c1_view(e))


def test_a_decline_no_answer_and_a_trial_never_replayed_are_each_a_miss() -> None:
    t_decline, t_nothing, t_missing = CONTACT[0], CONTACT[1], CONTACT[2]
    e = day_entry(other={"both": {t_decline: DECLINE, t_nothing: NOTHING, t_missing: MISSING}})
    named = e["worlds"]["both"]["named_fault"]
    assert (named["right"], named["declines"], named["no_answer"]) == (11, 1, 2)
    rows = {r["trial"]: r for r in e["trials"]}
    assert rows[t_decline]["both"] == {"answer": "decline", "fix": None, "found_by": None, "named_fault": False}
    assert rows[t_nothing]["both"]["answer"] == rows[t_missing]["both"]["answer"] == "no answer"
    assert rows[t_missing]["both"]["named_fault"] is False
    assert rows[t_decline]["camera"]["named_fault"] is True  # the other worlds are untouched


def test_a_fix_on_a_play_normally_trial_is_a_false_alarm_and_never_counts() -> None:
    e = day_entry(other={"watch": {NORMALS[0]: "close_face", NORMALS[1]: NOTHING}})
    assert e["worlds"]["watch"]["play_normally"] == {"of": 4, "declined": 2, "false_alarms": ["close_face"],
                                                     "no_answer": 1}
    assert e["worlds"]["both"]["play_normally"] == {"of": 4, "declined": 4, "false_alarms": [], "no_answer": 0}
    assert e["worlds"]["watch"]["named_fault"]["right"] == 7  # the count is of fault trials only
    rows = {r["trial"]: r for r in e["trials"]}
    assert rows[NORMALS[0]]["watch"] == {"answer": "fix", "fix": "close_face", "found_by": "height rule",
                                         "named_fault": None}


def test_only_the_trials_c1_counts_as_played_are_scored() -> None:
    played = TRIAL_IDS[:10]  # time ran out after ten: 8 fault trials and 2 play normally
    recs = records([t for t in COURT_RIGHT if t in played], played=played)
    e = ss.score(recs, answers(DAY, trials=TRIAL_IDS[:12]))  # the replay holds two trials C1 doesn't count
    assert (e["fault_trials"], e["trials_played"], e["bar"]) == (8, 10, bar(8, CHANCE_NAMED))
    assert e["result"].startswith("On the same 8 fault trials (10 of 20 trials played), decided again by the code")
    assert [r["trial"] for r in e["trials"]] == played and e["answers_not_counted"] == ["T11", "T12"]
    assert e["worlds"]["both"]["named_fault"]["of"] == 8 and e["control_vs_court"]["of"] == 10
    # a trial C1 counts that the replay couldn't decide is named, and is a miss
    e = ss.score(recs, answers(DAY, trials=TRIAL_IDS[:8]))
    assert e["trials_without_baseline"] == ["T09", "T10"] and e["answers_not_counted"] == []
    assert {r["trial"]: r["both"]["answer"] for r in e["trials"]}["T09"] == "no answer"


def test_how_a_right_answer_was_found_is_tallied() -> None:
    e = day_entry()
    ball = e["worlds"]["ball"]
    assert ball["right_found_by"] == {"height rule": 7} and ball["right_from_the_ball"] == 7
    assert e["worlds"]["both"]["right_found_by"] == {"change from the usual swing": 8, "height rule": 6}
    assert e["worlds"]["both"]["right_from_the_ball"] == 6


def test_the_control_is_set_against_the_courts_own_answers() -> None:
    e = day_entry()
    court = {r["trial"]: r["court"]["fix"] for r in e["trials"]}
    both = {r["trial"]: r["both"]["fix"] for r in e["trials"]}
    assert e["control_vs_court"]["same_answer"] == sum(court[t] == both[t] for t in TRIAL_IDS)
    assert e["control_vs_court"]["of"] == 20
    same = ss.score(records(DAY["both"]), answers(DAY))  # a court that logged what the all-three world logs
    assert same["control_vs_court"]["same_answer"] == 20
    # a decline is not the same answer as nothing at all, though neither names a fix
    t_declined, t_silent = FAULTS[0], FAULTS[1]
    court = records(DAY["both"], declines=[t_declined], silent=[t_silent])

    def agree(control: dict[str, str]) -> int:
        return ss.score(court, answers(DAY, other={"both": control}))["control_vs_court"]["same_answer"]

    assert agree({t_declined: DECLINE, t_silent: NOTHING}) == 20  # a decline for a decline, nothing for nothing
    assert agree({t_declined: NOTHING, t_silent: NOTHING}) == 19
    assert agree({t_declined: DECLINE, t_silent: DECLINE}) == 19
    assert agree({t_declined: MISSING, t_silent: MISSING}) == 19  # never replayed is nothing, not a decline


def test_the_answers_must_hold_exactly_the_four_worlds() -> None:
    bad = answers(DAY)
    del bad["worlds"]["watch"]
    with pytest.raises(ss.SensorScoreError, match="exactly the worlds"):
        ss.score(records(COURT_RIGHT), bad)
    with pytest.raises(ss.SensorScoreError):
        ss.score(records(COURT_RIGHT), {"worlds": None})


# ---- the comparisons -------------------------------------------------------------------------------------

def test_the_main_comparison_is_what_the_watch_adds_to_one_phone() -> None:
    e = day_entry()
    steps = {(s["from"], s["to"]): s for s in e["comparisons"]}
    assert list(steps) == [("camera", "both"), ("watch", "both"), ("ball", "camera"), ("ball", "watch")]
    assert [s["primary"] for s in e["comparisons"]] == [True, False, False, False]
    main = steps["camera", "both"]
    assert (main["adds"], main["both_right"], main["only_with"], main["only_without"], main["both_wrong"]) == (
        "the watch", 13, 1, 0, 2)
    assert main["mcnemar_p"] == round(mcnemar_exact(1, 0), 4) == 1.0 and main["differ"] is False
    assert e["watch_adds_mcnemar_p"] == main["mcnemar_p"]
    skeleton = steps["watch", "both"]  # eight contact faults gained, one face fault lost
    assert (skeleton["adds"], skeleton["only_with"], skeleton["only_without"]) == ("the skeleton", 8, 1)
    assert skeleton["mcnemar_p"] == round(mcnemar_exact(8, 1), 4) and skeleton["differ"] is True
    for s in e["comparisons"]:
        assert s["both_right"] + s["only_with"] + s["only_without"] + s["both_wrong"] == s["of"] == 16
        assert s["discordant"] == s["only_with"] + s["only_without"] and s["alpha"] == 0.05
        assert s["mcnemar_p"] == round(mcnemar_exact(s["only_with"], s["only_without"]), 4)
        assert s["differ"] is (mcnemar_exact(s["only_with"], s["only_without"]) < 0.05)
    assert steps["ball", "watch"]["discordant"] == 0 and steps["ball", "watch"]["mcnemar_p"] == 1.0


def test_six_trials_all_one_way_is_the_fewest_the_test_can_tell() -> None:
    assert ss.smallest_split() == 6 and mcnemar_exact(6, 0) < 0.05 <= mcnemar_exact(5, 0)
    assert any("at least 6 trials" in line for line in ss.limits())


# ---- the reading, worded before the trials ---------------------------------------------------------------

def reading(right: dict[str, list[str]]) -> str:
    return ss.score(records(COURT_RIGHT), answers(right))["reading"]


def test_the_reading_says_when_the_ball_alone_reached_the_bar() -> None:
    text = reading({"ball": FACE, "camera": FACE, "watch": FACE, "both": FACE})
    assert text.startswith("Reached the bar of 8: the ball alone, the ball and the skeleton, the ball and the watch, "
                           "all three.")
    assert "The ball's flight alone named the fault" in text
    assert "the watch changed nothing in naming the fault" in text
    assert "the skeleton changed nothing in naming the fault" in text
    assert "ball's flight alone" not in reading(DAY)  # seven of sixteen is under the bar
    assert reading(DAY).startswith("Reached the bar of 8: the ball and the skeleton, all three.")
    assert reading({k: [] for k in sr.WORLD_KEYS}).startswith("No world reached the bar of 8.")


def test_the_reading_says_nothing_about_a_sensor_when_no_fault_was_named_at_all() -> None:
    """Two worlds that both named nothing agree on every trial, and that says nothing about the sensor."""
    text = reading({k: [] for k in sr.WORLD_KEYS})
    assert ("With and without the watch, on top of the ball and the skeleton, the code named no fault at all, so "
            "these trials say nothing about what the watch adds.") in text
    assert "so these trials say nothing about what the skeleton adds." in text
    assert "changed nothing" not in text
    # one world naming nothing while the other names three is a difference, small as it is, not silence
    text = reading({"ball": [], "camera": [], "watch": FACE[:3], "both": FACE[:3]})
    assert "These trials can't tell the ball and the skeleton from the same with the watch" in text
    assert "on these trials the skeleton changed nothing in naming the fault" in text  # the same three with and without
    assert "say nothing about" not in text


def test_the_reading_never_calls_a_small_difference_nothing() -> None:
    text = reading(DAY)  # the watch added one trial: p = 1
    assert ("These trials can't tell the ball and the skeleton from the same with the watch (exact McNemar "
            "p = 1.000), which doesn't show the watch adds nothing.") in text
    assert "Adding the skeleton to the ball and the watch named more faults, by more than chance" in text


def test_the_reading_says_more_or_fewer_when_the_test_can_tell() -> None:
    more = reading({"ball": [], "camera": FACE[:2], "watch": [], "both": FACE})  # the watch adds six, loses none
    assert "Adding the watch to the ball and the skeleton named more faults, by more than chance would explain" in more
    assert f"p = {mcnemar_exact(6, 0):.3f}" in more
    fewer = reading({"ball": [], "camera": FACE, "watch": [], "both": FACE[:2]})
    assert "Adding the watch to the ball and the skeleton named fewer faults, by more than chance" in fewer


def test_too_few_trials_for_a_bar_says_so() -> None:
    played = ["T01", "T02", "T05"]  # two fault trials: even two of two happens by chance more than 5% of the time
    e = ss.score(records(["T01", "T02"], played=played), answers(DAY, trials=played))
    assert e["fault_trials"] == 2 and e["bar"] is None and e["p_at_bar"] is None
    assert e["worlds"]["both"]["named_fault"]["met"] is None
    assert e["reading"].startswith("2 fault trials played: too few for any count to beat chance")
    assert "no count is rare enough to be a bar" in e["result"]
    none = ss.score(records([], played=[]), answers(DAY, trials=[]))
    assert none["fault_trials"] == 0 and none["reading"].startswith("0 fault trials played")
    assert ss.ladder_svg(e).startswith("<svg") and ss.ladder_svg(none).startswith("<svg")


def test_the_result_sentence_carries_every_count() -> None:
    result = day_entry()["result"]
    assert result.startswith("On the same 16 fault trials, decided again by the code once the trials were over, the "
                             "fault was named in 7 from the ball alone, 13 from the ball and the skeleton, 7 from the "
                             "ball and the watch, and 14 from all three; the bar for each is 8. On court the coach "
                             "named 10.")
    assert result.endswith("named 1 more and 0 fewer (exact McNemar p = 1.000).")


# ---- what the evidence page shows ------------------------------------------------------------------------

def test_the_first_numbers_in_the_entry_are_the_ladder() -> None:
    """The evidence page shows an entry it has no card for as its first eight top-level numbers
    (app/ghost/evidence/cards.ts plainFigures), so the ladder comes first."""
    e = day_entry()
    numbers = [k for k, v in e.items() if isinstance(v, (int, float)) and k != "alpha"]
    assert numbers[:8] == ["fault_trials", "bar", "named_ball_only", "named_ball_and_skeleton",
                           "named_ball_and_watch", "named_all_three", "named_on_court", "watch_adds_mcnemar_p"]
    assert all(isinstance(e[k], str) and e[k] for k in ("claim", "result", "reading", "rule", "rules", "label"))
    assert len(e["limits"]) == 6 and "not the session recorded without that sensor" in e["limits"][0]
    assert "more permissive" in e["limits"][1]
    assert "a zero there is the code's rule order, not a finding" in e["limits"][2]


# ---- the figure -------------------------------------------------------------------------------------------

def test_the_ladder_draws_every_world_and_the_court() -> None:
    e = day_entry()
    svg = ss.ladder_svg(e)
    root = ET.fromstring(svg)  # well-formed
    ns = "{http://www.w3.org/2000/svg}"
    texts = [t.text for t in root.iter(f"{ns}text")]
    for label in ("Ball only", "Ball + skeleton", "Ball + watch", "All three", "On court (C1)", "C1's bar: 8",
                  "All fault trials (16)", "Contact faults (8)", "Face faults (8)"):
        assert label in texts, label
    titles = [t.text for t in root.iter(f"{ns}title")]
    assert "All three: 14 of 16 named" in titles and "Ball + skeleton: 8 of 8 named" in titles
    assert "On court (C1): 10 of 16 named" in titles and "Ball only: 7 of 8 named" in titles
    assert not any(t.startswith("Ball only: 0 of 8") for t in titles)  # a zero has no bar, only its number
    assert "DRY RUN" not in svg
    assert "DRY RUN on made-up hits, not a result." in ss.ladder_svg({**e, "dry_run": True})
    # orange and cyan mean the player and the ghost, and violet the reference: none of them is a sensor set here
    for reserved in ("#ff8a3d", "#5be7f0", "#9c86f2"):
        assert reserved not in svg.lower()
    assert root.get("role") == "img" and "decided again by the code" in root.get("aria-label")


# ---- the rule is written down before the trials ----------------------------------------------------------

def test_the_rule_is_in_the_docs_before_the_trials() -> None:
    claims = CLAIMS.read_text(encoding="utf-8")
    c1 = claims.split("## C1 ")[1].split("\n## ")[0]
    [para] = [line for line in c1.splitlines() if line.startswith("- Beside C1: what each sensor buys")]
    for words in ("before any trial", "`scripts/sensor_replay.py`", "the ball only", "RULES fix finder in every world",
                  f"{bar(16, CHANCE_NAMED)} of 16", "what the watch adds to one phone", "McNemar", "committed code",
                  "before the script opens the secret order", "the first answers stand", "`sensor_replay`", "REPLAYED",
                  "never instead of it", "the ball's flight alone named the fault",
                  "doesn't show the sensor adds nothing", f"at least {ss.smallest_split()} trials",
                  "not measured again", "not the session recorded without that sensor",
                  "say nothing about what that sensor adds",
                  "more permissive", "a zero there is the code's rule order, not a finding"):
        assert words in para, words
    # the worlds are never described as a session with a sensor left off
    for words in ("(no watch)", "(no skeleton)", "as if no watch"):
        assert words not in para, words
    rules = TRIAL_RULES.read_text(encoding="utf-8")
    beside = rules.split("### Beside the main result, never instead of it")[1].split("\n### ")[0]
    [bullet] = re.findall(r"^- \*\*What each sensor buys.*?(?=^- |\Z)", beside, re.M | re.S)
    for words in ("`BODY` and `WATCH`", "trial_run.CodeAgent", "RULES in every world", "trial_score.bar", "1 in 4",
                  "named before the trials", "McNemar", "the first answers stand", "--trials-over", "check_commitment",
                  "dry run", "never writes the trial log", "the control", "not measured again",
                  "the ball's flight alone named the fault", "the watch changed nothing in naming the fault",
                  f"at least {ss.smallest_split()} trials", "must be committed",
                  "before the script opens the secret order", "`--answers`", "`c1_scored_when_decided`",
                  "not the session recorded without that sensor", "more permissive",
                  "a zero there is the code's rule order, not a finding", "say nothing about what the watch adds",
                  "the agreement rule is on wherever it can run"):
        assert words in bullet, words
    for words in ("(no watch)", "(no skeleton)"):
        assert words not in bullet, words
    # the eyes' rule beside it is still one bullet of its own
    assert len(re.findall(r"^- \*\*Eyes against instruments", beside, re.M)) == 1
    assert any("what each sensor buys" in line for line in DECISIONS.read_text(encoding="utf-8").splitlines())
    # the entry's own rule names the same things
    for words in ("four worlds", "RULES fix finder in every world", "what the watch", "McNemar", "never in it",
                  "the first answers stand", "the ball's flight alone named the fault", "committed code",
                  "before the script opens the secret order", "not the session recorded without that sensor"):
        assert words in ss.RULE, words
    # each limit the entry carries is in the rule written before the trials, in the same words where it matters
    for words in ("more permissive", "a zero there is the code's rule order, not a finding"):
        assert any(words in line for line in ss.limits()) and words in bullet, words
    assert set(FAULT_CONDITIONS) == {c for family in ss.FAMILIES.values() for c in family}
