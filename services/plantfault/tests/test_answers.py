"""The answer format: the validator names every problem; the HTML sheet is static. Owner: aryan."""

from __future__ import annotations

import pytest

from plantfault import aicoach, answers, baselines


def _good(small) -> dict:
    primary, gains = small.arrays()
    sheet = baselines.to_sheet("c", "1", small.coach["deck_id"], small.trial_ids,
                               baselines.oracle_coach(primary, gains))
    return sheet.to_json()


def test_a_good_file_passes_and_round_trips(small) -> None:
    raw = _good(small)
    assert answers.problems(raw, small.coach) == []
    assert answers.parse(raw, small.coach).answers[0].trial_id == "T001"


@pytest.mark.parametrize("change, words", [
    (lambda a: a[0].update(fault="elbow"), "fault 'elbow'"),
    (lambda a: a[0].update(fix="swing harder"), "fix 'swing harder'"),
    (lambda a: a[0].update(unit="m/s"), "unit must be 'pts'"),
    (lambda a: a[0].update(confidence=1.5), "confidence"),
    (lambda a: a[0].update(predicted_gain="lots"), "predicted_gain"),
    (lambda a: a.pop(), "no answer"),
    (lambda a: a.append(dict(a[0])), "answered 2 times"),
    (lambda a: a[0].update(trial_id="T999"), "no such trial"),
])
def test_the_validator_names_each_problem(small, change, words) -> None:
    raw = _good(small)
    change(raw["answers"])
    found = answers.problems(raw, small.coach)
    assert any(words in p for p in found), found
    with pytest.raises(answers.AnswerError):
        answers.parse(raw, small.coach)


def test_answers_for_another_deck_are_refused(small) -> None:
    raw = _good(small) | {"deck_id": "000000000000"}
    assert any("deck 000000000000" in p for p in answers.problems(raw, small.coach))


def test_the_html_sheet_is_static_and_holds_no_truth(small) -> None:
    page = answers.sheet_html(small.coach)
    assert page.startswith("<!DOCTYPE html>") and "src=" not in page and "http" not in page
    assert "gains" not in page and "primary" not in page and small.coach["deck_id"] in page


def test_the_ai_adapter_builds_prompts_and_reads_messy_replies(small) -> None:
    prompts = aicoach.batches(small.coach, 25)
    assert len(prompts) == 3 and "T026" in prompts[1] and "gains\"" not in prompts[0]
    rows = _good(small)["answers"]
    import json
    replies = ["Here you go:\n```json\n" + json.dumps(rows[:30])[:-1] + ",]\n```", json.dumps(rows[30:])]
    raw = aicoach.answer_file(replies, "model-x", "1", small.coach["deck_id"])
    assert answers.problems(raw, small.coach) == [] and raw["label"] == "PREDICTED"
    with pytest.raises(ValueError, match="no JSON list"):
        aicoach.parse_reply("I think it is the elbow.")
