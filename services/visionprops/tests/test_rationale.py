"""V5: a rationale is printed only when every number in it was computed by an instrument in the run. Owner: aryan."""

from __future__ import annotations

import pytest

from visionprops import rationale


@pytest.mark.parametrize("text, refused", [
    ("It adds 3.7 m/s to the ball.", ["3.7"]),
    ("It adds 3.7 to the ball.", ["3.7"]),
    ("The turn is about twenty-five degrees late.", ["twenty-five"]),
    ("The elbow is twenty-five frames early.", ["twenty-five"]),
    ("The elbow is twenty five frames early.", ["twenty five"]),
    ("Twelve frames of lag.", ["Twelve"]),
    ("It costs half the speed.", ["half"]),
    ("The wrist comes twenty-one frames late.", ["twenty-one"]),
])
def test_invented_numbers_are_refused(text, refused):
    assert rationale.refused_numbers(text, []) == refused
    shown, why = rationale.shown(text, [])
    assert why == refused and "withheld" in shown and not any(r in shown for r in refused)


def test_a_rationale_with_no_number_is_printed_as_written():
    text = "In the strip the elbow pulls ahead of the wrist before contact, so one swing may lose speed."
    assert rationale.shown(text, []) == (text, [])


def test_a_number_an_instrument_computed_may_be_quoted():
    allowed = rationale.summary_numbers([14.0, 15.2, 16.4, None])
    assert allowed[:2] == [4.0, 1.0] and abs(allowed[2] - 15.2) < 1e-9
    assert rationale.refused_numbers("Its mean was 15.2 ms.", allowed) == []
    assert rationale.refused_numbers("Its mean was 15.9 ms.", allowed) == ["15.9"]


def test_the_repo_checker_is_the_first_check(monkeypatch):
    seen = []

    def fake(text, allowed):
        seen.append(text)
        return ["from the repo"]

    monkeypatch.setattr(rationale, "unsourced_numbers", fake)
    assert rationale.refused_numbers("plain words", []) == ["from the repo"]
    assert seen == ["plain words"]


def test_the_withheld_message_has_no_number_of_its_own():
    shown, _ = rationale.shown("It adds 3.7 m/s.", [])
    assert rationale.refused_numbers(shown, []) == []
