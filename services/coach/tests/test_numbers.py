"""The number checker: every number Claude writes must come from a tool result in the same turn."""

from __future__ import annotations

import pytest

from coach.numbers import (
    AllowedNumbers, cue_problems, numbers_from_tools, numbers_in, split_cue, unsourced_numbers,
)


def values(text: str) -> list[float]:
    return [f.value for f in numbers_in(text)]


# ---- finding numbers in text -----------------------------------------------------------

@pytest.mark.parametrize("text, expected", [
    ("The ball left at 42.2 m/s.", [42.2]),
    ("It landed 18cm wide.", [18.0]),  # unit glued on
    ("Aim moved -13.5 degrees.", [13.5]),  # the sign is dropped
    ("Aim moved −13.5 degrees.", [13.5]),  # a Unicode minus too
    ("Spin of 1,400 rpm.", [1400.0]),  # thousands separator
    ("Your elbow is at .148 of a turn.", [0.148]),  # leading decimal
    ("1.5e2 degrees", [150.0]),  # scientific notation is read whole
    ("between 5-18 cm", [5.0, 18.0]),  # both ends of a range
    ("between 5–18 cm", [5.0, 18.0]),  # en dash range
    ("the 2nd hit", [2.0]),  # an ordinal written with digits is still a number
])
def test_numbers_are_found(text: str, expected: list[float]) -> None:
    assert values(text) == pytest.approx(expected)


@pytest.mark.parametrize("text", [
    "Hit h07 and clip IMG_5341 from data1 at C5.",  # digits inside words or ids
    "The 3D ghost and the 2D wall panel.",  # picture words, not quantities
    "One fix for the second hit.",  # number words that are not quantities
])
def test_digits_inside_words_and_plain_words_are_not_numbers(text: str) -> None:
    assert numbers_in(text) == []


@pytest.mark.parametrize("text, expected", [
    ("turn twelve degrees more", 12.0),
    ("about twenty-five cm wide", 25.0),
    ("half a metre short", 0.5),
    ("a hundred and five m/s", 105.0),
])
def test_spelled_out_quantities_are_numbers(text: str, expected: float) -> None:
    assert values(text) == [expected]


# ---- matching against tool results ------------------------------------------------------

@pytest.mark.parametrize("text, allowed, ok", [
    ("42 m/s", [42.2], True),  # rounded to the precision written
    ("0.13 m", [0.126], True),
    ("42.5 m/s", [42.2], False),  # more precise than the tool: not the same number
    ("148.5 degrees", [148.0], False),
    ("150 cm", [152.0], True),  # rounded at its last non-zero digit, two significant figures kept
    ("1,400 rpm", [1437.0], True),
    ("100 cm", [62.0], False),  # never rounded beyond two significant figures
    ("18 cm behind your foot", [-18.0], True),  # the sign of the measurement is in the words
    ("-13.5 degrees", [13.5], True),
    (".148 of a turn", [148.0], False),
    ("1.5e2 degrees", [148.0], False),
    ("Turn your shoulders to 90 degrees.", [148.0, 62.0, 131.0], False),
    ("twelve degrees", [12.0], True),
    ("twelve degrees", [11.0], False),
    ("hits 5-18", [5.0, 18.0], True),
    ("hits 5-19", [5.0, 18.0], False),
])
def test_matching_allows_rounding_signs_and_units_only(text: str, allowed: list[float], ok: bool) -> None:
    assert (unsourced_numbers(text, allowed) == []) is ok


def test_a_number_hidden_in_a_word_is_not_checked_but_a_glued_unit_is() -> None:
    allowed = AllowedNumbers([42.0])
    assert allowed.unsourced("Session data1 had 42m/s") == []
    assert allowed.unsourced("Session data1 had 43m/s") == ["43"]


def test_numbers_from_tool_results_include_numbers_written_inside_text() -> None:
    result = {"hit_id": "mock-2026-12-05-009", "fires_on": "3 of 8 hits", "gain": {"value": 96, "unit": "cm"},
              "clean": True, "nothing": None, "nan": float("nan")}
    found = numbers_from_tools([result])
    assert {2026.0, 12.0, 5.0, 9.0, 3.0, 8.0, 96.0} <= set(found)
    assert 1.0 not in found  # True is not a number


def test_allowed_numbers_are_cleared_each_turn() -> None:
    allowed = AllowedNumbers()
    allowed.add_result({"speed": {"value": 42.2, "unit": "m/s"}})
    assert allowed.unsourced("42 m/s") == []
    allowed.clear()
    assert allowed.unsourced("42 m/s") == ["42"]


# ---- the cue -----------------------------------------------------------------------------

def test_split_cue_finds_the_cue_line() -> None:
    reply, cue = split_cue("You held less turn.\n**Cue:** Keep your chest to the side wall.")
    assert reply == "You held less turn."
    assert cue == "Keep your chest to the side wall."


@pytest.mark.parametrize("cue, problem", [
    ("", "empty"),
    ("Turn more. Then hit.", "one sentence"),
    ("Keep your chest turned towards the side wall right through the whole contact now", "limit is 12"),
    ("Turn 10 degrees more.", "no numbers"),
    ("Turn ten degrees more.", "no numbers"),
])
def test_cue_problems(cue: str, problem: str) -> None:
    assert any(problem in p for p in cue_problems(cue))


def test_a_good_cue_has_no_problems() -> None:
    assert cue_problems("Keep your chest to the side wall through contact.") == []
    assert cue_problems("One smooth turn, then hit.") == []  # "one" is a word here, not a number
