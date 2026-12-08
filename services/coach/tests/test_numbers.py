"""The number checker: every number Claude writes must match a fact a tool returned in the same turn."""

from __future__ import annotations

import pytest

from coach.numbers import (
    AllowedNumbers, Fact, cue_problems, direction_word, facts_from_tools, mask, numbers_in, split_cue,
    unsourced_numbers,
)


def values(text: str) -> list[float]:
    return [f.value for f in numbers_in(text)]


def allowed(*results: object) -> AllowedNumbers:
    a = AllowedNumbers()
    for r in results:
        a.add_result(r)
    return a


def qd(value: float, unit: str, direction: str | None = None, **extra: object) -> dict[str, object]:
    out: dict[str, object] = {"value": value, "unit": unit, "label": "MEASURED", **extra}
    if direction:
        out["direction"] = direction
    return out


# ---- finding numbers in text -----------------------------------------------------------

@pytest.mark.parametrize("text, expected", [
    ("The ball left at 42.2 m/s.", [42.2]),
    ("It landed 18cm wide.", [18.0]),  # unit glued on
    ("Aim moved -13.5 degrees.", [13.5]),  # the size; the sign is kept apart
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
    "Hit mock-2026-12-05-009 of session 2026-12-05-sat at 10:30, logged as pred-3f9a01c2e4 (hash 9c1f3a7b2d).",
    "At 2026-12-05T10:30:00+00:00 the clip data/processed/sessions/2026-12-05-sat/IMG_5341.MOV was read.",
])
def test_ids_dates_times_and_hashes_are_not_numbers(text: str) -> None:
    assert numbers_in(text) == []


def test_masking_keeps_the_text_the_same_length() -> None:
    text = "Hit mock-2026-12-05-009 landed 9 cm closer at 10:30."
    masked = mask(text)
    assert len(masked) == len(text) and "9 cm closer" in masked and "2026" not in masked and "10:30" not in masked


@pytest.mark.parametrize("text, expected", [
    ("turn twelve degrees more", 12.0),
    ("about twenty-five cm wide", 25.0),
    ("half a metre short", 0.5),
    ("a hundred and five m/s", 105.0),
    ("turn ten more degrees", 10.0),  # "more" between the number and its unit
    ("turn one more degree", 1.0),
    ("a dozen cm higher", 12.0),
    ("turn twentyfive degrees", 25.0),  # run together
    ("turn forty-ish degrees", 40.0),  # hedged
    ("turn fortyish degrees", 40.0),
    ("turn forty odd degrees", 40.0),
    ("turn XV degrees", 15.0),  # Roman numerals, in capitals, next to a unit
    ("move ¾ m back", 0.75),  # fraction signs
    ("move 1½ m back", 1.5),
])
def test_spelled_out_quantities_are_numbers(text: str, expected: float) -> None:
    assert values(text) == [expected]


@pytest.mark.parametrize("text, expected", [
    ("Turn twenty-five more.", 25.0),
    ("Turn twenty-five more and hit.", 25.0),
    ("Turn twentyfive more than now.", 25.0),
    ("Your hand came twenty further back.", 20.0),
    ("Aim twelve to the left.", 12.0),
    ("Lift it by about twenty.", 20.0),
    ("Turn forty-ish.", 40.0),
])
def test_spelled_out_amounts_with_no_unit_are_bare_numbers(text: str, expected: float) -> None:
    found = numbers_in(text)
    assert [f.value for f in found] == [expected] and found[0].unit is None and not found[0].count


@pytest.mark.parametrize("text, expected", [
    ("twice as fast", 2.0), ("double your speed", 2.0), ("triple the spin", 3.0), ("half as far", 0.5),
    ("a third more", 1 / 3), ("one quarter less", 0.25), ("a fifth of the way", 0.2),
])
def test_multiples_and_fractions_are_ratios(text: str, expected: float) -> None:
    found = numbers_in(text)
    assert [f.value for f in found] == pytest.approx([expected]) and found[0].ratio


@pytest.mark.parametrize("text", [
    "Three of the eight hits drifted across.",  # counts in words: the agent is asked to write them so
    "Hit two more balls.",
    "Hit eight more and I will score them.",  # after a verb for hitting, "N more" is a count of balls
    "Play five more, then we score them.",
    "Two more things to fix.",
    "The last two better swings.",
    "You hit eight clean drives.",
    "Watch out for a double bounce.",
    "Double-check your grip.",
    "Swing twice before the next ball.",
    "In the first half of the block.",
    "Your speed was half a step slow.",
    "in tens and fives",
    "Phase II of the session.",  # Roman numerals only count next to a unit
])
def test_words_that_are_not_amounts_are_left_alone(text: str) -> None:
    assert numbers_in(text) == []


def test_a_ratio_needs_a_ratio_never_a_count_or_a_measurement() -> None:
    a = allowed({"hits": 2, "speed": qd(2.0, "m/s")})
    assert a.unsourced("Your speed was twice as fast.") == ["twice"]
    assert allowed({"ratio": 2.04}).unsourced("Your speed was twice as fast.") == []


@pytest.mark.parametrize("text, unit", [
    ("84 cm", "cm"), ("84cm", "cm"), ("84 centimetres", "cm"), ("10.4°", "deg"), ("10.4 degrees", "deg"),
    ("10.4-degree turn", "deg"), ("10 more degrees", "deg"), ("42 m/s", "m/s"), ("42 metres per second", "m/s"),
    ("154 km/h", "km/h"), ("96 mph", "mph"), ("1.3 m", "m"), ("3 metres", "m"), ("120 ms", "ms"), ("0.3 s", "s"),
    ("80%", "%"), ("80 per cent", "%"), ("4.3 spreads", "sd"), ("1403 deg/s", "deg/s"), ("9 inches", "in"),
    ("2 feet", "ft"), ("10.4 more", None), ("5 sets", None),
])
def test_units_are_read_as_written(text: str, unit: str | None) -> None:
    assert numbers_in(text)[0].unit == unit


@pytest.mark.parametrize("text, counts", [
    ("a 5-ball retest", [True]),
    ("3 of 8 hits", [True, True]),
    ("3 out of the 8 clean hits", [True, True]),
    ("the next 5 retest balls", [True]),
    ("the 2nd hit", [True]),
    ("5 to 8 hits", [True, True]),  # the first end of a range takes the count word of the second
    ("84 cm closer", [False]),
    ("turn 10 more and hit", [False]),
])
def test_counts_are_numbers_with_a_count_word(text: str, counts: list[bool]) -> None:
    assert [f.count for f in numbers_in(text)] == counts


def test_the_first_end_of_a_range_takes_the_unit_of_the_second() -> None:
    assert [f.unit for f in numbers_in("between 39 and 110 cm")] == ["cm", "cm"]
    assert [f.unit for f in numbers_in("from 39 to 110 cm")] == ["cm", "cm"]
    assert [f.unit for f in numbers_in("39 or 110 cm")] == ["cm", "cm"]
    assert [f.unit for f in numbers_in("turn 10 more and land 84 cm closer")] == [None, "cm"]


def test_direction_words_go_to_the_nearest_number_in_the_same_clause() -> None:
    found = numbers_in("Letting the ball come 0.11 m further back gains 54 cm.")
    assert ("front", -1) in found[0].dirs and found[1].dirs == frozenset()
    found = numbers_in("Your speed dropped by 2 m/s while your turn rose 3 degrees.")
    assert found[0].dirs == {("more", -1), ("higher", -1)} and ("more", +1) in found[1].dirs
    found = numbers_in("It lands 84 cm closer, but 16 cm further away at worst.")
    assert found[0].dirs == {("closer", +1)} and found[1].dirs == {("closer", -1)}
    # "left" the verb and "front foot" are no directions
    assert numbers_in("The ball left 13 degrees to the right.")[0].dirs == {("right", +1)}
    assert numbers_in("18 cm in front of your front foot")[0].dirs == {("front", +1)}


# ---- facts in tool results --------------------------------------------------------------

def test_ids_dates_and_hashes_in_tool_results_are_not_facts() -> None:
    result = {"hit_id": "mock-2026-12-05-009", "session": "2026-12-05-sat", "time": "2026-12-05T10:30:00+00:00",
              "hash": "9c1f3a7b2d4e", "prediction_id": "pred-3f9a01c2e4", "clip": "IMG_5341.MOV",
              "note": "180 = straight arm"}  # a number with no unit and no count word vouches for nothing
    assert facts_from_tools([result]) == []


def test_tool_results_give_labelled_numbers_counts_and_numbers_under_unit_keys() -> None:
    result = {"gain": qd(84, "cm", "closer", unc=12), "range_wall_x_m": [0.91, 1.86], "width_m": 6.4,
              "fires_on": "3 of 8 hits", "hits": 8, "change_made_share": 0.83, "clean": True, "nothing": None,
              "nan": float("nan"), "model": "meeting the ball 10 cm further in front turns the launch 6 degrees"}
    facts = facts_from_tools([result])
    by = {(f.value, f.unit, f.count) for f in facts}
    assert {(84.0, "cm", False), (12.0, "cm", False), (0.91, "m", False), (1.86, "m", False), (6.4, "m", False),
            (3.0, None, True), (8.0, None, True), (0.83, None, False), (10.0, "cm", False),
            (6.0, "deg", False)} == by
    gain = next(f for f in facts if f.value == 84)
    assert gain.dirs == {("closer", +1)} and gain.word == "closer" and gain.where == "gain"
    assert next(f for f in facts if f.value == 12).spread  # an uncertainty
    assert next(f for f in facts if f.value == 10).dirs >= {("front", +1)}  # a tool's text keeps its words


def test_direction_words_follow_the_sign() -> None:
    assert direction_word("closer", 84) == "closer" and direction_word("closer", -16) == "further away"
    assert direction_word("front", -0.18) == "behind" and direction_word("forward", 0.11) == "further forward"
    assert direction_word("closes_face", -8.1) == "opens the face"
    assert direction_word("opens_face", 8.1) == "opens the face"
    assert direction_word("more", 0) is None and direction_word(None, 5) is None


# ---- matching ------------------------------------------------------------------------------

@pytest.mark.parametrize("text, ok", [
    ("It lands 84 cm closer.", True),
    ("It lands 84 cm further away.", False),  # the direction is the tool's
    ("It lands 84 m closer.", False),  # the unit is the tool's
    ("It lands 0.84 m closer.", False),  # never converted
    ("It lands 84 closer.", False),  # a measurement needs its unit
    ("It lands -84 cm closer.", False),  # a written sign must agree
    ("It lands 83.6 cm closer.", False),  # more precise than the tool
    ("It lands 80 cm closer.", False),  # rounded too far
    ("Give or take 12 cm.", True),  # the uncertainty, with no direction
    ("It lands 12 cm closer.", False),  # an uncertainty is not a change
    ("The rule fires on 3 of 8 hits.", True),
    ("It lands 8 cm closer.", False),  # a count never vouches for a measurement
    ("Eight hits, 8 in all.", True),  # a bare number may be a count
])
def test_matching_checks_size_unit_sign_and_direction(text: str, ok: bool) -> None:
    a = allowed({"gain": qd(84, "cm", "closer", unc=12), "fires_on": "3 of 8 hits"})
    assert (a.unsourced(text) == []) is ok


def test_a_wrong_direction_names_the_tools_word() -> None:
    a = allowed({"hand_vs_front_foot_m": qd(-0.18, "m", "behind")})
    assert a.unsourced("Your hand was 0.18 m behind your front foot.") == []
    assert a.unsourced("Your hand was 0.18 m in front of your front foot.") == ["0.18 m (the tool says behind)"]


def test_a_fact_with_no_direction_does_not_rescue_a_quote_that_says_the_wrong_way() -> None:
    a = allowed({"launch_dir_deg": qd(-13.0, "deg", "to the left"), "shoulder_turn_deg": qd(13.1, "deg")})
    assert a.unsourced("The ball left 13 degrees to the left of the target.") == []
    assert a.unsourced("The ball left 13 degrees to the right.") == ["13 degrees (the tool says to the left)"]
    assert a.unsourced("Your shoulders turned 13 degrees.") == []  # no direction said: the turn vouches


def test_a_fact_pointing_along_another_axis_does_not_vouch() -> None:
    a = allowed({"hand_vs_front_foot_m": qd(0.09, "m", "in front"), "wall_x_m": qd(2.35, "m")})
    assert a.unsourced("The ball struck 0.09 m higher.") == ["0.09"]
    assert a.unsourced("Your hand was 0.09 m in front.") == []
    assert a.unsourced("It struck 2.35 m from the side wall, to the right of the target.") == []  # wall_x has no way


def test_loose_values_match_any_unit_or_sign() -> None:
    """unsourced_numbers is the one-shot coach's check against plain measured values."""
    assert unsourced_numbers("18 cm behind your foot", [-18.0]) == []
    assert unsourced_numbers("-13.5 degrees", [13.5]) == []
    assert unsourced_numbers("42 m/s", [42.2]) == []
    assert unsourced_numbers("42.5 m/s", [42.2]) == ["42.5"]
    assert unsourced_numbers("150 cm", [152.0]) == [] and unsourced_numbers("100 cm", [62.0]) == ["100"]
    assert unsourced_numbers("Turn your shoulders to 90 degrees.", [148.0, 62.0, 131.0]) == ["90"]
    assert unsourced_numbers("twelve degrees", [12.0]) == []
    assert unsourced_numbers("twelve degrees", [11.0]) == ["twelve"]


def test_a_number_hidden_in_a_word_is_not_checked_but_a_glued_unit_is() -> None:
    a = AllowedNumbers([42.0])
    assert a.unsourced("Session data1 had 42m/s") == []
    assert a.unsourced("Session data1 had 43m/s") == ["43"]


def test_allowed_numbers_are_cleared_each_turn() -> None:
    a = AllowedNumbers()
    a.add_result({"speed": qd(42.2, "m/s")})
    assert a.unsourced("42 m/s") == []
    a.clear()
    assert a.unsourced("42 m/s") == ["42"]


def test_a_fact_reads_for_people() -> None:
    assert Fact(84.0, "cm", dirs=frozenset({("closer", 1)}), where="gain.middle", word="closer").reads() == \
        "84 cm closer (gain.middle)"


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
    ("Turn your shoulders twenty-five degrees more.", "no numbers"),  # inside a hyphen
    ("Turn twentyfive more.", "no numbers"),  # run together
    ("Turn twenty-one more.", "no numbers"),
    ("Turn forty-ish.", "no numbers"),
    ("Turn fortyish.", "no numbers"),
    ("Swing twice as fast.", "no numbers"),
    ("Double your follow-through.", "no numbers"),
    ("Hit a dozen harder.", "no numbers"),
    ("Turn a third more.", "no numbers"),
    ("Move ½ a step back.", "no numbers"),
    ("Turn to IV.", "no numbers"),
    ("Turn ５ more.", "no numbers"),  # digits of any script
])
def test_cue_problems(cue: str, problem: str) -> None:
    assert any(problem in p for p in cue_problems(cue))


def test_a_good_cue_has_no_problems() -> None:
    assert cue_problems("Keep your chest to the side wall through contact.") == []
    assert cue_problems("One smooth turn, then hit.") == []  # "one" is a word here, not a number
    assert cue_problems("Let the ball drop, then hit through it.") == []
    assert cue_problems("Often the tension goes; stay loose.") == []  # "ten" inside a word is no number
