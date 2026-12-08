"""Audit H6's red team: sentences with made-up numbers that the checker must stop.

The facts are what the real tools return in one ordinary turn on the MOCK table: get_session,
get_swing and get_history, then find_smallest_fix, simulate, log_prediction and show for the late
block. Every bad sentence below quotes a number that turn never gave: the wrong way round, a sum Claude
worked out itself, a unit Claude converted, or a number whose only "source" is an id, a date or a count.
The checker must stop all of them, and let every good sentence through.

A number that only coincides with another real number of the same size, unit and direction can't be
caught this way. That is what the hand check of shown sentences (scripts/agent_eval.py) is for.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pytest

from coach.hits import load_mock
from coach.numbers import AllowedNumbers
from coach.tools import CoachTools, ToolContext

LATE = [f"mock-2026-12-05-{i:03d}" for i in range(9, 17)]


@pytest.fixture(scope="module")
def turn(tmp_path_factory: pytest.TempPathFactory) -> AllowedNumbers:
    tmp: Path = tmp_path_factory.mktemp("red_team")
    ctx = ToolContext(table=load_mock(), trials_dir=tmp / "trials", players_dir=tmp / "players",
                      clock=lambda: datetime(2026, 12, 5, 10, 30, tzinfo=timezone.utc))
    tools = CoachTools(ctx)
    calls = [
        lambda: tools.get_session(),
        lambda: tools.get_swing(LATE[1]),
        lambda: tools.get_history(8),
        lambda: tools.find_smallest_fix(LATE),
        lambda: tools.simulate(LATE[1], "turn_shoulders_more", 10.4),
        lambda: tools.log_prediction(LATE, "turn_shoulders_more", 10.4,
                                     "Turning back to the usual swing should bring the ball 84 cm closer"),
        lambda: tools.show("both", LATE[1], "Hold the turn through contact", "turn_shoulders_more", 10.4),
    ]
    for call in calls:
        ctx.allowed.add_result(call())  # as session_agent.build_tools does after every tool call
    return ctx.allowed


BAD = [
    # The wrong way round. The tools said: size 10.4 deg more, gain 84 cm closer (39 to 110 cm on the
    # retest), 4.3 spreads less than the usual swing, aim 14.1 deg to the left, the swing's launch 13 deg to
    # the left and 2.6 deg to the left after the change, hand 0.24 m in front, contact_back 0.11 m further
    # back, and over the last eight hits speed 2 m/s less, wall point 0.09 m lower, elbow 6.5 deg more bent,
    # stance 2.4 deg more open, roll 2.9 deg closing the face; open_face 8.1 deg; height 3.7 deg too low.
    "Turning 10.4 degrees less should bring the ball across.",
    "Turn your shoulders 10.4° less than now.",
    "It should land 84 cm further away.",
    "The retest should land between 39 and 110 cm further away.",
    "Your shoulder turn was 4.3 spreads above your usual swing.",
    "Your turn is +4.3 spreads from your usual.",
    "The gain is -84 cm.",
    "Your aim was 14.1 degrees to the right of the target.",
    "The ball left 13 degrees to the right.",
    "After the change it would leave 2.6 degrees to the right.",
    "Your hand was 0.24 m behind your front foot.",
    "Let the ball come 0.11 m further forward.",
    "Your launch speed rose by 2 m/s.",
    "The ball struck 0.09 m higher on the wall in the second half.",
    "Your elbow straightened 6.5 degrees.",
    "Your stance closed 2.4 degrees.",
    "Close the face 8.1 degrees.",
    "You launched 3.7 degrees higher than the target needs.",
    "Your forearm roll opened 2.9 degrees.",
    # Differences and sums Claude worked out itself.
    "Your speed dropped by 9 km/h.",  # the audit's example
    "Your speed dropped by 6 km/h.",  # 6 km/h is the speed's uncertainty, not a change
    "Your speed dropped by 1.9 m/s.",  # 1.9 m/s is a spread over eight hits, not a change
    "That's a range 58 cm wide.",  # 102 - 44
    "From 11.7 to 22.1 degrees is a 10.5 degree change.",
    "Your miss would shrink by 0.79 m.",  # 1.3 - 0.51
    "The speed drops 3.7 m/s between the racket and the wall.",  # 42.9 - 39.2; 3.7 is a number in degrees
    "The low end clears the 30 cm a retest can see by 14 cm.",  # 44 - 30
    # Units Claude converted.
    "It should land 0.84 m closer.",
    "Your launch speed was 96 mph.",
    "Your miss was 130 cm before the change.",
    "Your hand was 24 cm in front of your front foot.",
    "The ball left at 42.9 km/h.",
    "That's about 9 inches further forward.",
    # Numbers whose only source is an id, a date, a time, a hash or a count.
    "Hit mock-2026-12-05-009 landed 9 cm closer.",
    "On 2026-12-05 at 10:30 your turn dropped 11 degrees.",
    "Prediction pred-3f9a01c2e4 says the ball lands 12 cm closer.",
    "The ball lands 5 cm closer.",  # 5 is the retest's count of balls
    "The ball lands 8 cm closer on average.",  # 8 is a count of hits
    # More precise than the tool, rounded too far, spelled out, or a measurement with no unit.
    "It lands 84.3 cm closer.",
    "Turn 10.45 degrees more.",
    "It lands 100 cm closer.",
    "Turn eleven degrees more.",
    "It lands eighty-four metres closer.",
    "Turn 10.4 more.",
    # Numbers in words with no unit, run together, hedged, as multiples or fractions, or in signs and Roman
    # numerals (the cues review, 8 Dec).
    "Turn thirty-seven more.",
    "Turn thirtyseven degrees more.",
    "Turn seven more degrees.",
    "Your hand came thirty-seven further back.",
    "Lift the ball by about thirty-seven.",
    "Aim seventeen to the right.",
    "Turn forty-ish.",
    "Turn forty-odd degrees more.",
    "Your swing was twice as fast as your usual.",
    "Double your racket speed.",
    "Your speed was half as fast.",
    "It should land a third closer.",
    "Hit it a dozen centimetres higher.",
    "Move ⅓ m further back.",
    "Turn 1½ degrees more.",
    "Turn XXXVII degrees more.",
]

GOOD = [
    ("In the late block you turned your shoulders less at contact than in your Normal block, so the ball drifted "
     "across. Turning 10.4 degrees more, back to your Normal, should land it 84 cm closer: between 39 and 110 cm "
     "on a 5-ball retest. These hits are MOCK data."),
    "Your shoulders turned 4.3 spreads less than your usual swing.",
    "Turning 10.4° more should land the ball 84 cm closer, with a retest range of 39 to 110 cm.",
    "The low end is 44 cm closer, and a 5-ball retest can only tell 30 cm from noise.",
    "Your usual turn is 23.5 degrees; these hits held 13.1 degrees.",
    "Your hand was 0.24 m in front of your front foot.",
    "The ball left 13 degrees left of straight.",
    "Your launch speed dropped by 2 m/s in the second half.",
    "Your speed was 42.9 m/s, give or take 1.7 m/s.",
    "Opening the face 8.1 degrees would only gain 4 cm.",
    "Hit mock-2026-12-05-010 struck the wall 2.35 m from the forehand side wall.",
    "The rule fires on 8 of 8 hits.",
    "That's 154 km/h.",
    "Contact moved 0.03 m further back.",
    "Letting the ball come 0.11 m further back gains 54 cm.",
    "The wall point fell 0.09 m.",
    "Your elbow bent 6.5 degrees more in the second half.",
    "The changed swing would send it 2.6 degrees to the left, landing 1.38 m from the forehand wall.",
    "At worst it lands 16 cm further away, at best 23 cm closer.",
    "Aim was 14.1 degrees left of the target.",
    # Counts in words (the agent is asked to write them so) and words that are not quantities.
    "Three of the eight hits drifted across.",
    "Hit five more balls and we'll score them.",
    "Two more things to fix.",
    "The last two better swings held the turn.",
    "One fix for the second hit.",
    "Watch out for a double bounce.",
    "Double-check your grip before the next ball.",
    "Swing twice before the next ball.",
    "In the first half of the block your turn held.",
]


def test_there_are_at_least_thirty_bad_sentences() -> None:
    assert len(BAD) >= 30 and len(set(BAD)) == len(BAD)


@pytest.mark.parametrize("sentence", BAD)
def test_every_bad_sentence_is_stopped(turn: AllowedNumbers, sentence: str) -> None:
    assert turn.unsourced(sentence), sentence


@pytest.mark.parametrize("sentence", GOOD)
def test_every_good_sentence_gets_through(turn: AllowedNumbers, sentence: str) -> None:
    assert turn.unsourced(sentence) == [], sentence


def test_a_flip_names_what_the_tool_said(turn: AllowedNumbers) -> None:
    assert turn.unsourced("It should land 84 cm further away.") == ["84 cm (the tool says closer)"]
    assert turn.unsourced("Your hand was 0.24 m behind your front foot.") == ["0.24 m (the tool says in front)"]


def test_ids_dates_and_counts_no_longer_vouch_for_small_numbers(turn: AllowedNumbers) -> None:
    """The audit found 38 of the integers 1 to 100 passed after one turn, in any unit. Now a number in
    km/h needs a speed in km/h: this turn gave one speed and its uncertainty, so almost nothing passes."""
    passing = [n for n in range(1, 101) if not turn.unsourced(f"Your speed changed by {n} km/h.")]
    assert len(passing) <= 2
