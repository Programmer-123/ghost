"""The guards: one test per banned phrase per sport, plus what must pass. Owner: aryan."""

from __future__ import annotations

import pytest

from combine import guards

CASES = [(sport, phrase) for sport, phrases in guards.SPORT_BANNED.items()
         for phrase in phrases + guards.COMBINE_BANNED]


@pytest.mark.parametrize("sport,phrase", CASES)
def test_every_banned_phrase_is_caught(sport, phrase):
    text = f"Coach note: {phrase.upper() if len(phrase) % 2 else phrase} next time."
    assert phrase in guards.banned_in(text, sport)
    with pytest.raises(guards.GuardError):
        guards.check_text(["fine", text], sport, "test")


def test_banned_words_match_their_endings_but_not_other_words():
    assert guards.banned_in("a knockout", "boxing") == ["knock"]
    assert guards.banned_in("bigger-swing", "squash") == ["bigger swing"]
    assert guards.banned_in("knuckles up, sparkling footwork", "boxing") == []
    assert guards.banned_in("legal pad", "tennis") == []  # only cricket bans it
    assert guards.banned_in("Hit 20 forehand straight drives.", "squash") == []


def test_cricket_never_takes_an_elbow_measure_and_other_sports_may():
    with pytest.raises(guards.GuardError):
        guards.check_measure_id("Elbow_ext_deg", "cricket", "test")
    guards.check_measure_id("elbow_deg", "squash", "test")


def test_an_unknown_sport_is_refused():
    with pytest.raises(guards.GuardError):
        guards.banned_in("text", "curling")
