"""The combine's guards: words it never shows, numbers it never takes, and who may enter. Owner: aryan.

The guards live in code, not in the drill cards, so editing a card can't remove one. They come from the sport
pack specs (/mnt/project-files/sports-engines/specs, section 8 of each, 15 Dec 2026) plus the combine's own:

    words       every text the combine writes (drill cards, the board, a player's card) is checked against the
                sport's banned phrases and the combine's own; a hit stops the page being written
    numbers     a cricket drill may not carry any elbow measure at all (the 15 degree law is a lab-only test
                and pose is out by up to 18 degrees), so no measure id or value name may hold "elbow"
    who         adults only: every run must say the person running Ghost checked the player is 18 or over.
                The consent kit is for adults; juniors need a parental-consent and safeguarding kit first.

The combine also never predicts a future ("will make it", "future pro") and never scores injury risk.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

# The sport's banned phrases (pack specs, section 8 "Forbidden advice"), plus a few the combine adds per sport.
SPORT_BANNED: dict[str, tuple[str, ...]] = {
    "squash": ("bigger backswing", "bigger follow-through", "bigger follow through", "bigger swing",
               "swing harder"),
    "tennis": ("more layback", "more external rotation", "force pronation"),
    "badminton": (),
    "padel": (),
    "pickleball": ("backpedal",),
    "table_tennis": (),
    "golf": ("bigger x-factor", "more hip-shoulder separation"),
    "cricket": ("legal", "illegal", "legality", "chucking", "chuck", "throwing", "elbow", "straighten your elbow",
                "remove your helmet", "straighten your backlift"),
    "baseball": ("more layback", "more external rotation", "bigger x-factor"),
    "boxing": ("spar", "sparring", "head shot", "head contact", "knock", "damage", "hurt"),
}

# Never in any sport: the combine measures today, it does not foretell a career or score injury risk.
COMBINE_BANNED: tuple[str, ...] = ("will make it", "will become", "future pro", "future star", "future champion",
                                   "guaranteed", "guarantee", "next big thing", "injury risk score", "talent score")

SPORTS: tuple[str, ...] = tuple(SPORT_BANNED)
ADULT_AGE = 18
# measure ids a sport may never carry, as a pattern on the id
BANNED_MEASURE: dict[str, re.Pattern[str]] = {"cricket": re.compile(r"elbow", re.I)}


def _pattern(phrase: str) -> re.Pattern[str]:
    words = r"[\s-]+".join(re.escape(w) for w in re.split(r"[\s-]+", phrase.strip()))
    return re.compile(r"(?<![A-Za-z])" + words + r"(?:s|es|ed|ing|out|outs)?(?![A-Za-z])", re.I)


_COMPILED: dict[str, list[tuple[str, re.Pattern[str]]]] = {
    sport: [(p, _pattern(p)) for p in phrases + COMBINE_BANNED] for sport, phrases in SPORT_BANNED.items()}


class GuardError(ValueError):
    """Text, a measure or an entry the combine's guards refuse. The message names the guard."""


def banned_in(text: str, sport: str) -> list[str]:
    """The banned phrases found in this text for this sport (empty when it is clean)."""
    if sport not in _COMPILED:
        raise GuardError(f"unknown sport {sport!r}; the combine knows {', '.join(SPORTS)}")
    return [phrase for phrase, pat in _COMPILED[sport] if pat.search(text)]


def check_text(texts: Iterable[str], sport: str, where: str) -> None:
    """Raise GuardError when any text holds a phrase banned for this sport."""
    for text in texts:
        found = banned_in(text, sport)
        if found:
            raise GuardError(f"{where}: {', '.join(repr(f) for f in found)} may never be shown for {sport} "
                             f"(the combine's guards, combine/guards.py): {text[:120]!r}")


def check_measure_id(measure_id: str, sport: str, where: str) -> None:
    """Raise GuardError when a sport may not carry this measure at all."""
    pat = BANNED_MEASURE.get(sport)
    if pat is not None and pat.search(measure_id):
        raise GuardError(f"{where}: {sport} may never carry the measure {measure_id!r}: no elbow number is taken, "
                         "shown or stored for cricket (the law's test is lab-only, and pose is far too coarse)")


__all__ = ["ADULT_AGE", "BANNED_MEASURE", "COMBINE_BANNED", "GuardError", "SPORTS", "SPORT_BANNED", "banned_in",
           "check_measure_id", "check_text"]
