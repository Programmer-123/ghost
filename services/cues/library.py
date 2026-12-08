"""The cue library: several hand-written wordings for each fix, MOCK until approved. Owner: aryan.

A fix (physics/ghost.py FIXES) moves one hit-table column one way (coach/rules_fix.py FIX_COLUMNS). The same fix
can be said many ways, and this file holds those ways. Nothing here calls Claude: a Claude-worded cue enters the
library only through add_reviewed, as a text a person has read, and every text must pass the repo's own spoken-cue
check (coach/numbers.py cue_problems: one sentence, at most 12 words, no numbers), the repo's number finder
(unsourced_numbers, with no number allowed) and this file's number-word check, which also splits words on hyphens
("twenty-five"). These are word lists: a number written some other way can still get past. A fix with no
hit-table column (hold_wrist_cock) has no library entry, because the change after its cue can't be measured.

Every wording below was written by hand for this package and has not been approved: its status is MOCK.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from coach.numbers import cue_problems, unsourced_numbers
from coach.rules_fix import FIX_COLUMNS

from cues.core import MOCK, CuesError

APPROVED = "APPROVED"
STATUSES = (MOCK, APPROVED)

# Hand-written, MOCK until aryan approves them. The first wording of each fix is the plain one; the others say
# the same change as a feeling, an image or a body part, which is what players respond to differently.
WORDINGS: dict[str, tuple[str, ...]] = {
    "turn_shoulders_more": (
        "Turn your shoulders further before you swing.",
        "Show your back to the front wall as you prepare.",
        "Keep your chest facing the side wall through contact.",
        "Coil up like a spring, then let it go.",
    ),
    "turn_shoulders_less": (
        "Turn your shoulders a little less on the backswing.",
        "Keep your chest quieter and stay balanced.",
        "Let your chest open to the front wall at contact.",
        "Make the turn smaller and smoother.",
    ),
    "bend_elbow": (
        "Keep more bend in the elbow at contact.",
        "Lead with the elbow, then let the racket follow.",
        "Keep the arm soft through the hit.",
        "Tuck the elbow closer to your side as you swing.",
    ),
    "straighten_elbow": (
        "Reach a little further with the arm at contact.",
        "Let the arm extend fully through the ball.",
        "Hit the ball at arm's length.",
        "Push the racket out towards the target.",
    ),
    "close_stance": (
        "Step across a little more with your front foot.",
        "Point your front foot towards the side wall.",
        "Close the stance so your hips stay turned.",
        "Plant the front foot across your body.",
    ),
    "firm_wrist": (
        "Keep the wrist firm through contact.",
        "Hold the racket face still as you hit.",
        "Feel the forearm stay quiet through the ball.",
        "Lock the wrist and let the body swing.",
    ),
    "contact_forward": (
        "Meet the ball further in front of your front foot.",
        "Hit the ball earlier, out in front.",
        "Take the ball before it reaches your body.",
        "Strike it level with your front toe or ahead.",
    ),
    "contact_back": (
        "Let the ball come back further before you hit it.",
        "Wait for the ball a moment longer.",
        "Let the ball come to you before swinging.",
        "Hit the ball beside your body, not in front.",
    ),
    "close_face": (
        "Roll the wrist over a little more through contact.",
        "Turn the racket face down as you hit.",
        "Let the forearm turn over through the ball.",
        "Feel the knuckles roll towards the floor at contact.",
    ),
    "open_face": (
        "Roll the wrist over a little less through contact.",
        "Keep the racket face open to the ceiling.",
        "Feel the strings look up at the ball.",
        "Hold the face open and slice through the ball.",
    ),
}


def text_hash(text: str) -> str:
    """A short hash of a cue's words (case and spacing ignored), logged with every delivered cue."""
    norm = re.sub(r"\s+", " ", text.strip()).casefold()
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()[:12]


@dataclass(frozen=True)
class Cue:
    """One wording of one fix."""

    id: str  # fix:a, fix:b, ...
    fix: str
    text: str
    status: str = MOCK  # MOCK until approved; APPROVED once a person has read it
    reviewed_by: str | None = None  # STATED: the reviewer's name as typed

    @property
    def hash(self) -> str:
        return text_hash(self.text)


def target(fix: str) -> tuple[str, int]:
    """(hit-table column, +1 or -1): the column a fix moves and which way, from coach/rules_fix.py FIX_COLUMNS."""
    if fix not in FIX_COLUMNS:
        raise CuesError(f"{fix!r} is not a fix; the fixes are {', '.join(FIX_COLUMNS)} (physics/ghost.py FIXES)")
    column, sign = FIX_COLUMNS[fix]
    if column is None or sign == 0:
        raise CuesError(f"{fix} moves no hit-table column, so the change after its cue can't be measured; it has "
                        "no cues in this library")
    return column, (1 if sign > 0 else -1)


# Words that say how much. Split on spaces and every kind of hyphen, so "twenty-five" and "forty-ish" are caught.
NUMBER_WORDS = frozenset((
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
    "seventeen eighteen nineteen twenty thirty forty fifty sixty seventy eighty ninety hundred hundreds thousand "
    "million half halves quarter quarters third thirds fourth fourths fifth fifths sixth sixths seventh eighth "
    "ninth tenth tenths dozen dozens twice thrice double triple percent"
).split())
_TENS = "twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety"
_JOINED = re.compile(rf"(?:{_TENS})(?:one|two|three|four|five|six|seven|eight|nine)")  # "twentyfive"
_ROMAN = re.compile(r"[IVXLCDM]{2,}")  # "XX", "IV" written in capitals
_SPLIT = re.compile(r"[\s\-\u2010-\u2015\u2212/]+")
_EDGE = ".,!?;:'\"()[]{}\u2018\u2019\u201c\u201d"


def number_words(text: str) -> list[str]:
    """The words and characters in `text` that write a number: number words (hyphens split), joined tens
    ("twentyfive"), capital Roman numerals, and any character Unicode gives a numeric value (a half sign, a
    Roman numeral sign)."""
    found = []
    for word in _SPLIT.split(str(text)):
        core = word.strip(_EDGE)
        if core.casefold() in NUMBER_WORDS or _JOINED.fullmatch(core.casefold()) or _ROMAN.fullmatch(core):
            found.append(core)
    found += [c for c in str(text) if not c.isascii() and unicodedata.numeric(c, None) is not None]
    return found


def check_text(text: str) -> None:
    """Refuse a cue text that can't be spoken mid-session: empty, more than one sentence, over 12 words
    (coach/numbers.py cue_problems), or a number the repo's number finder sees (unsourced_numbers with nothing
    allowed) or this file's number-word check sees. A cue says how to move, never how much."""
    text = str(text)
    problems = cue_problems(text)
    seen = unsourced_numbers(text, [])
    if seen:
        problems.append(f"numbers in it: {', '.join(seen)}")
    words = number_words(text)
    if words:
        problems.append(f"number words in it: {', '.join(words)}")
    if problems:
        raise CuesError(f"cue refused: {'; '.join(problems)}: {text!r}. A cue says how to move, never how much; "
                        "every number comes from the code")


def check_explanation(text: str, allowed: Iterable[float]) -> None:
    """Refuse any text whose numbers are not among `allowed` (numbers computed from logged rows), using the
    repo's own checker (coach/numbers.py unsourced_numbers)."""
    bad = unsourced_numbers(str(text), [float(v) for v in allowed])
    if bad:
        raise CuesError(f"text refused: these numbers were not computed from logged rows: {', '.join(bad)}")


def _build(wordings: Mapping[str, tuple[str, ...]]) -> dict[str, tuple[Cue, ...]]:
    lib: dict[str, tuple[Cue, ...]] = {}
    for fix, texts in wordings.items():
        target(fix)
        if len(texts) < 2:
            raise CuesError(f"{fix} needs at least two wordings for a choice to exist")
        cues = []
        for i, text in enumerate(texts):
            check_text(text)
            cues.append(Cue(id=f"{fix}:{chr(ord('a') + i)}", fix=fix, text=text))
        if len({c.hash for c in cues}) != len(cues):
            raise CuesError(f"{fix} has two wordings with the same words")
        lib[fix] = tuple(cues)
    return lib


LIBRARY: dict[str, tuple[Cue, ...]] = _build(WORDINGS)


def cues_for(fix: str, library: Mapping[str, tuple[Cue, ...]] = LIBRARY) -> tuple[Cue, ...]:
    """The wordings of a fix, in library order."""
    target(fix)
    if fix not in library:
        raise CuesError(f"the library has no wordings for {fix}")
    return library[fix]


def add_reviewed(library: Mapping[str, tuple[Cue, ...]], fix: str, text: str,
                 reviewed_by: str) -> dict[str, tuple[Cue, ...]]:
    """A new library with one more wording for `fix`, written by anyone (Claude included) and read by a person.
    The input is not changed. Refused: no reviewer, a fix with no measurable column, a text that fails
    check_text (any number at all), and words already in the library."""
    if not str(reviewed_by or "").strip():
        raise CuesError("a new wording enters the library only after a person has read it: give reviewed_by")
    check_text(text)
    old = cues_for(fix, library)
    if text_hash(text) in {c.hash for c in old}:
        raise CuesError(f"{fix} already has this wording")
    cue = Cue(id=f"{fix}:{chr(ord('a') + len(old))}", fix=fix, text=str(text).strip(), status=APPROVED,
              reviewed_by=str(reviewed_by).strip())
    return {**dict(library), fix: (*old, cue)}


__all__ = ["APPROVED", "Cue", "LIBRARY", "STATUSES", "WORDINGS", "add_reviewed", "check_explanation", "check_text",
           "cues_for", "target", "text_hash"]
