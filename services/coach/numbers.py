"""The number checker: every number Claude writes must be one a tool gave it this turn.

Rule: code measures, Claude explains and decides. Claude may quote a number only when a tool
returned it in the same turn, in the same unit and, when it has a direction, the same way round.
This module finds the numbers in a piece of Claude's text and checks each one against the facts
in this turn's tool results (audit H6).

What can vouch for a number (a fact):
- A tool's labelled number, {"value": ..., "unit": ..., "label": ...}, with its "unc" and the ends
  of its "range". The tools add a "direction" word to signed numbers ("closer" or "further away",
  "in front" or "behind", "more" or "less", ...): a quote may not say the opposite.
- A plain number under a key that ends in a unit (width_m, wall_x_m, sync_unc_ms).
- A number with a unit written in a tool's text ("10 cm further in front").
- Counts: whole numbers under other keys (hits, retest_balls, rank) and numbers with a count word
  in a tool's text ("3 of 8 hits"). A count vouches for a count or a bare number, never for a
  measurement.
Never facts: ids, dates, clock times and hashes (mock-2026-12-05-009 gives no 2026, 12, 5 or 9),
and numbers in a tool's text that have neither a unit nor a count word.

What counts as a number in Claude's text:
- Any digits standing on their own: 42, 42.2, -13.5, −13.5 (Unicode minus), .148, 1,400, 1.5e2,
  the 18 in "18cm", both ends of "5-18 cm" or "5–18 cm", and the 2 in "2nd".
- Fraction signs, on their own or after digits: "½ m", "1½ m" (read as if written to one decimal).
- Spelled-out numbers next to a unit: "twelve degrees", "twenty-five cm", "half a metre", "ten more
  degrees", "a dozen cm", "forty-ish degrees", "twentyfive cm", and Roman numerals in capitals ("XV
  degrees").
- Spelled-out numbers of two or more with no unit, when they are an amount of change: before a
  direction word that ends the clause or leads on ("turn twenty-five more.", "twenty further
  back", "ten more than now"), after "by" ("by about twenty"), or hedged ("forty-ish"). They are
  checked like a bare number.
- Multiples and fractions: "twice as fast", "double your speed", "a third more", "half as far".
  Each needs a tool's number that has no unit and is not a count, such as a ratio.
- Left alone: "one fix" and "the second hit" (words, not quantities), and counts written in words
  ("three of the eight hits", "hit two more balls", "hit eight more"), which the agent is asked to write
  that way.
Not numbers: digits inside a word or an id (h07, C5, IMG_5341, data1, pred-3f9a01), dates, clock
times, hashes, and "3D"/"2D".

A number in Claude's text matches a fact when all of these hold:
- The unit agrees. "18 cm" needs a fact in cm: units are never converted, so 0.18 m does not vouch
  for 18 cm. A number with a count word ("5 balls", "3 of 8 hits", "the 2nd hit") needs a count. A
  bare number, with neither, needs a count or a fact with no unit: a measurement is quoted with its
  unit. The first end of a range takes the unit of the second ("39 and 110 cm", "5-18 cm").
- The size agrees to the precision written: "42" matches 42.2 and "0.13" matches 0.126, but "42.5"
  does not match 42.2. A whole number ending in zeros may be rounded at its last non-zero digit
  when it keeps two significant figures ("150" for 152, "1,400" for 1,437), never more ("100"
  does not stand for 62).
- A written sign agrees: "-13.5 degrees" does not quote +13.5.
- An uncertainty or a spread (a number's "unc", a "sd", a "miss_spread") vouches only for a number
  with no direction word near it: "give or take 6 km/h" may quote it, "dropped by 6 km/h" may not.
- The direction agrees. A direction word a few words either side of the number, in the same
  clause and nearer to it than to any other number, must not be the opposite of the fact's: "18 cm
  in front" does not quote "18 cm behind", and "your speed rose 2.5 m/s" does not quote a change of
  -2.5 m/s. When facts that point along the word's axis match the number's size, one of them must
  agree; a fact with no direction does not rescue a quote that says the wrong way round. With no
  direction word, or words for both ways, the direction is not judged.
"""

from __future__ import annotations

import dataclasses
import math
import re
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

# ---- directions ------------------------------------------------------------------------------

# A sense says which way a signed number points. sense: (axis, flip, word for a positive number,
# word for a negative number). The tools put the word in a number's "direction" field; the checker
# reads it back as (axis, +1 or -1), where +1 is the axis's first list of words below.
SENSES: dict[str, tuple[str, int, str, str]] = {
    "closer": ("closer", +1, "closer", "further away"),  # a gain: how much closer to the target
    "more": ("more", +1, "more", "less"),  # a change in most columns
    "front": ("front", +1, "in front", "behind"),  # where the hand is against the front foot
    "forward": ("front", +1, "further forward", "further back"),  # a change in that
    "right": ("right", +1, "to the right", "to the left"),  # launch direction, aim error
    "rightward": ("right", +1, "further right", "further left"),  # a change in launch direction
    "higher": ("higher", +1, "higher", "lower"),  # launch angle, wall height, height error
    "straighter": ("elbow", +1, "straighter", "more bent"),  # a change in the elbow angle
    "closes_face": ("face", +1, "closes the face", "opens the face"),  # a change in forearm roll
    "opens_face": ("face", -1, "opens the face", "closes the face"),
    "opens_stance": ("stance", +1, "opens the stance", "closes the stance"),  # a change in stance angle
}

# axis: (words for +1, words for -1). Matched whole-word, any case, near the number.
_AXIS_WORDS: dict[str, tuple[str, str]] = {
    "closer": (r"closer|nearer|better|improve[sd]?|improving|improvement",
               r"further|farther|worse|worsen(?:s|ed|ing)?"),
    "more": (r"more|higher|bigger|larger|greater|faster|extra|above|rose|risen|rises?|rising|increase[sd]?|"
             r"increasing|grew|grows?|grown|growing",
             r"less|fewer|lower|smaller|slower|below|dropped|drops?|dropping|fell|falls?|fallen|falling|"
             r"decrease[sd]?|decreasing|shrank|shrinks?|shrunk|shrinking|reduced?|reduces|reducing"),
    "front": (r"in\s+front|ahead|forwards?|earlier|early",
              r"behind|later|late|(?:further|farther)\s+back"),
    "right": (r"(?:to|towards?)\s+(?:the\s+)?right|right\s+of|rightwards?|(?:further|farther|more)\s+right",
              r"(?:to|towards?)\s+(?:the\s+)?left|left\s+of|leftwards?|(?:further|farther|more)\s+left"),
    "higher": (r"higher|above|rose|risen|rises?|rising|raised?|raises|raising|taller",
               r"lower|below|dropped|drops?|fell|fallen|falls?|sank|sinks?"),
    "elbow": (r"straighter|straighten(?:s|ed|ing)?|extend(?:s|ed|ing)?",
              r"bend(?:s|ing)?|bent|flex(?:es|ed|ing)?"),
    "face": (r"close[sd]?|closing|shut(?:s|ting)?", r"open(?:s|ed|ing)?"),
    "stance": (r"open(?:s|ed|ing)?", r"close[sd]?|closing"),
}
_AXIS_RES = {axis: (re.compile(rf"\b(?:{pos})\b", re.IGNORECASE), re.compile(rf"\b(?:{neg})\b", re.IGNORECASE))
             for axis, (pos, neg) in _AXIS_WORDS.items()}

_DIRECTION_OF_WORD: dict[str, tuple[str, int]] = {}
for _axis, _flip, _pos, _neg in SENSES.values():
    _DIRECTION_OF_WORD[_pos] = (_axis, _flip)
    _DIRECTION_OF_WORD[_neg] = (_axis, -_flip)
assert set(a for a, *_ in SENSES.values()) <= set(_AXIS_WORDS), "every sense needs words for its axis"

WINDOW_WORDS = 4  # how far either side of a number a direction word is looked for
GENERIC_AXES = {"more", "closer"}  # their words (more, less, further, better) turn up in all sorts of sentences


def direction_word(sense: str | None, signed: float) -> str | None:
    """The word a number with this sense and sign is quoted with, e.g. ("closer", -12) -> "further away".
    None when there is no sense or the number is zero."""
    if sense is None or not signed:
        return None
    _, _, pos, neg = SENSES[sense]
    return pos if signed > 0 else neg


Direction = tuple[str, int]  # (axis, +1 or -1)

# ---- units, counts and things that are not quantities ----------------------------------------------

# (canonical unit, how it may be written). Longer spellings first: "m/s" before "m".
_UNITS: tuple[tuple[str, str], ...] = (
    ("km/h", r"km\s*/\s*h|kmh|kph|kilomet(?:re|er)s?\s+(?:per|an?)\s+hour"),
    ("mph", r"mph|miles?\s+(?:per|an?)\s+hour"),
    ("m/s", r"m\s*/\s*s|mps|met(?:re|er)s?\s+(?:per|a)\s+second"),
    ("deg/s", r"deg\s*/\s*s|°\s*/\s*s|dps|degrees?\s+(?:per|a)\s+second"),
    ("rpm", r"rpm|revs?\s+(?:per|a)\s+minute"),
    ("fps", r"fps|frames?\s+(?:per|a)\s+second"),
    ("cm", r"cm|centimet(?:re|er)s?"),
    ("mm", r"mm|millimet(?:re|er)s?"),
    ("ms", r"ms|millisecs?|milliseconds?"),
    ("min", r"mins?|minutes?"),
    ("m", r"m|met(?:re|er)s?"),
    ("s", r"s|secs?|seconds?"),
    ("deg", r"°|degrees?|degs?"),
    ("%", r"%|percent|per\s*cent"),
    ("sd", r"sds?|standard\s+deviations?|spreads?|sigmas?|σ"),
    ("hz", r"hz|hertz"),
    ("g", r"g"),
    ("in", r"inch(?:es)?"),  # no tool gives these: a quote in them is a conversion
    ("ft", r"ft|feet|foot"),
    ("yd", r"yds?|yards?"),
)
_UNIT_ALT = "|".join(f"(?:{p})" for _, p in _UNITS)
_UNIT_AT = [(canon, re.compile(rf"(?:\s*-\s*|\s*)(?:(?:more|less|extra|fewer)\s+)?(?P<u>{p})(?![A-Za-z/])",
                               re.IGNORECASE))
            for canon, p in _UNITS]
_UNIT_EXACT = [(canon, re.compile(rf"(?:{p})", re.IGNORECASE)) for canon, p in _UNITS]

_COUNT_NOUN = (r"(?:balls?|hits?|drives?|swings?|shots?|trials?|blocks?|sessions?|predictions?|reps?|frames?|"
               r"times|clips?|candidates?|fix(?:es)?|notes?|players?|feeds?|taps?|samples?)")
_COUNT_ADJ = (r"(?:more|extra|other|clean|good|straight|usable|valid|new|training|retest|test|measured|recorded|"
              r"fault|faulted|of\s+(?:the|your|these|those))")
_COUNT_AFTER = re.compile(rf"(?:\s*-\s*|\s+)(?:{_COUNT_ADJ}\s+){{0,2}}{_COUNT_NOUN}\b", re.IGNORECASE)
_N_OF_M = re.compile(rf"\s+(?:of|out\s+of)\s+(?:the\s+|your\s+|these\s+|those\s+)?\d+\s+(?:{_COUNT_ADJ}\s+){{0,2}}"
                     rf"{_COUNT_NOUN}\b", re.IGNORECASE)
_ORDINAL = re.compile(r"(?:st|nd|rd|th)(?![A-Za-z])", re.IGNORECASE)
_PICTURE = re.compile(r"[dD](?![A-Za-z])")  # "3D", "2D": a picture word, not a quantity

# Tokens that hold digits but are not quantities. They are blanked out before numbers are read.
_ID = re.compile(r"(?<![\w.\-])[A-Za-z][A-Za-z0-9]*(?:[-_./][A-Za-z0-9]+)+(?![\w\-])")  # mock-2026-12-05-009
_HEX = re.compile(r"(?<![\w.\-])(?=[0-9a-f]*[a-f])(?=[0-9a-f]*\d)[0-9a-f]{6,}(?![\w\-])")  # 3f9a01c2e4
_DATE = re.compile(r"\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:?\d{2})?)?")
_TIME = re.compile(r"(?<![\d:.])\d{1,2}:\d{2}(?::\d{2})?(?![\d:])")


def mask(text: str) -> str:
    """The text with ids, hashes, dates and clock times blanked out (same length, so places match)."""
    def blank(m: re.Match[str]) -> str:
        return "_" * len(m.group(0))

    text = _ID.sub(lambda m: blank(m) if any(c.isdigit() for c in m.group(0)) else m.group(0), text)
    text = _DATE.sub(blank, text)
    text = _TIME.sub(blank, text)
    return _HEX.sub(blank, text)


def canonical_unit(unit: str | None) -> str | None:
    """A tool's unit as the checker names it ("deg", "m/s", "%"); None for no unit."""
    unit = (unit or "").strip()
    if not unit:
        return None
    for canon, rx in _UNIT_EXACT:
        if rx.fullmatch(unit):
            return canon
    return unit.lower()


_KEY_UNITS = (("_mps", "m/s"), ("_kmh", "km/h"), ("_dps", "deg/s"), ("_deg", "deg"), ("_pct", "%"), ("_cm", "cm"),
              ("_mm", "mm"), ("_ms", "ms"), ("_hz", "hz"), ("_fps", "fps"), ("_min", "min"), ("_m", "m"), ("_s", "s"))
_NAMED_KEY_UNITS = {"fps_real": "fps", "minutes_since_warmup": "min"}


def unit_of_key(key: str) -> str | None:
    """The unit a result key ends in (width_m -> m, sync_unc_ms -> ms), or None."""
    if key in _NAMED_KEY_UNITS:
        return _NAMED_KEY_UNITS[key]
    for suffix, unit in _KEY_UNITS:
        if key.endswith(suffix):
            return unit
    return None


# ---- finding numbers in text -------------------------------------------------------------------

# A whole numeric token. The lookbehind stops us reading a number out of the middle of a word or
# another number (h07, 1.2.3), and makes the dash in "5-18" a range, not a minus sign.
_DIGITS = re.compile(
    r"(?<![\w.])(?P<sign>[-+−])?(?P<num>(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)(?P<exp>[eE][-+]?\d+)?"
)
_RANGE_GAP = re.compile(r"\s*(?:to|and|or|-|–|—)\s*", re.IGNORECASE)
# Where a clause ends: a direction word on the far side of one is about something else.
_BREAK = re.compile(r"[;:!?()\[\]\n—]|[.,](?=\s|$)")

_ONES = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
    "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
    "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
}
_TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90}
_FRACTIONS = {"half": 0.5, "quarter": 0.25}
_MULTIPLIERS = {"hundred": 100, "thousand": 1000, "dozen": 12}
_CORE_WORDS = tuple(sorted([*_ONES, *_TENS, *_FRACTIONS, *_MULTIPLIERS], key=len, reverse=True))
# One word of a spelled number: a number word, number words run together ("twentyfive"), or "a"/"and".
_SPELLED_TOKEN = rf"(?:(?:{'|'.join(_CORE_WORDS)})+|and|a)"
_SPELLED_WORDS = rf"(?P<words>(?:{_SPELLED_TOKEN}[\s-]+)*{_SPELLED_TOKEN})(?P<approx>-?ish|[\s-]+odd)?"
_MORE_UNIT = r"(?:(?:more|less|extra|fewer)\s+)?"
_SPELLED = re.compile(
    rf"\b{_SPELLED_WORDS}(?![A-Za-z])(?:\s+of(?![A-Za-z]))?(?:\s+an?(?![A-Za-z]))?\s*"
    rf"(?=-?\s*{_MORE_UNIT}(?:{_UNIT_ALT})(?![A-Za-z/]))",
    re.IGNORECASE,
)
# The same words with no unit after them. Only some of these are amounts: see _bare_amount.
_SPELLED_BARE = re.compile(rf"\b{_SPELLED_WORDS}(?![A-Za-z])", re.IGNORECASE)
# A spelled number with no unit is an amount of change when a direction word follows it and then the clause
# ends or leads on ("turn twenty-five more.", "twenty further back", "ten more than now"). "Two more things"
# and "the two better swings" are left alone, and so is "hit eight more and I will score them": after a verb
# for hitting, "N more" is a count of balls.
_BARE_AFTER = re.compile(
    r"\s+(?:(?P<generic>more|less|fewer|extra)|further|farther|closer|nearer|higher|lower|faster|slower|earlier|"
    r"later|ahead|behind|in\s+front|forwards?|backwards?|back|wider|narrower|longer|shorter|bigger|smaller|"
    r"to\s+the\s+(?:left|right))\b"
    r"(?=\s*(?:$|[.,;:!?)\]\n—]|(?:than|and|or|but|so|then|to|now|away|at|through|on|in|of|from|back|forwards?|"
    r"for|with|this|next|before|after)\b))",
    re.IGNORECASE,
)
_COUNT_VERB_BEFORE = re.compile(r"\b(?:hit|play|take|try|do|swing|feed|drive|film|record|serve|score|give|log|"
                                r"another)\s+(?:\S+\s+)?$", re.IGNORECASE)
_BY_BEFORE = re.compile(r"\bby\s+(?:about\s+|around\s+|roughly\s+|some\s+|nearly\s+|almost\s+|just\s+|over\s+|"
                        r"under\s+)?$", re.IGNORECASE)
# Multiples and fractions of something: a ratio, which only a tool's ratio can vouch for.
_RATIO_WORDS = {"twice": 2.0, "double": 2.0, "thrice": 3.0, "triple": 3.0, "treble": 3.0, "quadruple": 4.0,
                "third": 1 / 3, "quarter": 0.25, "fifth": 0.2, "tenth": 0.1, "half": 0.5}
_RATIO = re.compile(
    r"\b(?:(?P<mult>twice|thrice|double|triple|treble|quadruple)(?=\s+(?:as|the|your|its|that|this|it|what|my|his|"
    r"her|their)\b)"
    r"|(?:a|one)\s+(?P<frac>third|quarter|fifth|tenth)(?=\s+(?:more|less|fewer|faster|slower|higher|lower|further|"
    r"farther|closer|bigger|smaller|of|as)\b)"
    r"|(?P<half>half)(?=\s+(?:as|again)\b))",
    re.IGNORECASE,
)
# Fraction signs: "½ m", "1½ m".
_VULGAR = "½⅓⅔¼¾⅕⅖⅗⅘⅙⅚⅐⅛⅜⅝⅞⅑⅒"
_GLYPH = re.compile(rf"(?<![\w.])(?P<sign>[-+−])?(?P<whole>\d+)?(?P<frac>[{_VULGAR}])")
# Roman numerals in capitals, two letters or more ("XV degrees"); read only next to a unit.
_ROMAN = re.compile(r"(?<![A-Za-z])(?=[IVXLCDM]{2,}(?![A-Za-z]))(?P<r>M{0,3}(?:CM|CD|D?C{0,3})(?:XC|XL|L?X{0,3})"
                    r"(?:IX|IV|V?I{0,3}))(?![A-Za-z])")
_ROMAN_VALUES = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100, "D": 500, "M": 1000}


@dataclass(frozen=True)
class Found:
    """One number in a piece of text."""

    text: str  # as written, e.g. "1,400", "-13.5" or "twelve"
    value: float  # its size (sign dropped)
    tol: float  # how far a fact may be from it and still match (rounding)
    unit: str | None = None  # canonical unit written with it ("cm"), or taken from the far end of a range
    count: bool = False  # written as a count: "5 balls", "3 of 8 hits", "the 2nd"
    ratio: bool = False  # a multiple or a fraction of something: "twice as fast", "a third more"
    sign: int = 0  # +1 or -1 when written with a sign
    dirs: frozenset[Direction] = frozenset()  # direction words near it
    unit_text: str = ""  # the unit as written
    start: int = 0
    end: int = 0  # end of the number and its unit
    written: str = ""  # the number and its unit as written, e.g. "10.4°"


def _tolerance(num: str, exp: str | None) -> float:
    if exp:
        return 1e-9  # scientific notation is read whole and exactly: 1.5e2 is 150
    digits = num.replace(",", "")
    if "." in digits:
        decimals = len(digits.split(".")[1])
        return 0.5 * 10 ** (-decimals) + 1e-9
    # A whole number: rounding at the last non-zero digit when two significant figures remain.
    stripped = digits.lstrip("0") or "0"
    trailing = len(stripped) - len(stripped.rstrip("0"))
    significant = len(stripped) - trailing
    if trailing and significant >= 2:
        return 0.5 * 10 ** trailing + 1e-9
    return 0.5 + 1e-9


def split_run(token: str) -> list[str] | None:
    """Number words run together, split: 'twentyfive' -> ['twenty', 'five']. None when token is not made of them."""
    out, i, token = [], 0, token.lower()
    while i < len(token):
        w = next((w for w in _CORE_WORDS if token.startswith(w, i)), None)
        if w is None:
            return None
        out.append(w)
        i += len(w)
    return out or None


def _spelled_value(words: str) -> float | None:
    """'twenty-five' -> 25, 'half' -> 0.5, 'a hundred and five' -> 105, 'a dozen' -> 12, 'twentyfive' -> 25.
    None if not a number."""
    total, current, seen = 0.0, 0.0, False
    for token in re.split(r"[\s-]+", words.lower()):
        if token in ("a", "and", ""):
            continue  # "a hundred" is 100: the multiplier below starts from 1
        for w in split_run(token) or [token]:
            if w in _ONES:
                current += _ONES[w]
            elif w in _TENS:
                current += _TENS[w]
            elif w in _FRACTIONS:
                current += _FRACTIONS[w]
            elif w in ("hundred", "dozen"):
                current = (current or 1.0) * _MULTIPLIERS[w]
            elif w == "thousand":
                total += (current or 1.0) * 1000
                current = 0.0
            else:
                return None
            seen = True
    return total + current if seen else None


def _roman_value(r: str) -> int:
    vals = [_ROMAN_VALUES[c] for c in r]
    return sum(-v if i + 1 < len(vals) and v < vals[i + 1] else v for i, v in enumerate(vals))


def _bare_amount(masked: str, m: re.Match[str], value: float) -> bool:
    """Whether a spelled number with no unit after it is an amount (see _BARE_AFTER and _BY_BEFORE). A count
    written in words ("three of the eight hits", "two more balls") is not: the agent is asked to write them so."""
    end = m.end()
    if value < 2 or _COUNT_AFTER.match(masked, end) or _N_OF_M.match(masked, end) \
            or re.match(r"\s+of\s+(?:the\s+|your\s+|these\s+|those\s+)?\S", masked[end:], re.IGNORECASE):
        return False
    if m.group("approx") or _BY_BEFORE.search(masked, 0, m.start()):
        return True
    after = _BARE_AFTER.match(masked, end)
    return bool(after) and not (after.group("generic") and _COUNT_VERB_BEFORE.search(masked, 0, m.start()))


def _unit_at(text: str, pos: int) -> tuple[str, str, int] | None:
    """(canonical unit, as written, end) when a unit follows text[pos]."""
    for canon, rx in _UNIT_AT:
        m = rx.match(text, pos)
        if m:
            return canon, m.group("u"), m.end()
    return None


def _direction_words(text: str) -> list[tuple[str, int, int, int]]:
    """Every direction word in text: (axis, +1 or -1, start, end)."""
    return [(axis, pol, m.start(), m.end()) for axis, (pos, neg) in _AXIS_RES.items()
            for pol, rx in ((+1, pos), (-1, neg)) for m in rx.finditer(text)]


def _windows(text: str, spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """For each (start, end): the span WINDOW_WORDS words either side of it, cut at its clause's ends."""
    breaks = [(m.start(), m.end()) for m in _BREAK.finditer(text)]
    out = []
    for start, end in spans:
        lo = max((b_end for _, b_end in breaks if b_end <= start), default=0)
        words = list(re.finditer(r"\S+", text[lo:start]))
        if len(words) > WINDOW_WORDS:
            lo += words[-WINDOW_WORDS].start()
        hi = min((b_start for b_start, _ in breaks if b_start >= end), default=len(text))
        words = list(re.finditer(r"\S+", text[end:hi]))
        if len(words) > WINDOW_WORDS:
            hi = end + words[WINDOW_WORDS - 1].end()
        out.append((lo, hi))
    return out


def _assign_directions(text: str, items: list[dict[str, Any]]) -> list[frozenset[Direction]]:
    """The direction words near each number. A word goes to the nearest number whose window holds it, so in
    "0.11 m further back gains 54 cm" the "further back" is about the 0.11 m, not the 54 cm."""
    windows = _windows(text, [(r["start"], r["end"]) for r in items])
    dirs: list[set[Direction]] = [set() for _ in items]
    for axis, pol, ws, we in _direction_words(text):
        best: list[int] = []
        best_d = None
        for i, (r, (lo, hi)) in enumerate(zip(items, windows)):
            if r["inner"] <= ws and we <= r["end"]:
                d = 0
            elif lo <= ws and we <= r["start"]:
                d = r["start"] - we
            elif r["end"] <= ws and we <= hi:
                d = ws - r["end"]
            else:
                continue
            if best_d is None or d < best_d:
                best, best_d = [i], d
            elif d == best_d:
                best.append(i)
        for i in best:
            dirs[i].add((axis, pol))
    return [frozenset(d) for d in dirs]


def numbers_in(text: str) -> list[Found]:
    """Every number written in text, in order, with its unit, count word, sign and nearby directions."""
    masked = mask(text)
    raw: list[dict[str, Any]] = []

    def numeric(written: str, value: float, tol: float, sign: str | None, start: int, pos: int) -> None:
        item: dict[str, Any] = {"text": written, "value": value, "tol": tol, "unit": None, "unit_text": "",
                                "count": False, "sign": 0 if not sign else (+1 if sign == "+" else -1),
                                "start": start, "end": pos, "inner": pos}
        ordinal = _ORDINAL.match(masked, pos)
        unit = None if ordinal else _unit_at(masked, pos)
        if ordinal:
            item.update(count=True, end=ordinal.end())
        elif unit:
            item.update(unit=unit[0], unit_text=unit[1], end=unit[2])
        else:
            c = _COUNT_AFTER.match(masked, pos) or _N_OF_M.match(masked, pos)
            if c:
                item["count"] = True
        raw.append(item)

    for m in _DIGITS.finditer(masked):
        num, exp, sign = m.group("num"), m.group("exp"), m.group("sign")
        pos = m.end()
        if _PICTURE.match(masked, pos) or masked[pos:pos + 1] in tuple(_VULGAR):
            continue  # "1½" is read whole below
        try:
            value = abs(float(num.replace(",", "") + (exp or "")))
        except ValueError:
            continue
        numeric((sign or "") + num + (exp or ""), value, _tolerance(num, exp), sign, m.start(), pos)
    for m in _GLYPH.finditer(masked):
        whole, frac, sign = m.group("whole"), m.group("frac"), m.group("sign")
        value = (int(whole) if whole else 0) + unicodedata.numeric(frac)
        numeric((sign or "") + (whole or "") + frac, value, 0.05 + 1e-9, sign, m.start(), m.end())
    raw.sort(key=lambda r: r["start"])
    # The first end of a range takes the unit (or count word) of the second: "39 and 110 cm", "5-18 cm".
    for a, b in zip(raw, raw[1:]):
        if a["unit"] is None and not a["count"] and (b["unit"] or b["count"]) \
                and _RANGE_GAP.fullmatch(masked, a["end"], b["start"]):
            a.update(unit=b["unit"], unit_text=b["unit_text"], count=b["count"])
    for m in _SPELLED.finditer(masked):
        value = _spelled_value(m.group("words"))
        if value is None:
            continue
        unit = _unit_at(masked, m.end())
        if unit is None:
            continue
        raw.append({"text": m.group("words"), "value": abs(value), "tol": 1e-9, "unit": unit[0], "unit_text": unit[1],
                    "count": False, "sign": 0, "start": m.start("words"), "end": unit[2], "inner": m.end("words")})
    for m in _ROMAN.finditer(masked):
        unit = _unit_at(masked, m.end())
        if unit is not None:
            raw.append({"text": m.group("r"), "value": float(_roman_value(m.group("r"))), "tol": 1e-9, "unit": unit[0],
                        "unit_text": unit[1], "count": False, "sign": 0, "start": m.start(), "end": unit[2],
                        "inner": m.end()})

    def free(start: int, end: int) -> bool:
        return not any(r["start"] < end and start < r["end"] for r in raw)

    for m in _SPELLED_BARE.finditer(masked):
        value = _spelled_value(m.group("words"))
        if value is not None and free(m.start("words"), m.end()) and _bare_amount(masked, m, value):
            raw.append({"text": m.group(0), "value": abs(value), "tol": 1e-9, "unit": None, "unit_text": "",
                        "count": False, "sign": 0, "start": m.start("words"), "end": m.end(), "inner": m.end()})
    for m in _RATIO.finditer(masked):
        word = (m.group("mult") or m.group("frac") or m.group("half")).lower()
        value = _RATIO_WORDS[word]
        if free(m.start(), m.end()):
            raw.append({"text": m.group(0), "value": value, "tol": 0.5 + 1e-9 if value >= 2 else 0.01, "unit": None,
                        "unit_text": "", "count": False, "ratio": True, "sign": 0, "start": m.start(), "end": m.end(),
                        "inner": m.end()})
    raw.sort(key=lambda r: r["start"])
    dirs = _assign_directions(masked, raw)
    for r in raw:
        del r["inner"]
        r["written"] = " ".join(text[r["start"]:r["end"]].split())
    return [Found(dirs=d, **r) for r, d in zip(raw, dirs)]


# ---- facts in tool results -----------------------------------------------------------------------

@dataclass(frozen=True)
class Fact:
    """A number a tool gave this turn, which a quote may match."""

    value: float  # as the tool gave it, sign kept
    unit: str | None  # canonical unit; None for a count or a number with no unit
    count: bool = False
    dirs: frozenset[Direction] = frozenset()  # the way it points
    where: str = ""  # where in the results it is, e.g. "candidates[0].gain.middle"
    word: str = ""  # the tool's direction word, when it gave one ("further away")
    spread: bool = False  # an uncertainty or a spread, which is never a change: see AllowedNumbers.problem

    def reads(self) -> str:
        """How the fact reads, for people: "84 cm closer (candidates[0].gain.middle)"."""
        unit = f" {self.unit}" if self.unit else (" (a count)" if self.count else "")
        word = f" {self.word}" if self.word else ""
        return f"{self.value:g}{unit}{word}" + (f" ({self.where})" if self.where else "")


def _is_number(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _is_spread_key(key: str) -> bool:
    """Keys whose numbers are uncertainties or spreads: sd, miss_spread, sync_unc_ms, ..."""
    parts = key.lower().split("_")
    return parts == ["sd"] or parts[-1] == "spread" or "unc" in parts or "uncertainty" in parts


def _text_facts(text: str, where: str) -> list[Fact]:
    """Numbers in a tool's text that carry a unit or a count word. Anything else vouches for nothing."""
    out = []
    for f in numbers_in(text):
        if f.unit is not None:
            out.append(Fact(-f.value if f.sign < 0 else f.value, f.unit, dirs=f.dirs, where=where))
        elif f.count:
            out.append(Fact(f.value, None, count=True, where=where))
    return out


def facts_from_tools(results: Iterable[Any]) -> list[Fact]:
    """Every fact in some tool results (see the module docstring for what counts)."""
    out: list[Fact] = []

    def walk(x: Any, where: str, key: str) -> None:
        if isinstance(x, bool) or x is None:
            return
        if isinstance(x, (int, float)):
            if not math.isfinite(x):
                return
            unit = unit_of_key(key)
            if unit is not None:
                out.append(Fact(float(x), unit, where=where, spread=_is_spread_key(key)))
            else:
                out.append(Fact(float(x), None, count=isinstance(x, int), where=where))
        elif isinstance(x, str):
            out.extend(_text_facts(x, where))
        elif isinstance(x, dict):
            if _is_number(x.get("value")) and isinstance(x.get("unit"), str):
                unit = canonical_unit(x["unit"])
                word = x.get("direction")
                known = isinstance(word, str) and word in _DIRECTION_OF_WORD
                dirs = frozenset([_DIRECTION_OF_WORD[word]]) if known else frozenset()
                out.append(Fact(float(x["value"]), unit, dirs=dirs, where=where, word=word if known else "",
                                spread=_is_spread_key(key)))
                if _is_number(x.get("unc")):
                    out.append(Fact(float(x["unc"]), unit, where=f"{where}.unc", spread=True))
                if isinstance(x.get("range"), (list, tuple)):
                    out.extend(Fact(float(r), unit, where=f"{where}.range") for r in x["range"] if _is_number(r))
                for k, v in x.items():
                    if k not in ("value", "unit", "unc", "range", "direction", "label"):
                        walk(v, f"{where}.{k}", str(k))
            else:
                for k, v in x.items():
                    walk(v, f"{where}.{k}" if where else str(k), str(k))
        elif isinstance(x, (list, tuple)):
            for i, v in enumerate(x):
                walk(v, f"{where}[{i}]", key)

    for r in results:
        walk(r, "", "")
    return out


# ---- matching --------------------------------------------------------------------------------------

def _kind_fits(f: Found, fact: Fact) -> bool:
    if f.unit is not None:
        return not fact.count and fact.unit == f.unit
    if f.count:
        return fact.count
    if f.ratio:
        return not fact.count and fact.unit is None  # "twice as fast" needs a ratio, never a count
    return fact.count or fact.unit is None  # a bare number: a count, or a number that has no unit


def _direction_fits(f: Found, fact: Fact) -> bool:
    """False only when, on an axis both have words for, the quote says the other way."""
    for axis in {a for a, _ in fact.dirs}:
        said = {p for a, p in f.dirs if a == axis}
        if said and not said & {p for a, p in fact.dirs if a == axis}:
            return False
    return True


def _opposite(fact: Fact) -> str:
    return f"the tool says {fact.word}" if fact.word else "the tool's number points the other way"


@dataclass
class AllowedNumbers:
    """The facts this turn's tools returned. Cleared at the start of every turn.

    values are loose numbers that match any number of the same size whatever its unit, sign or
    direction (the one-shot coach's measured metrics, and the tests of the text gate)."""

    values: list[float] = field(default_factory=list)
    facts: list[Fact] = field(default_factory=list)

    def add_result(self, result: Any, source: str = "") -> None:
        """Add a tool result's facts. source (e.g. "run 3fa2c1d09b7e" for a run_analysis result) is put in
        front of each fact's where, so a quoted number can show which run vouches for it."""
        facts = facts_from_tools([result])
        if source:
            facts = [dataclasses.replace(f, where=f"{source}: {f.where}" if f.where else source) for f in facts]
        self.facts.extend(facts)

    def run_sources(self, text: str, prefix: str = "run ") -> list[tuple[Found, list[str]]]:
        """Each number in text that the checker accepts, with the sources (e.g. "run 3fa2c1d09b7e") of the run
        results that hold it; an empty list when only other tools vouch for it. Numbers it refuses are left out."""
        out = []
        for f in numbers_in(text):
            if self.problem(f) is not None:
                continue
            srcs = sorted({x.where.split(":", 1)[0] for x in self.facts
                           if x.where.startswith(prefix) and _kind_fits(f, x) and abs(abs(x.value) - f.value) <= f.tol})
            out.append((f, srcs))
        return out

    def problem(self, f: Found) -> str | None:
        """None when a fact vouches for f; else what to tell Claude: the number as written, plus why when
        its size and unit match a fact but its sign or direction do not."""
        if any(abs(v - f.value) <= f.tol for v in self.values):
            return None
        # An uncertainty or a spread (speed ± 6 km/h, a 1.9 m/s spread) never vouches for a number said to
        # go some way ("dropped by 6 km/h"): that is a change, and spreads are not changes.
        sized = [x for x in self.facts if _kind_fits(f, x) and abs(abs(x.value) - f.value) <= f.tol
                 and not (x.spread and f.dirs)]
        if not sized:
            return f.text
        signed = [x for x in sized if not f.sign or x.value == 0 or (x.value > 0) == (f.sign > 0)]
        if not signed:
            return f.text
        # Facts that point along an axis the quote has a word for decide it: in "the ball left 13 degrees to
        # the right", a launch direction of 13 degrees to the left is what is quoted, wrongly, and a shoulder
        # turn of 13.1 degrees (no direction) does not rescue it.
        axes = {a for a, _ in f.dirs}
        pointed = [x for x in signed if any(a in axes for a, _ in x.dirs)]
        if pointed:
            if any(_direction_fits(f, x) for x in pointed):
                return None
            return f"{f.written or f.text} ({_opposite(pointed[0])})"
        # No fact points along the quote's axes. One that points along another axis can't vouch for a quote
        # that points along a specific one: "0.09 m higher" does not quote "0.09 m in front".
        specific = axes - GENERIC_AXES
        if any(not x.dirs or not specific for x in signed):
            return None
        return f.text

    def unsourced(self, text: str) -> list[str]:
        """What is wrong with the numbers in text, one entry per number no fact vouches for."""
        return [p for p in (self.problem(f) for f in numbers_in(text)) if p is not None]

    def clear(self) -> None:
        self.values.clear()
        self.facts.clear()


def unsourced_numbers(text: str, allowed: Iterable[float]) -> list[str]:
    """The numbers in text that match none of some plain measured values (loose: any unit or sign)."""
    a = AllowedNumbers([abs(float(v)) for v in allowed if v is not None and math.isfinite(float(v))])
    return a.unsourced(text)


# ---- the spoken cue -----------------------------------------------------------------------------

MAX_CUE_WORDS = 12
CUE_PREFIX = re.compile(r"^\s*(?:\*\*)?cue(?:\*\*)?\s*:\s*(?:\*\*)?", re.IGNORECASE)
_NUMBER_WORDS = set(_ONES) | set(_TENS) | set(_FRACTIONS) | {"hundred", "thousand"}
# Words a spoken cue may not hold, beyond the number words: multiples and fractions.
_CUE_NUMBER_WORDS = (_NUMBER_WORDS - {"one"}) | {"dozen", "dozens", "twice", "thrice", "double", "triple", "treble",
                                                "quadruple", "third", "thirds", "quarters", "halves"}


def _cue_has_number(cue: str) -> bool:
    """Digits of any script and fraction signs (½), Roman numerals in capitals (IV), and number words, also inside
    hyphens or run together: "twenty-five", "twentyfive", "forty-ish", "a dozen", "twice"."""
    if any(unicodedata.numeric(c, None) is not None for c in cue):
        return True
    if any(m.group("r") for m in _ROMAN.finditer(cue)):
        return True
    for token in re.findall(r"[^\W\d_]+", cue.lower()):
        for word in {token, token.removesuffix("ish")}:
            run = split_run(word)
            if word in _CUE_NUMBER_WORDS or (run and run != ["one"]):
                return True
    return False


def split_cue(text: str) -> tuple[str, str | None]:
    """(reply without the cue line, the cue) when the reply has a 'Cue: ...' line."""
    keep, cue = [], None
    for line in text.splitlines():
        if cue is None and CUE_PREFIX.match(line):
            cue = CUE_PREFIX.sub("", line).strip().strip("*").strip().strip('"“”').strip()
        else:
            keep.append(line)
    return "\n".join(keep).strip(), cue


def cue_problems(cue: str) -> list[str]:
    """Why a cue can't be spoken mid-session: empty, more than one sentence, over 12 words, or numbers."""
    cue = cue.strip()
    if not cue:
        return ["the cue is empty"]
    problems = []
    if re.search(r"[.!?]+\s+\S", cue):
        problems.append("the cue must be one sentence")
    words = cue.split()
    if len(words) > MAX_CUE_WORDS:
        problems.append(f"the cue has {len(words)} words; the limit is {MAX_CUE_WORDS}")
    if _cue_has_number(cue):
        problems.append("the cue must have no numbers in it")
    return problems


__all__ = [
    "AllowedNumbers", "CUE_PREFIX", "Fact", "Found", "MAX_CUE_WORDS", "SENSES", "canonical_unit", "cue_problems",
    "direction_word", "facts_from_tools", "mask", "numbers_in", "split_cue", "split_run", "unit_of_key",
    "unsourced_numbers",
]
