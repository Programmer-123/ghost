"""The number checker: every number Claude writes must come from the code.

Rule: code measures, Claude explains and decides. Claude may quote a number only when a
tool returned it in the same turn. This module finds every number in a piece of Claude's
text and checks it against the numbers the tools returned.

What counts as a number in Claude's text:
- Any digits standing on their own: 42, 42.2, -13.5, −13.5 (Unicode minus), .148, 1,400,
  1.5e2, the 18 in "18cm", both ends of "5-18 cm" or "5–18 cm", and the 2 in "2nd".
- Spelled-out numbers next to a unit: "twelve degrees", "twenty-five cm", "half a metre".
  ("one fix" or "the second hit" are words, not quantities, and are left alone.)

What does not count: digits inside a word or an id (h07, C5, IMG_5341, data1) and "3D"/"2D".

When a number matches a tool's number:
- The sign is ignored: "18 cm behind your foot" quotes the measurement -18 cm.
- Rounding is allowed to the precision written: "42" matches 42.2 and "0.13" matches
  0.126, but "42.5" does not match 42.2. A whole number ending in zeros may be rounded at
  its last non-zero digit when it keeps two significant figures ("150" for 152,
  "1,400" for 1,437), never more ("100" does not stand for 62).
- Unit words are fine next to a number ("42 m/s", "42 metres per second"), but units are
  never converted: a tool that wants km/h quoted returns km/h too.

Numbers inside tool results are collected from every numeric value and from every number
written inside a text value (hit ids, "3 of 8 hits").
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

# A whole numeric token. The lookbehind stops us reading a number out of the middle of a
# word or another number (h07, IMG_5341, 1.2.3). Thousands separators need groups of three.
_DIGITS = re.compile(
    r"(?<![\w.])(?P<sign>[-+−])?(?P<num>(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)(?P<exp>[eE][-+]?\d+)?(?P<after>[A-Za-z]*)"
)
# "3D", "2D": a picture word, not a quantity.
_NOT_A_QUANTITY_SUFFIX = {"d"}

_ONES = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
    "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
    "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
}
_TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90}
_FRACTIONS = {"half": 0.5, "quarter": 0.25}
_NUMBER_WORD = "|".join(sorted([*_ONES, *_TENS, *_FRACTIONS, "hundred", "thousand", "a", "and"], key=len, reverse=True))
_UNIT_WORDS = (
    r"(?:degrees?|deg\b|°|metres?|meters?|m\b|centimetres?|centimeters?|cm\b|millimetres?|millimeters?|mm\b|"
    r"seconds?|s\b|milliseconds?|ms\b|percent|per\s*cent|%|km/h|kph|mph|m/s|kilometres?\s+per\s+hour|"
    r"kilometers?\s+per\s+hour|metres?\s+per\s+second|meters?\s+per\s+second|g\b|rpm)"
)
_SPELLED = re.compile(
    rf"\b(?P<words>(?:(?:{_NUMBER_WORD})[\s-]+)*(?:{_NUMBER_WORD}))(?:\s+of)?(?:\s+an?)?\s*(?=-?\s*{_UNIT_WORDS})",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Found:
    """One number in a piece of text."""

    text: str  # as written, e.g. "1,400" or "twelve"
    value: float  # its size (sign dropped)
    tol: float  # how far a tool number may be from it and still match (rounding)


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


def _spelled_value(words: str) -> float | None:
    """'twenty-five' -> 25, 'half' -> 0.5, 'a hundred and five' -> 105. None if not a number."""
    total, current, seen = 0.0, 0.0, False
    for w in re.split(r"[\s-]+", words.lower()):
        if w in ("a", "and", ""):
            continue  # "a hundred" is 100: the multiplier below starts from 1
        if w in _ONES:
            current += _ONES[w]
        elif w in _TENS:
            current += _TENS[w]
        elif w in _FRACTIONS:
            current += _FRACTIONS[w]
        elif w == "hundred":
            current = (current or 1.0) * 100
        elif w == "thousand":
            total += (current or 1.0) * 1000
            current = 0.0
        else:
            return None
        seen = True
    return total + current if seen else None


def numbers_in(text: str) -> list[Found]:
    """Every number Claude wrote, in order."""
    found: list[Found] = []
    for m in _DIGITS.finditer(text):
        after = m.group("after") or ""
        if after.lower() in _NOT_A_QUANTITY_SUFFIX:
            continue
        num, exp = m.group("num"), m.group("exp")
        raw = num.replace(",", "") + (exp or "")
        try:
            value = abs(float(raw))
        except ValueError:
            continue
        found.append(Found(text=m.group(0).rstrip("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"),
                           value=value, tol=_tolerance(num, exp)))
    for m in _SPELLED.finditer(text):
        value = _spelled_value(m.group("words"))
        if value is not None:
            found.append(Found(text=m.group("words"), value=abs(value), tol=1e-9))
    return found


def numbers_from_tools(results: Iterable[Any]) -> list[float]:
    """Every number in some tool results: numeric values, and numbers written inside text values."""
    out: list[float] = []

    def walk(x: Any) -> None:
        if isinstance(x, bool) or x is None:
            return
        if isinstance(x, (int, float)):
            if math.isfinite(x):
                out.append(abs(float(x)))
        elif isinstance(x, str):
            out.extend(f.value for f in numbers_in(x) if math.isfinite(f.value))
        elif isinstance(x, dict):
            for v in x.values():
                walk(v)
        elif isinstance(x, (list, tuple)):
            for v in x:
                walk(v)

    for r in results:
        walk(r)
    return out


@dataclass
class AllowedNumbers:
    """The numbers the tools returned in this turn. Reset at the start of every turn."""

    values: list[float] = field(default_factory=list)

    def add_result(self, result: Any) -> None:
        self.values.extend(numbers_from_tools([result]))

    def allows(self, f: Found) -> bool:
        return any(abs(v - f.value) <= f.tol for v in self.values)

    def unsourced(self, text: str) -> list[str]:
        """The numbers in text that no tool returned this turn, as written."""
        return [f.text for f in numbers_in(text) if not self.allows(f)]

    def clear(self) -> None:
        self.values.clear()


def unsourced_numbers(text: str, allowed: Iterable[float]) -> list[str]:
    a = AllowedNumbers([abs(float(v)) for v in allowed if v is not None and math.isfinite(float(v))])
    return a.unsourced(text)


# ---- the spoken cue -----------------------------------------------------------------

MAX_CUE_WORDS = 12
CUE_PREFIX = re.compile(r"^\s*(?:\*\*)?cue(?:\*\*)?\s*:\s*(?:\*\*)?", re.IGNORECASE)
_NUMBER_WORDS = set(_ONES) | set(_TENS) | set(_FRACTIONS) | {"hundred", "thousand"}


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
    if re.search(r"\d", cue) or any(w.strip(".,!?;:'\"").lower() in _NUMBER_WORDS - {"one"} for w in words):
        problems.append("the cue must have no numbers in it")
    return problems


__all__ = [
    "AllowedNumbers", "CUE_PREFIX", "Found", "MAX_CUE_WORDS", "cue_problems", "numbers_from_tools", "numbers_in",
    "split_cue", "unsourced_numbers",
]
