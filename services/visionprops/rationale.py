"""The number check on Claude's words: a rationale is printed only when it carries no invented number. Owner: aryan.

Claude writes each rationale BEFORE anything has run, so it has nothing it may quote. The functions take the list
of numbers that may be quoted; the pipeline passes the numbers computed before the rationale was written, which is
none, so every number in a rationale is refused. (The rule first registered passed every number any instrument
computed later in the run, as summarised by summary_numbers; validate's V5 shows it let an invented number through
when it happened to equal an unrelated instrument's statistic. pipeline.check_rationales keeps both.)

Two checks, both must find nothing:
- coach.numbers.unsourced_numbers, the repo's checker (digits, and spelled numbers next to a unit such as
  "twenty-five cm");
- spelled number words anywhere ("twenty-five", "twenty five", "twelve", "half"), which the repo's checker leaves
  alone when no unit follows. An instrument computes floats, never words, so a number word is never sourced.
  "one" on its own is allowed (it is how English says "a": "one swing"), but not inside a longer number.

A rationale that fails is withheld: it is not printed, and the output says which numbers were refused.
"""

from __future__ import annotations

import math
import re
from typing import Iterable, Sequence

import numpy as np

from coach.numbers import unsourced_numbers

ONES = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve",
        "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen")
TENS = ("twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety")
OTHERS = ("half", "quarter", "hundred", "thousand", "million", "dozen")
_WORD = "|".join(sorted(ONES + TENS + OTHERS, key=len, reverse=True))
NUMBER_WORDS = re.compile(rf"\b(?:{_WORD})(?:(?:[\s-]+|[\s-]+and[\s-]+)(?:{_WORD}))*\b", re.IGNORECASE)


def number_words(text: str) -> list[str]:
    """Every spelled number in text, longest run first ("twenty five" is one entry). A lone "one" is left out."""
    return [m.group(0) for m in NUMBER_WORDS.finditer(text) if m.group(0).lower() != "one"]


def summary_numbers(values: Sequence[float] | None) -> list[float]:
    """What an instrument computed that may be quoted: count, missing, mean, sd, min and max of its values, to six
    significant figures (as discovery's tools print them)."""
    if values is None:
        return []
    v = np.array([np.nan if x is None else float(x) for x in values], dtype=float)
    good = v[np.isfinite(v)]
    out = [float(len(v)), float(len(v) - len(good))]
    if len(good):
        out += [float(f"{x:.6g}") for x in (good.mean(), good.std(), good.min(), good.max())]
    return out


def refused_numbers(text: str, allowed: Iterable[float]) -> list[str]:
    """The numbers in text that no instrument computed in this run: the repo's check, then the number words."""
    keep = [float(a) for a in allowed if a is not None and math.isfinite(float(a))]
    found = list(unsourced_numbers(text, keep))
    for w in number_words(text):
        if w not in found:
            found.append(w)
    return found


def shown(text: str, allowed: Iterable[float]) -> tuple[str, list[str]]:
    """(what may be printed, the refused numbers). A rationale with a refused number is withheld."""
    refused = refused_numbers(text, allowed)
    if refused:
        return "[rationale withheld: it quoted numbers no instrument computed in this run]", refused
    return text, []


__all__ = ["NUMBER_WORDS", "number_words", "refused_numbers", "shown", "summary_numbers"]
