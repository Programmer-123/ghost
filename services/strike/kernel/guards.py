"""The forbidden-advice check: run on every coach message before it is shown; one hit blocks the message.
Owner: aryan.

The message and each phrase are normalised the same way (lower case, hyphens, underscores, slashes and
punctuation to spaces, runs of spaces to one). A phrase matches whole words only, so "spar" never blocks "spare".
A pattern is a regular expression on the normalised text, for things a phrase can't say (any number next to a
joint, say). A blocked message is never shown, and never shown in part: the caller gets the hits, not a rewrite.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

from strike.kernel.pack_v2 import Forbidden, PackV2

_PUNCT = re.compile(r"[^\w\s.]|_")
_SPACES = re.compile(r"\s+")


def normalise(text: str) -> str:
    """Lower case, punctuation (but the decimal point) to spaces, single spaces."""
    t = _PUNCT.sub(" ", text.lower())
    t = re.sub(r"(?<!\d)\.|\.(?!\d)", " ", t)  # a full stop is a space; a decimal point stays
    return _SPACES.sub(" ", t).strip()


def _regex(f: Forbidden) -> re.Pattern[str]:
    if f.kind == "pattern":
        return re.compile(f.text)
    words = normalise(f.text)
    return re.compile(r"(?<!\w)" + r"\s+".join(re.escape(w) for w in words.split(" ")) + r"(?!\w)")


def hits(message: str, forbidden: Iterable[Forbidden]) -> list[str]:
    """The forbidden entries (their text) that this message trips."""
    text = normalise(message)
    return [f.text for f in forbidden if _regex(f).search(text)]


@dataclass(frozen=True)
class Screened:
    """A message after the check: shown is the message when nothing hit, else None."""

    shown: str | None
    blocked: bool
    hits: tuple[str, ...]
    reason: str = ""


def screen(message: str, packs: PackV2 | Iterable[PackV2]) -> Screened:
    """Check a coach message against every forbidden entry of these packs."""
    plist = [packs] if isinstance(packs, PackV2) else list(packs)
    found = tuple(h for p in plist for h in hits(message, p.guards.forbidden))
    if found:
        return Screened(None, True, found, "blocked: the message gives advice a pack forbids "
                                           f"({'; '.join(found)})")
    return Screened(message, False, ())


__all__ = ["Screened", "hits", "normalise", "screen"]
