"""The two cricket packs, loaded through the strike engine core and refused unless they lint clean. Owner: aryan.

say() is the forbidden-advice check (strike.kernel.guards.screen) on any sentence the report writes for the player:
a sentence that trips the pack's list is never shown, and the page is not written.
"""

from __future__ import annotations

from strike.kernel.guards import screen
from strike.kernel.lint_v2 import lint_v2
from strike.kernel.pack_v2 import PackV2
from strike.packs_v2 import load

from cricketpack.io import CricketError

BOWLING, BATTING = "cricket_fast_bowling", "cricket_batting"
PACK_FOR = {"bowling": BOWLING, "batting": BATTING}
SKILL_FOR = {"bowling": "fast_seam_delivery", "batting": "front_foot_drive"}


class AdviceBlocked(CricketError):
    """A sentence the pack's forbidden-advice list blocks (never shown)."""


def pack(sport: str) -> PackV2:
    """The pack for bowling or batting, after lint_v2 (refused with its problems when not clean)."""
    if sport not in PACK_FOR:
        raise CricketError(f"--sport {sport!r}: use bowling or batting")
    p = load(PACK_FOR[sport])
    problems = lint_v2(p)
    if problems:
        raise CricketError(f"the {p.pack} pack does not lint clean: {'; '.join(problems)}")
    return p


def say(text: str, p: PackV2) -> str:
    """The sentence as it may be shown, or AdviceBlocked when the pack forbids it."""
    out = screen(text, p)
    if out.blocked or out.shown is None:
        raise AdviceBlocked(f"{out.reason}: {text!r}")
    return out.shown


__all__ = ["AdviceBlocked", "BATTING", "BOWLING", "PACK_FOR", "SKILL_FOR", "pack", "say"]
