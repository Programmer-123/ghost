"""The four packs, loaded through the strike engine core and refused unless they lint clean. Owner: aryan.

say() is the forbidden-advice check (strike.kernel.guards.screen) on any sentence the report writes for the player:
a sentence that trips the pack's list is never shown, and the page is not written.
"""

from __future__ import annotations

from strike.kernel.guards import screen
from strike.kernel.lint_v2 import lint_v2
from strike.kernel.pack_v2 import PackV2
from strike.packs_v2 import load

from packdemo.io import PackdemoError

TENNIS, BADMINTON, GOLF, BOXING = "tennis_forehand", "badminton_clear", "golf_7iron", "boxing"
PACKS: tuple[str, ...] = (TENNIS, BADMINTON, GOLF, BOXING)
SKILL = {TENNIS: "fh_drive", BADMINTON: "overhead_clear", GOLF: "iron_full"}  # boxing: each strike names its punch
OUTCOME = {TENNIS: "landing_short_of_baseline", BADMINTON: "landing_short_of_back_line", GOLF: "start_line",
           BOXING: "fist_peak_speed"}
COUNT = {TENNIS: "forehands", BADMINTON: "overheads", GOLF: "swings", BOXING: "punches"}
SKILL_COUNT = {"jab": "jabs", "cross": "crosses"}
DOC = {TENNIS: "PACKS2.md", BADMINTON: "PACKS2.md", GOLF: "PACKS3.md", BOXING: "PACKS3.md"}


class AdviceBlocked(PackdemoError):
    """A sentence the pack's forbidden-advice list blocks (never shown)."""


def pack(name: str) -> PackV2:
    """One of PACKS, after lint_v2 (refused with its problems when not clean)."""
    if name not in PACKS:
        raise PackdemoError(f"--pack {name!r}: use one of {', '.join(PACKS)}")
    p = load(name)
    problems = lint_v2(p)
    if problems:
        raise PackdemoError(f"the {p.pack} pack does not lint clean: {'; '.join(problems)}")
    return p


def say(text: str, p: PackV2) -> str:
    """The sentence as it may be shown, or AdviceBlocked when the pack forbids it."""
    out = screen(text, p)
    if out.blocked or out.shown is None:
        raise AdviceBlocked(f"{out.reason}: {text!r}")
    return out.shown


__all__ = ["AdviceBlocked", "BADMINTON", "BOXING", "COUNT", "DOC", "GOLF", "OUTCOME", "PACKS", "SKILL", "SKILL_COUNT",
           "TENNIS", "pack", "say"]
