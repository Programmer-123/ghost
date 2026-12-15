"""Pack v2 event types: the timed events a contact-timing step would emit. Owner: aryan.

Types only. Working out when a contact happened (sound, the watch's shock, video, and whether they agree) belongs
to another part of the project; nothing here fuses or times anything. A pack names which of EVENT_TYPES it uses.

    impact              the implement or the hand meets the object
    release             the object leaves the hand, with no impact
    foot_strike         a foot lands (back foot, front foot, stride foot)
    external_reference  something outside the player: the incoming ball's bounce, a feed's release, a landing mark
    none                shadow work: no contact at all
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

IMPACT, RELEASE, FOOT_STRIKE, EXTERNAL_REFERENCE, NO_CONTACT = (
    "impact", "release", "foot_strike", "external_reference", "none")
EVENT_TYPES: tuple[str, ...] = (IMPACT, RELEASE, FOOT_STRIKE, EXTERNAL_REFERENCE, NO_CONTACT)
# what a timing source can be; a fused event lists the ones that agreed
SOURCES: tuple[str, ...] = ("sound", "watch", "video", "second_video", "user")


@dataclass(frozen=True)
class TimedEvent:
    """One event on a session's clock. time_s is None for `none` (shadow work has no contact).

    sources: the sources that were looked at; agreed: the ones that agreed within spread_s (empty when only one
    source was looked at). The label is MEASURED for a real recording and MOCK in tests."""

    kind: str
    time_s: float | None
    label: str
    sources: tuple[str, ...] = ()
    agreed: tuple[str, ...] = ()
    spread_s: float | None = None
    detail: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.kind not in EVENT_TYPES:
            raise ValueError(f"event kind {self.kind!r} is not one of {', '.join(EVENT_TYPES)}")
        unknown = [s for s in self.sources + self.agreed if s not in SOURCES]
        if unknown:
            raise ValueError(f"unknown timing sources {unknown}; a source is one of {', '.join(SOURCES)}")
        if any(s not in self.sources for s in self.agreed):
            raise ValueError("a source can only agree if it was looked at")
        if (self.kind == NO_CONTACT) != (self.time_s is None):
            raise ValueError("only a `none` event has no time, and a `none` event never has one")


@dataclass(frozen=True)
class ImpactEvent(TimedEvent):
    kind: str = IMPACT
    time_s: float | None = 0.0
    label: str = "MOCK"


@dataclass(frozen=True)
class ReleaseEvent(TimedEvent):
    kind: str = RELEASE
    time_s: float | None = 0.0
    label: str = "MOCK"


@dataclass(frozen=True)
class FootStrikeEvent(TimedEvent):
    """detail['foot'] says which foot, in the pack's words (for example back or front)."""

    kind: str = FOOT_STRIKE
    time_s: float | None = 0.0
    label: str = "MOCK"


@dataclass(frozen=True)
class ExternalReferenceEvent(TimedEvent):
    kind: str = EXTERNAL_REFERENCE
    time_s: float | None = 0.0
    label: str = "MOCK"


@dataclass(frozen=True)
class NoContactEvent(TimedEvent):
    kind: str = NO_CONTACT
    time_s: float | None = None
    label: str = "MOCK"


__all__ = ["EVENT_TYPES", "EXTERNAL_REFERENCE", "ExternalReferenceEvent", "FOOT_STRIKE", "FootStrikeEvent", "IMPACT",
           "ImpactEvent", "NO_CONTACT", "NoContactEvent", "RELEASE", "ReleaseEvent", "SOURCES", "TimedEvent"]
