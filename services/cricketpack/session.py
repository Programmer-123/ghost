"""The session file: what one bowling or batting session holds, checked before any report runs. Owner: aryan.

    kind            "cricket_session"
    sport           bowling or batting
    label           MOCK (made up) or MEASURED (from other tools' files); every value in it carries this label
    day             the session's date (YYYY-MM-DD)
    player          age (years, as typed), level (one of the pack's levels) and style inputs (the pack's choices)
    kit             the items the player has (strike.kernel.kit: phone, watch, tape, radar, bat_sensor, ...)
    deliveries      in order; each has an id and its events (strike.kernel.contact event types, checked there)
    bowling only    history (earlier days: day, deliveries), coach_plan (the coach's own limits), bowltarget
                    (a target_practice.json path, optional); each delivery has a spell and its measures
    batting only    each delivery has a block, its feed (type, ball, and for a machine its speed and settings), its
                    zone (length_m and line_m, or a typed length band and line band), the shot, and its outcome
                    (runs, false_shot, dismissed), and its measures

A bowling delivery must have a release and no impact; a batting delivery must have the feed's external reference.
"""

from __future__ import annotations

import re
from datetime import date
from typing import Any

from strike.kernel.contact import TimedEvent
from strike.kernel.kit import KIT_ITEMS
from strike.kernel.pack_v2 import PackError, PackV2
from strike.kernel.style import check_style

from cricketpack.io import CricketError

LABELS = ("MOCK", "MEASURED")
ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


def _day(text: Any, where: str) -> date:
    try:
        return date.fromisoformat(str(text))
    except ValueError:
        raise CricketError(f"{where}: {text!r} is not a date (YYYY-MM-DD)") from None


def events(d: dict[str, Any], label: str) -> list[TimedEvent]:
    """A delivery's events as the core's TimedEvent (which refuses unknown kinds and sources)."""
    out = []
    for ev in d.get("events") or []:
        try:
            out.append(TimedEvent(kind=str(ev.get("kind")), time_s=ev.get("time_s"), label=label,
                                  sources=tuple(ev.get("sources") or ()), agreed=tuple(ev.get("agreed") or ()),
                                  detail={k: v for k, v in ev.items() if k not in ("kind", "time_s", "sources",
                                                                                     "agreed")}))
        except ValueError as exc:
            raise CricketError(f"delivery {d.get('id')}: {exc}") from None
    return out


def check(s: Any, p: PackV2, sport: str) -> dict[str, Any]:
    """The session, checked against the pack; CricketError says what to fix."""
    if not isinstance(s, dict) or s.get("kind") != "cricket_session":
        raise CricketError("not a cricket session file (kind must be cricket_session)")
    if s.get("sport") != sport:
        raise CricketError(f"this is a {s.get('sport')} session, not {sport}")
    if s.get("label") not in LABELS:
        raise CricketError(f"label must be one of {', '.join(LABELS)}")
    _day(s.get("day"), "day")
    player = s.get("player") or {}
    age = player.get("age")
    if age is not None and (isinstance(age, bool) or not isinstance(age, int) or not 5 <= age <= 99):
        raise CricketError(f"player age {age!r}: a whole number of years, or leave it out (the gate then asks)")
    if player.get("level") not in set(p.levels):
        raise CricketError(f"player level {player.get('level')!r}: one of {', '.join(p.levels)}")
    try:
        check_style(p, player.get("style") or {})
    except PackError as exc:
        raise CricketError(str(exc)) from None
    kit = s.get("kit") or []
    if not kit or any(k not in KIT_ITEMS for k in kit):
        raise CricketError(f"kit {kit!r}: items from {', '.join(sorted(KIT_ITEMS))}")
    dels = s.get("deliveries")
    if not isinstance(dels, list) or not dels:
        raise CricketError("the session has no deliveries")
    ids = [str(d.get("id")) for d in dels]
    if len(set(ids)) != len(ids) or not all(ID_RE.match(i) for i in ids):
        raise CricketError("each delivery needs its own id (letters, digits, '.', '_' or '-')")
    known = set(p.measure_ids)
    for d in dels:
        evs = events(d, s["label"])
        kinds = {e.kind for e in evs}
        if sport == "bowling":
            if "release" not in kinds or "impact" in kinds:
                raise CricketError(f"delivery {d['id']}: a bowling delivery has a release and no impact")
            if not ID_RE.match(str(d.get("spell", ""))):
                raise CricketError(f"delivery {d['id']}: needs a spell name")
        else:
            if "external_reference" not in kinds:
                raise CricketError(f"delivery {d['id']}: a batting delivery needs the feed's external reference")
            if not ID_RE.match(str(d.get("block", ""))):
                raise CricketError(f"delivery {d['id']}: needs a block name")
        strangers = sorted(set(d.get("measures") or {}) - known)
        if strangers:
            raise CricketError(f"delivery {d['id']}: measures {strangers} are not measures of the {p.pack} pack")
    for h in s.get("history") or []:
        _day(h.get("day"), "history day")
        if not isinstance(h.get("deliveries"), int) or h["deliveries"] < 0:
            raise CricketError("each history day needs a whole number of deliveries")
    return s


__all__ = ["LABELS", "check", "events"]
