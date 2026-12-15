"""The session file: what one tennis forehand or badminton clear session holds, checked before any report runs.
Owner: aryan.

    kind        "packdemo_session"
    pack        tennis_forehand or badminton_clear
    label       MOCK (made up) or MEASURED (from other tools' files); every value in it carries this label
    day         the session's date (YYYY-MM-DD)
    player      level (one of the pack's levels), style inputs (the pack's choices); badminton: reach_m as typed
    kit         the items the player has (strike.kernel.kit: phone, watch, tape, radar, ...)
    shuttle     badminton only: feather or plastic (picks the aerodynamic length)
    strikes     in order; each has an id, a block, its measures (the pack's ids only) and either its events
                (strike.kernel.contact event types, checked there) or, for badminton, contact times per source
                (watch, sound, video: timing.py reads the watch first)

Every strike must have an impact: an impact event, or at least one contact time.
"""

from __future__ import annotations

import re
from datetime import date
from typing import Any

from strike.kernel.contact import TimedEvent
from strike.kernel.kit import KIT_ITEMS
from strike.kernel.pack_v2 import PackError, PackV2
from strike.kernel.style import check_style

from packdemo.io import PackdemoError
from packdemo.shuttle import TYPES
from packdemo.timing import ORDER

LABELS = ("MOCK", "MEASURED")
ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


def events(st: dict[str, Any], label: str) -> list[TimedEvent]:
    """A strike's events as the core's TimedEvent (which refuses unknown kinds and sources)."""
    out = []
    for ev in st.get("events") or []:
        try:
            out.append(TimedEvent(kind=str(ev.get("kind")), time_s=ev.get("time_s"), label=label,
                                  sources=tuple(ev.get("sources") or ()), agreed=tuple(ev.get("agreed") or ()),
                                  detail={k: v for k, v in ev.items() if k not in ("kind", "time_s", "sources",
                                                                                     "agreed")}))
        except ValueError as exc:
            raise PackdemoError(f"strike {st.get('id')}: {exc}") from None
    return out


def check(s: Any, p: PackV2) -> dict[str, Any]:
    """The session, checked against the pack; PackdemoError says what to fix."""
    if not isinstance(s, dict) or s.get("kind") != "packdemo_session":
        raise PackdemoError("not a packdemo session file (kind must be packdemo_session)")
    if s.get("pack") != p.pack:
        raise PackdemoError(f"this is a {s.get('pack')} session, not {p.pack}")
    if s.get("label") not in LABELS:
        raise PackdemoError(f"label must be one of {', '.join(LABELS)}")
    try:
        date.fromisoformat(str(s.get("day")))
    except ValueError:
        raise PackdemoError(f"day {s.get('day')!r} is not a date (YYYY-MM-DD)") from None
    player = s.get("player") or {}
    if player.get("level") not in set(p.levels):
        raise PackdemoError(f"player level {player.get('level')!r}: one of {', '.join(p.levels)}")
    try:
        check_style(p, player.get("style") or {})
    except PackError as exc:
        raise PackdemoError(str(exc)) from None
    reach = player.get("reach_m")
    if reach is not None and (isinstance(reach, bool) or not isinstance(reach, (int, float)) or not 1 < reach < 3.5):
        raise PackdemoError(f"player reach_m {reach!r}: metres, as typed (or leave it out)")
    kit = s.get("kit") or []
    if not kit or any(k not in KIT_ITEMS for k in kit):
        raise PackdemoError(f"kit {kit!r}: items from {', '.join(sorted(KIT_ITEMS))}")
    if p.sport == "badminton" and s.get("shuttle") not in TYPES:
        raise PackdemoError(f"shuttle {s.get('shuttle')!r}: one of {', '.join(TYPES)}")
    strikes = s.get("strikes")
    if not isinstance(strikes, list) or not strikes:
        raise PackdemoError("the session has no strikes")
    ids = [str(st.get("id")) for st in strikes]
    if len(set(ids)) != len(ids) or not all(ID_RE.match(i) for i in ids):
        raise PackdemoError("each strike needs its own id (letters, digits, '.', '_' or '-')")
    known = set(p.measure_ids)
    for st in strikes:
        if not ID_RE.match(str(st.get("block", ""))):
            raise PackdemoError(f"strike {st['id']}: needs a block name")
        kinds = {e.kind for e in events(st, s["label"])}
        contact = st.get("contact") or {}
        if not isinstance(contact, dict) or sorted(set(contact) - set(ORDER)):
            raise PackdemoError(f"strike {st['id']}: contact times come from {', '.join(ORDER)} only")
        if "impact" not in kinds and not contact:
            raise PackdemoError(f"strike {st['id']}: needs an impact event or contact times")
        strangers = sorted(set(st.get("measures") or {}) - known)
        if strangers:
            raise PackdemoError(f"strike {st['id']}: measures {strangers} are not measures of the {p.pack} pack")
        for k, v in (st.get("measures") or {}).items():
            if v is not None and (isinstance(v, bool) or not isinstance(v, (int, float))):
                raise PackdemoError(f"strike {st['id']}: measure {k} must be a number or null")
    return s


__all__ = ["LABELS", "check", "events"]
