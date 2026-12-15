"""The consent gate: a report about anyone but the owner needs a consent record. Owner: aryan.

A consent record is a small JSON file, one per player and session, kept beside aryan's paper or kit copy of the
signed form (never in a session folder, never committed). It holds a code, never a name:

    {"schema": "ghost-consent-v1", "player": "P07", "date": "2026-12-20",
     "tiers": ["report"], "taken_by": "aryan"}

- player: the code on the report (P followed by two or three digits); it must be the --player given.
- date: the day consent was taken, YYYY-MM-DD.
- tiers: the boxes the player ticked, from TIERS; "report" must be one of them.
- taken_by: who took the consent (the person running Ghost, not the player).
- optional: kit_version (which version of the startup consent kit's form was used).

Any other key is refused, so a name, an email or a phone number can't be stored here by mistake. The code-to-name
list lives on paper or where the startup consent and privacy kit says, never in this repository.
"""

from __future__ import annotations

import json
import re
from datetime import date
from pathlib import Path
from typing import Any

SCHEMA = "ghost-consent-v1"
DEFAULT_OWNER = "P00"
# The boxes a player can tick. "report" is needed to make a report at all.
TIERS = {
    "report": "make a Ghost session report from the filmed session and send it to me",
    "keep_data": "keep my session's data after the report is sent",
    "improve_ghost": "use my anonymised numbers to improve Ghost",
    "show_others": "show my report or skeleton, without my name, to other people",
    # The startup consent kit's tiers 2 and 3 (research use and publication; commercial reuse, including sharing
    # with companies that teach robots). Not needed for a report; recorded so the data's later use can be checked.
    "research": "use my anonymised data for research and publish results",
    "commercial": "let Ghost reuse or license my anonymised data commercially, including to robotics companies",
}
REQUIRED_TIER = "report"
KEYS = {"schema", "player", "date", "tiers", "taken_by", "kit_version"}
KIT = ("the startup consent and privacy kit (docs/frontier/TEACHLOOP.md, 'Consent and ethics'; "
       "record format in docs/frontier/REPORT.md)")


class ConsentError(ValueError):
    """No consent record for a player who needs one, or a record that does not hold."""


def read(path: str | Path) -> dict[str, Any]:
    p = Path(path).expanduser()
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ConsentError(f"{p}: cannot read the consent record ({exc.strerror or exc})") from exc
    except json.JSONDecodeError as exc:
        raise ConsentError(f"{p}: the consent record is not valid JSON ({exc.msg}, line {exc.lineno})") from exc
    if not isinstance(data, dict):
        raise ConsentError(f"{p}: the consent record must be one JSON object")
    return data


def validate(rec: dict[str, Any], player: str, where: str = "consent record") -> dict[str, Any]:
    """The record, checked: right schema, this player's code, a real date, known tiers including report."""
    extra = sorted(set(rec) - KEYS)
    if extra:
        raise ConsentError(f"{where}: unexpected field(s) {', '.join(extra)}; a consent record holds only "
                           f"{', '.join(sorted(KEYS))}, and never a name")
    if rec.get("schema") != SCHEMA:
        raise ConsentError(f"{where}: schema must be {SCHEMA!r}")
    if rec.get("player") != player:
        raise ConsentError(f"{where}: it is for {rec.get('player')!r}, not {player!r}")
    d = rec.get("date")
    if not isinstance(d, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", d):
        raise ConsentError(f"{where}: date must be the day consent was taken, YYYY-MM-DD")
    try:
        date.fromisoformat(d)
    except ValueError as exc:
        raise ConsentError(f"{where}: {d!r} is not a real date") from exc
    tiers = rec.get("tiers")
    if not isinstance(tiers, list) or not all(isinstance(t, str) for t in tiers):
        raise ConsentError(f"{where}: tiers must be a list of the boxes ticked ({', '.join(TIERS)})")
    unknown = [t for t in tiers if t not in TIERS]
    if unknown:
        raise ConsentError(f"{where}: unknown tier(s) {', '.join(unknown)}; known: {', '.join(TIERS)}")
    if REQUIRED_TIER not in tiers:
        raise ConsentError(f"{where}: the player did not tick {REQUIRED_TIER!r} ({TIERS[REQUIRED_TIER]}), "
                           "so no report can be made")
    by = rec.get("taken_by")
    if not isinstance(by, str) or not by.strip():
        raise ConsentError(f"{where}: taken_by must say who took the consent")
    return rec


def check_for(player: str, owners: set[str], path: str | None) -> dict[str, Any] | None:
    """None for an owner code with no record; the checked record otherwise; ConsentError when one is needed."""
    if path is None:
        if player in owners:
            return None
        raise ConsentError(f"{player} is not an owner code ({', '.join(sorted(owners))}), so the report needs a "
                           f"consent record: take consent with {KIT}, write the record, and pass --consent <file>.")
    return validate(read(path), player, str(path))


def summary(rec: dict[str, Any], path: str) -> dict[str, Any]:
    """What report.json keeps of the record: the record itself (it holds no name) and where it was."""
    return {k: rec[k] for k in sorted(KEYS) if k in rec} | {"file": str(path)}
