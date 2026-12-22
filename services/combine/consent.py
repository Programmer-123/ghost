"""Who may appear on a combine board: the ghost-consent-v1 record, checked the same way as the report's. Owner: aryan.

The record format and its tiers are the session report's (report/consent.py, docs/frontier/REPORT.md), copied
here because the combine imports no other Ghost package; tests/test_consent.py reads report/consent.py's text to
check the copies still match. A record holds a code, never a name, and lives beside the paper or kit copy of the
signed form, never in a session folder and never in git.

    board   a player is shown to scouts and coaches only when their record ticks show_others
            ("show my report or skeleton, without my name, to other people"); an owner code (P00) needs no record
    card    a player's own card needs the report tier, as a session report does

The board never holds a name or a contact. A scout who wants to reach a player asks Ghost, and the player decides.
"""

from __future__ import annotations

import json
import re
from datetime import date
from pathlib import Path
from typing import Any

SCHEMA = "ghost-consent-v1"
DEFAULT_OWNER = "P00"
TIERS = ("report", "keep_data", "improve_ghost", "show_others", "research", "commercial")
KEYS = {"schema", "player", "date", "tiers", "taken_by", "kit_version"}
BOARD_TIER = "show_others"
CARD_TIER = "report"
CODE = re.compile(r"P\d{2,3}")


class ConsentError(ValueError):
    """A consent record that does not hold, or a player shown without one."""


def validate(rec: Any, where: str) -> dict[str, Any]:
    """The record, checked: one object, the schema, a player code, a real date, known tiers, who took it."""
    if not isinstance(rec, dict):
        raise ConsentError(f"{where}: a consent record is one JSON object")
    extra = sorted(set(rec) - KEYS)
    if extra:
        raise ConsentError(f"{where}: unexpected field(s) {', '.join(extra)}; a consent record holds only "
                           f"{', '.join(sorted(KEYS))}, and never a name")
    if rec.get("schema") != SCHEMA:
        raise ConsentError(f"{where}: schema must be {SCHEMA!r}")
    if not isinstance(rec.get("player"), str) or not CODE.fullmatch(rec["player"]):
        raise ConsentError(f"{where}: player must be a code such as P07, never a name")
    d = rec.get("date")
    try:
        if not isinstance(d, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", d):
            raise ValueError
        date.fromisoformat(d)
    except ValueError as exc:
        raise ConsentError(f"{where}: date must be the real day consent was taken, YYYY-MM-DD") from exc
    tiers = rec.get("tiers")
    if not isinstance(tiers, list) or not all(isinstance(t, str) for t in tiers) or not tiers:
        raise ConsentError(f"{where}: tiers must list the boxes ticked ({', '.join(TIERS)})")
    unknown = [t for t in tiers if t not in TIERS]
    if unknown:
        raise ConsentError(f"{where}: unknown tier(s) {', '.join(unknown)}; known: {', '.join(TIERS)}")
    if not isinstance(rec.get("taken_by"), str) or not rec["taken_by"].strip():
        raise ConsentError(f"{where}: taken_by must say who took the consent")
    return rec


def read_folder(folder: str | Path | None) -> dict[str, dict[str, Any]]:
    """{player: their latest record} from every *.json in the folder (none when folder is None)."""
    if folder is None:
        return {}
    p = Path(folder).expanduser()
    if not p.is_dir():
        raise ConsentError(f"{p}: not a folder of consent records")
    out: dict[str, dict[str, Any]] = {}
    for f in sorted(p.glob("*.json")):
        try:
            rec = validate(json.loads(f.read_text(encoding="utf-8")), str(f))
        except (OSError, json.JSONDecodeError) as exc:
            raise ConsentError(f"{f}: cannot read the consent record ({exc})") from exc
        old = out.get(rec["player"])
        if old is None or rec["date"] >= old["date"]:
            out[rec["player"]] = rec
    return out


def allows(player: str, tier: str, records: dict[str, dict[str, Any]], owners: set[str]) -> tuple[bool, str]:
    """(allowed, why not) for showing this player at this tier."""
    if player in owners:
        return True, ""
    rec = records.get(player)
    if rec is None:
        return False, f"no consent record for {player}"
    if tier not in rec["tiers"]:
        return False, f"{player}'s consent record does not tick {tier}"
    return True, ""


__all__ = ["BOARD_TIER", "CARD_TIER", "CODE", "ConsentError", "DEFAULT_OWNER", "KEYS", "SCHEMA", "TIERS", "allows",
           "read_folder", "validate"]
