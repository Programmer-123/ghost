"""coach-tweak-v1: one coach's before-and-after pair, with consent. See docs/strokebank/COACH_ASK.md.

    python -m strokebank.coachtweak check <record.json> [...]

A record holds codes, never names: any key outside KEYS is refused, so a name or an email
can't be stored by mistake. commercial_ok is true only when the coach AND the player ticked
"commercial" and the player is not under 18.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

SCHEMA = "coach-tweak-v1"
KEYS = {"schema", "coach", "player", "sport", "stroke", "player_level", "before_clip", "after_clip",
        "tweak", "cue", "minutes_between", "coach_verdict", "measured_result", "player_under_18",
        "coach_tiers", "player_tiers"}
REQUIRED = KEYS - {"cue", "measured_result", "minutes_between"}
TIERS = {"improve_ghost", "research", "commercial", "keep_data"}
USE_TIERS = {"improve_ghost", "research"}
VERDICTS = {"better", "same", "worse", "mixed"}
LEVELS = {"beginner", "recreational", "intermediate", "expert", "elite"}
CODE = {"coach": re.compile(r"^C\d{2,3}$"), "player": re.compile(r"^P\d{2,3}$")}


class TweakError(ValueError):
    pass


def check(rec: dict) -> dict:
    """Validate one record. Returns {"usable": bool, "commercial_ok": bool}."""
    if not isinstance(rec, dict):
        raise TweakError("record must be a JSON object")
    extra = set(rec) - KEYS
    if extra:
        raise TweakError(f"unknown keys {sorted(extra)} (names and contact details never go here)")
    missing = REQUIRED - set(rec)
    if missing:
        raise TweakError(f"missing {sorted(missing)}")
    if rec["schema"] != SCHEMA:
        raise TweakError(f"schema must be {SCHEMA}")
    for k, rx in CODE.items():
        if not isinstance(rec[k], str) or not rx.match(rec[k]):
            raise TweakError(f"{k} must be a code like {'C01' if k == 'coach' else 'P12'}, not a name")
    for k in ("before_clip", "after_clip"):
        if not isinstance(rec[k], str) or not rec[k].startswith(f"{rec['coach']}-{rec['player']}-"):
            raise TweakError(f"{k} must start with '{rec['coach']}-{rec['player']}-' so no name is in it")
    if rec["before_clip"] == rec["after_clip"]:
        raise TweakError("before and after must be different clips")
    if rec["coach_verdict"] not in VERDICTS:
        raise TweakError(f"coach_verdict must be one of {sorted(VERDICTS)}")
    if rec["player_level"] not in LEVELS:
        raise TweakError(f"player_level must be one of {sorted(LEVELS)}")
    if not isinstance(rec["tweak"], str) or not rec["tweak"].strip():
        raise TweakError("tweak must say, in the coach's words, what the player was asked to change")
    if not isinstance(rec["player_under_18"], bool):
        raise TweakError("player_under_18 must be true or false")
    mb = rec.get("minutes_between")
    if mb is not None and (not isinstance(mb, (int, float)) or mb < 0):
        raise TweakError("minutes_between must be a number of minutes, 0 or more")
    tiers = {}
    for k in ("coach_tiers", "player_tiers"):
        t = rec[k]
        if not isinstance(t, list) or not set(t) <= TIERS:
            raise TweakError(f"{k} must be a list from {sorted(TIERS)}")
        tiers[k] = set(t)
    usable = bool(tiers["coach_tiers"] & USE_TIERS and tiers["player_tiers"] & USE_TIERS)
    commercial = bool(usable and "commercial" in tiers["coach_tiers"] and "commercial" in tiers["player_tiers"]
                      and not rec["player_under_18"])
    return {"usable": usable, "commercial_ok": commercial}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m strokebank.coachtweak")
    ap.add_argument("step", choices=("check",))
    ap.add_argument("files", type=Path, nargs="+")
    a = ap.parse_args(argv)
    bad = 0
    for f in a.files:
        try:
            r = check(json.loads(f.read_text()))
            print(f"{f}: ok, usable={r['usable']}, commercial_ok={r['commercial_ok']}")
        except (TweakError, json.JSONDecodeError, OSError) as exc:
            bad += 1
            print(f"{f}: {exc}", file=sys.stderr)
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
