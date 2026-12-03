"""The session name rule: a session folder's name is its date, then its role. Owner: aryan.

aryan's decision 5 (3 Dec 2026). The form is YYYY-MM-DD-<role>:

- the date is a real calendar date (2026-02-30 is refused);
- the role is one of ROLES: pilot (the court pilot), data (a data session) or trial (the blind trials);
- the role may be followed by up to two digits (data1, data2), then by one short lowercase suffix after a
  hyphen: a letter, then up to 11 more lowercase letters or digits (pilot-home, data1-am).

The exact pattern, matched against the whole name:

    (?P<date>[0-9]{4}-[0-9]{2}-[0-9]{2})-(?P<role>pilot|data|trial)(?P<rest>[0-9]{0,2}(?:-[a-z][a-z0-9]{0,11})?)

Good: 2026-12-03-pilot, 2026-12-05-data1, 2026-12-06-data2, 2026-12-09-trial, 2026-12-03-pilot-home.
Refused: 2026-12-05-sat (no role), 2026-12-05-Data1 (capitals), 2026-12-31-data123 (three digits),
2026-12-09-dryrun-trial (the role comes straight after the date), 2026-13-05-data1 (no 13th month).
A suffix starts with a letter, so a hit id (2026-12-03-pilot-001) is never a session name.

Who checks it:

- the capture route (pipeline/capture_route.py pick_session) refuses a named session that breaks the
  rule, and picks the newest session by itself only among well-named folders;
- every step that makes a new session folder or its session.yaml refuses a bad name with the fix
  (measure/pilot.py ask, scripts/rehearsal_report.py --init);
- scripts/blind_trial.py's real runs need the role trial (dry runs keep their own names);
- measure.build still measures an older folder named otherwise (aryan's rehearsals), and says so in its
  printed summary and in summary.json's `warnings`.

    parse(name)          SessionName(name, date, role, rest), or SessionNameError with the fix
    parse(name, role=)   the same, and the role must be that one
    role_of(name)        the role, or None when the name breaks the rule
    warning(name)        None for a good name, else one line saying what is wrong and the fix
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date

ROLES = ("pilot", "data", "trial")
NAME_RE = re.compile(r"(?P<date>[0-9]{4}-[0-9]{2}-[0-9]{2})-(?P<role>pilot|data|trial)"
                     r"(?P<rest>[0-9]{0,2}(?:-[a-z][a-z0-9]{0,11})?)")
_DATE_RE = re.compile(r"([0-9]{4}-[0-9]{2}-[0-9]{2})(-.*)?", re.DOTALL)  # only to say what is wrong
EXAMPLE_DATE = "2026-12-05"  # the data session, for a fix when the name's own date can't be used
EXAMPLES = {"pilot": "pilot", "data": "data1", "trial": "trial"}


class SessionNameError(ValueError):
    """A session name that breaks the rule. `why` says what is wrong, `fix` what to name it instead."""

    def __init__(self, name: str, why: str, example: str, roles: str = "pilot, data or trial"):
        self.name, self.why, self.example = name, why, example
        self.fix = f"name it {example}: the date, then {roles}"
        super().__init__(f"the session name {name!r} {why}. {self.fix[0].upper()}{self.fix[1:]}")


@dataclass(frozen=True)
class SessionName:
    name: str
    date: date
    role: str
    rest: str  # what follows the role: digits and/or -suffix, often ""


def _real_date(text: str) -> date | None:
    try:
        return date.fromisoformat(text)
    except ValueError:
        return None


def _refuse(name: str, why: str, day: str, tail: str, role: str | None) -> SessionNameError:
    """The error, with a fix built from the name's own date (when real) and the role it seems to mean."""
    guess = role or next((r for r in ROLES if r in tail.lower()), "data")
    example = f"{day if _real_date(day) else EXAMPLE_DATE}-{EXAMPLES[guess]}"
    return SessionNameError(name, why, example, role or "pilot, data or trial")


def parse(name: str, *, role: str | None = None) -> SessionName:
    """The name's date, role and rest, or SessionNameError with a plain fix. With role=, that role only."""
    if role is not None and role not in ROLES:
        raise ValueError(f"role must be one of {', '.join(ROLES)}, not {role!r}")
    name = name if isinstance(name, str) else str(name)
    m = NAME_RE.fullmatch(name)
    if m is None:
        if not name.strip():
            raise _refuse(name, "is empty", EXAMPLE_DATE, "", role)
        start = _DATE_RE.fullmatch(name)
        if start is None:
            raise _refuse(name, "doesn't start with the date (YYYY-MM-DD, then a hyphen)", EXAMPLE_DATE, name, role)
        day, tail = start[1], (start[2] or "-")[1:]
        if _real_date(day) is None:
            raise _refuse(name, f"starts with {day}, which is not a real date", day, tail, role)
        if not tail.startswith(ROLES):
            raise _refuse(name, "needs pilot, data or trial, in small letters, straight after the date",
                          day, tail, role)
        raise _refuse(name, "has more than the role allows after it: up to two digits, then one short lowercase "
                      "suffix after a hyphen (data2, pilot-home)", day, tail, role)
    day = _real_date(m["date"])
    if day is None:
        raise _refuse(name, f"starts with {m['date']}, which is not a real date", m["date"], m["role"], role)
    if role is not None and m["role"] != role:
        raise _refuse(name, f"is a {m['role']} session, and this needs a {role} session", m["date"], role, role)
    return SessionName(name=name, date=day, role=m["role"], rest=m["rest"])


def role_of(name: str) -> str | None:
    """The name's role (pilot, data or trial), or None when the name breaks the rule."""
    try:
        return parse(name).role
    except SessionNameError:
        return None


def warning(name: str) -> str | None:
    """None for a good name; for an older one, what is wrong and what new sessions are called (measure.build)."""
    try:
        parse(name)
    except SessionNameError as exc:
        return (f"the session name {name!r} {exc.why}: it is still measured, but a new session is named like "
                f"{exc.example} (the date, then pilot, data or trial; measure/session_name.py)")
    return None


__all__ = ["NAME_RE", "ROLES", "SessionName", "SessionNameError", "parse", "role_of", "warning"]
