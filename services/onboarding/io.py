"""Every file onboarding reads or writes. Owner: aryan.

Hit tables are read only through coach/hits.py load_table, so only one player's rows arrive and a reference
player's never do. Only sessions whose name gives the role data or pilot (measure/session_name.py) are read: a
name is checked before anything inside its folder is looked at, so a blind trial's session (role trial) or a
folder named otherwise (a dry run keeps its own name) is never opened. On a real session the fix chooser
(model/fix.py search) may read each hit's skeleton file from the folder model/agent.py finds for a table read
from its hits.parquet; it changes a copy in memory and writes nothing. Reports are written only where --json
points (by default a new file under data/processed/frontier/onboarding/, which is git-ignored), and an existing
file under data/processed is never overwritten. Nothing here opens data/processed/trials/, and nothing writes
inside data/raw/.
"""

from __future__ import annotations

import json
import math
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from coach.hits import PROCESSED_SESSIONS, REPO_ROOT, HitTable, load_table
from measure.session_name import role_of
from model.agent import sessions_folder

REPORT_DIR = REPO_ROOT / "data" / "processed" / "frontier" / "onboarding"
FORBIDDEN = (REPO_ROOT / "data" / "raw", REPO_ROOT / "data" / "processed" / "trials", REPO_ROOT / "docs" / "showcase")
PROCESSED = REPO_ROOT / "data" / "processed"
READABLE_ROLES = ("data", "pilot")  # never "trial": the blind trials' sessions are not read, even to count them
COURT_ROLE = "data"  # the court test's default pair: the first two data sessions, oldest first


class OnboardingIOError(ValueError):
    """A session can't be read, or a report can't be written where it was asked to go."""


def check_readable(name: str) -> None:
    """Refuse a session name whose role is not data or pilot, before anything inside its folder is touched."""
    if not name or name != name.strip():
        raise OnboardingIOError(f"session name {name!r} is empty or has spaces around it")
    role = role_of(name)
    if role not in READABLE_ROLES:
        raise OnboardingIOError(f"session {name!r} has the role {role or 'none'}; onboarding reads only data or pilot "
                                "sessions (YYYY-MM-DD-data1, ...) and never a blind trial's session")


def load_session(name: str, sessions_dir: Path | None = None) -> HitTable:
    """A processed session's hit table (MEASURED for a real one), read through coach.hits.load_table."""
    check_readable(name)
    folder = PROCESSED_SESSIONS if sessions_dir is None else Path(sessions_dir)
    if not (folder / name / "hits.parquet").is_file():
        raise OnboardingIOError(f"no hits.parquet for session {name!r} in {folder}; build it with measure.build first")
    return load_table(name, sessions_dir=folder)


def skeleton_folder(table: HitTable) -> Path | None:
    """The folder holding the table's session folder (and its swings/ skeletons), for a real table."""
    return None if table.mock else sessions_folder(table)


def real_sessions(sessions_dir: Path | None = None, role: str = COURT_ROLE) -> list[str]:
    """The processed sessions with this role (data by default) that hold a hits.parquet, oldest first (names
    start with the date). Names are filtered by role first, so no other session's folder is looked inside."""
    if role not in READABLE_ROLES:
        raise OnboardingIOError(f"role {role!r} is never read; choose data or pilot")
    folder = PROCESSED_SESSIONS if sessions_dir is None else Path(sessions_dir)
    if not folder.is_dir():
        return []
    names = sorted(n for n in os.listdir(folder) if role_of(n) == role)
    return [n for n in names if (folder / n / "hits.parquet").is_file()]


def default_report(command: str, clock=None) -> Path:
    now = (clock or (lambda: datetime.now(timezone.utc)))()
    return REPORT_DIR / f"{command}-{now.strftime('%Y%m%dT%H%M%SZ')}.json"


def jsonable(x: Any) -> Any:
    """Plain JSON: numpy numbers become Python ones, and an infinite count becomes "never"."""
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, set, frozenset)):
        items = sorted(x) if isinstance(x, (set, frozenset)) else x
        return [jsonable(v) for v in items]
    if isinstance(x, np.ndarray):
        return [jsonable(v) for v in x.tolist()]
    if isinstance(x, (np.bool_, bool)):
        return bool(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating, float)):
        v = float(x)
        if math.isnan(v):
            return None
        if math.isinf(v):
            return "never" if v > 0 else "-never"
        return v
    if isinstance(x, Path):
        return str(x)
    return x


def write_json(path: Path, report: dict[str, Any]) -> Path:
    """Write a report atomically. Refuses data/raw, data/processed/trials, docs/showcase, and any existing file
    under data/processed."""
    path = Path(path).resolve()
    for bad in FORBIDDEN:
        if path == bad.resolve() or bad.resolve() in path.parents:
            raise OnboardingIOError(f"reports never go under {bad.relative_to(REPO_ROOT)}; pick another --json path")
    if PROCESSED.resolve() in path.parents and path.exists():
        raise OnboardingIOError(f"{path} already exists under data/processed and is never overwritten; "
                                "pick a new --json path or delete the old report yourself")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(jsonable(report), f, indent=1, ensure_ascii=False)
    os.replace(tmp, path)
    return path


__all__ = ["COURT_ROLE", "OnboardingIOError", "READABLE_ROLES", "REPORT_DIR", "check_readable", "default_report",
           "jsonable", "load_session", "real_sessions", "skeleton_folder", "write_json"]
