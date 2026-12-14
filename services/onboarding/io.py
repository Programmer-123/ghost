"""Every file onboarding reads or writes. Owner: aryan.

Hit tables are read only through coach/hits.py load_table, so only one player's rows arrive and a reference
player's never do. Only sessions whose name gives the role data or pilot (measure/session_name.py) are read: a
name is checked before anything inside its folder is looked at, so a blind trial's session (role trial) or a
folder named otherwise (a dry run keeps its own name) is never opened. On a real session the fix chooser
(model/fix.py search) may read each hit's skeleton file from the folder model/agent.py finds for a table read
from its hits.parquet; it changes a copy in memory and writes nothing. Reports are written only where --json
points (by default a new file under data/processed/frontier/onboarding/, which is git-ignored), and an existing
file under data/processed is never overwritten. Nothing here opens data/processed/trials/, and nothing writes
inside data/raw/. The write guard compares case-folded resolved paths (aryan's Mac disk ignores case, so data/Raw
is data/raw there) and also checks each existing folder on the way by file identity, so a symlink, a case change
or a .. never gets a report into a forbidden folder.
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
        raise OnboardingIOError(f"{name!r} has the role {role or 'none'}; only data or pilot sessions are read, "
                                "never a trial's")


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


def _folded(p: Path) -> str:
    """A resolved path folded for comparing: a case-insensitive disk (macOS by default, Windows) treats data/Raw
    and data/raw as one folder, so the guard folds case on every system."""
    return os.path.normcase(str(Path(p).resolve())).casefold()


def _same_folder(a: Path, b: Path) -> bool:
    try:
        return os.path.samefile(a, b)
    except OSError:
        return False


def is_under(path: Path, folder: Path) -> bool:
    """Is path the folder or inside it? Compares case-folded resolved paths, then, for each part of the path that
    exists, its file identity against the folder's (os.path.samefile), which also sees a hard link or a mount."""
    p, f = _folded(path), _folded(folder)
    if p == f or p.startswith(f.rstrip(os.sep) + os.sep):
        return True
    if not Path(folder).exists():
        return False
    resolved = Path(path).resolve()
    return any(_same_folder(a, folder) for a in (resolved, *resolved.parents) if a.exists())


def _exists_folded(path: Path, root: Path) -> bool:
    """Does a file at path exist, matching each part below root with case folded (as a case-insensitive disk
    would)? path must be under root (is_under)."""
    if Path(path).exists():
        return True
    p, r = _folded(path), _folded(root).rstrip(os.sep)
    if not p.startswith(r + os.sep):
        return False  # under root only by file identity: Path.exists above already asked the disk itself
    rel = p[len(r) + 1:]
    here = Path(root).resolve()
    for part in [x for x in rel.split(os.sep) if x]:
        if not here.is_dir():
            return False
        match = [n for n in os.listdir(here) if n.casefold() == part]
        if not match:
            return False
        here = here / match[0]
    return here.exists()


def _shown(folder: Path) -> str:
    try:
        return str(Path(folder).relative_to(REPO_ROOT))
    except ValueError:
        return str(folder)


def write_json(path: Path, report: dict[str, Any]) -> Path:
    """Write a report atomically. Refuses data/raw, data/processed/trials, docs/showcase (in any letter case,
    through a symlink or a ..), and any existing file under data/processed."""
    path = Path(path).resolve()
    for bad in FORBIDDEN:
        if is_under(path, bad):
            raise OnboardingIOError(f"reports never go under {_shown(bad)}; pick another --json path")
    if is_under(path, PROCESSED) and _exists_folded(path, PROCESSED):
        raise OnboardingIOError(f"{path} already exists under data/processed and is never overwritten; "
                                "pick a new --json path or delete the old report yourself")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(jsonable(report), f, indent=1, ensure_ascii=False)
    os.replace(tmp, path)
    return path


__all__ = ["COURT_ROLE", "OnboardingIOError", "READABLE_ROLES", "REPORT_DIR", "check_readable", "default_report",
           "is_under", "jsonable", "load_session", "real_sessions", "skeleton_folder", "write_json"]
