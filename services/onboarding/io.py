"""Every file onboarding reads or writes. Owner: aryan.

Hit tables are read only through coach/hits.py load_table, so only one player's rows arrive and a reference
player's never do. A chooser on a real session may edit each hit's skeleton file, from the folder model/agent.py
finds for a table read from its hits.parquet. Reports are written only where --json points (by default a new
file under data/processed/frontier/onboarding/, which is git-ignored), and an existing file under data/processed
is never overwritten. Nothing here opens data/processed/trials/, and nothing writes inside data/raw/.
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
from model.agent import sessions_folder

REPORT_DIR = REPO_ROOT / "data" / "processed" / "frontier" / "onboarding"
FORBIDDEN = (REPO_ROOT / "data" / "raw", REPO_ROOT / "data" / "processed" / "trials", REPO_ROOT / "docs" / "showcase")
PROCESSED = REPO_ROOT / "data" / "processed"


class OnboardingIOError(ValueError):
    """A session can't be read, or a report can't be written where it was asked to go."""


def load_session(name: str, sessions_dir: Path | None = None) -> HitTable:
    """A processed session's hit table (MEASURED for a real one), read through coach.hits.load_table."""
    if not name or name != name.strip():
        raise OnboardingIOError(f"session name {name!r} is empty or has spaces around it")
    folder = PROCESSED_SESSIONS if sessions_dir is None else Path(sessions_dir)
    if not (folder / name / "hits.parquet").is_file():
        raise OnboardingIOError(f"no hits.parquet for session {name!r} in {folder}; build it with measure.build first")
    return load_table(name, sessions_dir=folder)


def skeleton_folder(table: HitTable) -> Path | None:
    """The folder holding the table's session folder (and its swings/ skeletons), for a real table."""
    return None if table.mock else sessions_folder(table)


def real_sessions(sessions_dir: Path | None = None) -> list[str]:
    """The processed sessions that hold a hits.parquet, oldest first (names start with the date)."""
    folder = PROCESSED_SESSIONS if sessions_dir is None else Path(sessions_dir)
    if not folder.is_dir():
        return []
    return sorted(p.name for p in folder.iterdir() if p.is_dir() and (p / "hits.parquet").is_file())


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


__all__ = ["OnboardingIOError", "REPORT_DIR", "default_report", "jsonable", "load_session", "real_sessions",
           "skeleton_folder", "write_json"]
