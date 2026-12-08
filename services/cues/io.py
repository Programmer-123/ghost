"""All file reading and writing of the cues package. Owner: aryan.

Reads: a session's hit table, only through coach.hits.load_table with the session named (never the newest or
the MOCK fixture by default), and a delivery log, one JSON object per line (log.Delivery). The default log of a
session is data/processed/sessions/<session>/cues.jsonl; no such file exists yet. Writes: one JSON report.

Never read: .env files, and anything under data/processed/trials (the blind trials' secret order), followed
through symlinks and with letter case ignored (aryan's Mac disk ignores it). A session whose name has the role
"trial" is refused before anything is opened. Never written: anything under data/raw, anything under
data/processed except this package's own folder data/processed/frontier/cues, docs/showcase/results.json, and
an existing file in that folder (a report is never overwritten).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from coach.hits import PROCESSED_SESSIONS, REPO_ROOT, HitTable, HitTableError, load_table
from measure.session_name import role_of

from cues.core import REPORT_ONLY, CuesError
from cues.log import Delivery, delivery_from_dict

DATA = REPO_ROOT / "data"
DEFAULT_OUT = DATA / "processed" / "frontier" / "cues"  # git-ignored; the only place under data/ ever written
TRIALS = DATA / "processed" / "trials"
LOG_NAME = "cues.jsonl"


def _inside(full: Path, folder: Path) -> bool:
    """Is `full` (already resolved) the folder or inside it? The folder is checked as written and resolved (a
    symlinked folder is caught), with letter case ignored (data/Raw is data/raw on a Mac)."""
    f = os.path.normcase(str(full)).casefold().rstrip(os.sep)
    for d in {Path(folder), Path(folder).resolve()}:
        d_ = os.path.normcase(str(d)).casefold().rstrip(os.sep)
        if f == d_ or f.startswith(d_ + os.sep):
            return True
    return False


def refuse_trials(path: Path) -> Path:
    """The path resolved, or CuesError when it is in data/processed/trials or is a .env file."""
    full = Path(path).resolve()
    if _inside(full, TRIALS):
        raise CuesError(f"{path} is inside data/processed/trials, which this package never opens")
    if full.name.casefold().startswith(".env"):
        raise CuesError(f"{path} is an env file, which this package never reads")
    return full


def refuse_trial_session(name: str) -> str:
    if not name or not str(name).strip():
        raise CuesError("name the session, for example 2026-12-08-data1")
    if role_of(str(name)) == "trial" or "trial" in str(name).casefold():
        raise CuesError(f"{name} is a blind trial session: its conditions are secret and this report never reads it")
    return str(name)


def default_log(session: str, sessions_dir: Path | None = None) -> Path:
    root = PROCESSED_SESSIONS if sessions_dir is None else Path(sessions_dir)
    return root / refuse_trial_session(session) / LOG_NAME


def sessions_with_logs(sessions_dir: Path | None = None) -> list[str]:
    """Every data session (role "data" in its name) whose folder has a cue log: names only, nothing is opened.
    A trial session's name has the role "trial" and is never listed."""
    root = PROCESSED_SESSIONS if sessions_dir is None else Path(sessions_dir)
    refuse_trials(root)
    if not root.is_dir():
        return []
    return sorted(q.name for q in root.iterdir() if role_of(q.name) == "data" and (q / LOG_NAME).is_file())


def read_deliveries(path: Path) -> tuple[list[Delivery], int]:
    """(deliveries, lines in the file). A missing file gives ([], 0): no cue was logged."""
    full = refuse_trials(path)
    if not full.is_file():
        return [], 0
    out: list[Delivery] = []
    lines = [ln for ln in full.read_text(encoding="utf-8").splitlines() if ln.strip()]
    for i, line in enumerate(lines, start=1):
        try:
            obj = json.loads(line)
        except ValueError as exc:
            raise CuesError(f"{path} line {i} is not JSON ({exc})") from exc
        if not isinstance(obj, dict):
            raise CuesError(f"{path} line {i} must be a JSON object")
        out.append(delivery_from_dict(obj, f"{path} line {i}"))
    return out, len(lines)


def load_session(name: str, sessions_dir: Path | None = None) -> HitTable:
    """A real session's hit table by name, never another session's and never the MOCK fixture."""
    refuse_trial_session(name)
    if sessions_dir is not None:
        refuse_trials(Path(sessions_dir) / name)
    try:
        return load_table(str(name), sessions_dir=sessions_dir)
    except (HitTableError, OSError, ValueError) as exc:
        raise CuesError(f"can't read session {name}: {exc}. Build its hit table first (python -m measure.build)") \
            from exc


def plain(obj: Any) -> Any:
    """The same data with numpy types made plain and NaN made null."""
    if isinstance(obj, dict):
        return {str(k): plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [plain(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return plain(obj.tolist())
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        return float(obj) if np.isfinite(obj) else None
    return obj


def _exists_any_case(full: Path) -> bool:
    """Does `full` (resolved) exist, matching every name below DATA without regard to case? On a Mac disk
    data/processed/frontier/CUES/v.json is the same file as .../cues/v.json, so it counts as existing here too."""
    if full.exists():
        return True
    root = Path(DATA).resolve()
    try:
        parts = full.relative_to(root).parts
    except ValueError:
        return False
    here = root
    for name in parts:
        if not here.is_dir():
            return False
        match = next((c for c in here.iterdir() if c.name.casefold() == name.casefold()), None)
        if match is None:
            return False
        here = match
    return True


def write_json(path: Path, payload: dict[str, Any]) -> Path:
    """Write one report where the module docstring allows, never over an existing file under data/."""
    if payload.get("report_only") is not REPORT_ONLY:
        raise CuesError('every output of this package carries "report_only": true; this one does not')
    path = Path(path)
    full = path.resolve()
    if _inside(full, REPO_ROOT / "docs" / "showcase" / "results.json"):
        raise CuesError("this package never writes docs/showcase/results.json: give another path")
    if _inside(full, DATA / "raw"):
        raise CuesError(f"{path} is inside data/raw, where this package never writes")
    if _inside(full, DATA / "processed") and not _inside(full, DEFAULT_OUT):
        raise CuesError(f"{path} is under data/processed but outside data/processed/frontier/cues: give another path")
    if _inside(full, DATA) and _exists_any_case(full):
        raise CuesError(f"{path} already exists; this package never overwrites a file under data/: give a new name")
    full.parent.mkdir(parents=True, exist_ok=True)
    full.write_text(json.dumps(plain(payload), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


__all__ = ["DEFAULT_OUT", "LOG_NAME", "TRIALS", "default_log", "load_session", "plain", "read_deliveries",
           "refuse_trial_session", "refuse_trials", "sessions_with_logs", "write_json"]
