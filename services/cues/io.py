"""All file reading and writing of the cues package. Owner: aryan.

Reads: a session's hit table, only through coach.hits.load_table with the session named (never the newest or
the MOCK fixture by default), and a delivery log, one JSON object per line (log.Delivery). The default log of a
session is data/processed/sessions/<session>/cues.jsonl; no such file exists yet. Writes: one JSON report.

Never read: .env files, and anything under data/processed/trials (the blind trials' secret order), followed
through symlinks and with letter case ignored (aryan's Mac disk ignores it). A session whose name, or whose
folder's real name after symlinks, has the role "trial" is refused before anything is opened, and so is a session
whose folder or hits.parquet resolves into data/processed/trials. Never written: anything under data/raw or
data/processed/trials (after symlinks), anything under data/processed except this package's own folder
data/processed/frontier/cues, docs/showcase/results.json, a path whose file or folder is a symlink, and any file
that already exists anywhere (a report is never overwritten; the file is opened with "x")."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import yaml

import coach.hits as hits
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
    """(deliveries, lines in the file). A missing file gives ([], 0): no cue was logged. A broken file is an
    input error that says how many of its lines (cue rows) could be read: none."""
    full = refuse_trials(path)
    if not full.is_file():
        return [], 0
    try:
        lines = [ln for ln in full.read_text(encoding="utf-8").splitlines() if ln.strip()]
    except (OSError, UnicodeDecodeError) as exc:
        raise CuesError(f"no cue rows read: {path} can't be read as text ({exc})") from exc
    out: list[Delivery] = []
    m = len(lines)
    for i, line in enumerate(lines, start=1):
        try:
            obj = json.loads(line)
        except ValueError as exc:
            raise CuesError(f"0 of {m} cue rows could be read: {path} line {i} is not JSON ({exc})") from exc
        if not isinstance(obj, dict):
            raise CuesError(f"0 of {m} cue rows could be read: {path} line {i} must be a JSON object")
        try:
            out.append(delivery_from_dict(obj, f"{path} line {i}"))
        except CuesError as exc:
            raise CuesError(f"0 of {m} cue rows could be read: {exc}") from exc
    return out, m


def _refuse_trial_folder(folder: Path, name: str) -> None:
    """Refuse a session folder whose real name (after symlinks) has the role "trial"."""
    real = folder.name
    if role_of(real) == "trial" or "trial" in real.casefold():
        raise CuesError(f"session {name} is a symlink to {real}, a blind trial session, which this package never "
                        "reads")


def session_folder(name: str, sessions_dir: Path | None = None) -> Path:
    """A named session's folder, resolved: CuesError when its name or its real (symlink-resolved) place or name is
    a blind trial's, or when it does not exist. Nothing inside it is opened."""
    refuse_trial_session(name)
    root = Path(PROCESSED_SESSIONS if sessions_dir is None else sessions_dir)
    folder = refuse_trials(root / name)
    _refuse_trial_folder(folder, name)
    if not folder.is_dir():
        raise CuesError(f"no cue rows read: session {name} has no folder in {root}")
    return folder


def load_session(name: str, sessions_dir: Path | None = None) -> HitTable:
    """A real session's hit table by name, never another session's and never the MOCK fixture.

    Before any file is opened: the name, the session folder after symlinks (its place and its real name), its
    hits.parquet after symlinks and its session.yaml after symlinks are all checked against the blind trials, for
    the default sessions folder as well as a given one."""
    refuse_trial_session(name)
    root = Path(PROCESSED_SESSIONS if sessions_dir is None else sessions_dir)
    _refuse_trial_folder(refuse_trials(root / name), name)
    refuse_trials(root / name / "hits.parquet")
    refuse_trials(Path(hits.RAW_SESSIONS) / name)
    refuse_trials(Path(hits.RAW_SESSIONS) / name / "session.yaml")
    try:
        return load_table(str(name), sessions_dir=root)
    except (HitTableError, OSError, ValueError, KeyError, TypeError, yaml.YAMLError) as exc:
        raise CuesError(f"can't read session {name}: {type(exc).__name__}: {exc}. Build its hit table first "
                        "(python -m measure.build), and check its session.yaml") from exc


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


def _symlinked_folder(path: Path) -> Path | None:
    """The first symlink among the out folder and the folders below DATA on the way to it, as written."""
    parent = Path(os.path.abspath(path)).parent
    for anc in (parent, *parent.parents):
        if anc.is_symlink() and (anc == parent or _below(anc, Path(DATA))):
            return anc
    return None


def _below(path: Path, folder: Path) -> bool:
    """Is `path` strictly inside `folder`, both as written, letter case ignored?"""
    f = os.path.normcase(str(path)).casefold().rstrip(os.sep)
    d = os.path.normcase(str(Path(os.path.abspath(folder)))).casefold().rstrip(os.sep)
    return f.startswith(d + os.sep)


def write_json(path: Path, payload: dict[str, Any]) -> Path:
    """Write one new report where the module docstring allows; never over any existing file."""
    if payload.get("report_only") is not REPORT_ONLY:
        raise CuesError('every output of this package carries "report_only": true; this one does not')
    path = Path(path)
    full = path.resolve()
    if _inside(full, REPO_ROOT / "docs" / "showcase" / "results.json") or \
            _inside(Path(os.path.abspath(path)), REPO_ROOT / "docs" / "showcase" / "results.json"):
        raise CuesError("this package never writes docs/showcase/results.json: give another path")
    if path.is_symlink():
        raise CuesError(f"{path} is a symlink; this package writes only a new plain file: give another path")
    link = _symlinked_folder(path)
    if link is not None:
        raise CuesError(f"{link} is a symlinked folder; this package never writes through one: give another path")
    if _inside(full, TRIALS):
        raise CuesError(f"{path} is inside data/processed/trials, which this package never opens")
    if _inside(full, DATA / "raw"):
        raise CuesError(f"{path} is inside data/raw, where this package never writes")
    if _inside(full, DATA / "processed") and not _inside(full, DEFAULT_OUT):
        raise CuesError(f"{path} is under data/processed but outside data/processed/frontier/cues: give another path")
    if _exists_any_case(full) or full.exists():
        raise CuesError(f"{path} already exists; this package never overwrites a file: give a new name")
    full.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(plain(payload), indent=1, ensure_ascii=False) + "\n"
    try:
        with open(full, "x", encoding="utf-8") as fh:
            fh.write(text)
    except FileExistsError as exc:
        raise CuesError(f"{path} already exists; this package never overwrites a file: give a new name") from exc
    return path


__all__ = ["DEFAULT_OUT", "LOG_NAME", "TRIALS", "default_log", "load_session", "plain", "read_deliveries",
           "refuse_trial_session", "refuse_trials", "session_folder", "sessions_with_logs", "write_json"]
