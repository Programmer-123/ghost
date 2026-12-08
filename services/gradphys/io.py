"""All file reading and writing of the gradphys package. Owner: aryan.

Reads: swing files (JSON, through mechanics.io.read_swing), a session's hit table (through coach.hits.load_table)
and its per-hit swing files (measure.hit_files.swing_path), and a stored learned model (model.store.load).
Writes: one JSON report, only where write_json allows.

Never read here: .env files, and anything under data/processed/trials (the blind trials' secret order). Sessions
are listed by name from data/processed/sessions only, and a session whose name has the role "trial" is refused
before anything is opened.

write_json refuses, after resolving every symlink (the final file's own included) and ignoring letter case
(aryan's Mac disk ignores it): anything under data/raw or data/processed/trials, docs/showcase/results.json,
and anything else under data/processed except this package's own folder data/processed/frontier/gradphys. It
never replaces a file: it creates the file with O_CREAT | O_EXCL, so an existing file (or a symlink planted
where the file would go) makes it fail.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from gradphys.errors import InputFileError, WriteRefused

REPO = Path(__file__).resolve().parents[2]
DEFAULT_OUT = REPO / "data" / "processed" / "frontier" / "gradphys"  # git-ignored; the only default place written
SESSIONS = REPO / "data" / "processed" / "sessions"
COMMITTED_SWINGS = ("public/swings/swing_fh_over_rotation.json", "public/swings/swing_2116_bh_stereo.json",
                    "data/samples/swing_sample.json")
REPORT_ONLY = "report_only"


def read_swing(path: str | Path) -> dict[str, Any]:
    """A swing file as a dict, checked by mechanics.io.read_swing (33 joints a frame)."""
    from mechanics.errors import MechanicsError
    from mechanics.io import read_swing as _read

    p = Path(path)
    if _inside(p.resolve(), REPO / "data" / "processed" / "trials"):
        raise InputFileError(f"{p} is under data/processed/trials, which this package never opens")
    try:
        return _read(p)
    except MechanicsError as exc:
        raise InputFileError(str(exc)) from exc
    except OSError as exc:
        raise InputFileError(f"can't read {p}: {exc}") from exc


def session_names(sessions_dir: Path | None = None) -> list[str]:
    """Data sessions with a hit table: names only, nothing opened. A trial session is never listed."""
    from measure.session_name import role_of

    root = SESSIONS if sessions_dir is None else Path(sessions_dir)
    if not root.is_dir():
        return []
    return sorted(p.name for p in root.iterdir() if role_of(p.name) == "data" and (p / "hits.parquet").is_file())


def check_session_names(names: list[str]) -> None:
    """InputFileError unless every name is a data session's name (role "data"). Nothing is opened."""
    from measure.session_name import role_of

    bad = [n for n in names if not n or role_of(str(n)) != "data"]
    if bad:
        raise InputFileError(f"{', '.join(map(repr, bad))} is not a data session's name (YYYY-MM-DD-data...): this "
                             "report only reads the data days' sessions, never a trial")


def load_session(name: str, sessions_dir: Path | None = None):
    """(hit table, usable rows) of one data session. Refuses a trial session by its name, before opening it."""
    from coach.hits import HitTableError, load_table
    from measure.session_name import role_of
    from model.data import ModelDataError, dataset

    if not name or role_of(str(name)) != "data":
        raise InputFileError(f"{name!r} is not a data session's name (YYYY-MM-DD-data...): this report only reads "
                             "the data days' sessions, never a trial")
    try:
        table = load_table(str(name), sessions_dir=sessions_dir)
    except (HitTableError, OSError, ValueError) as exc:
        raise InputFileError(f"can't read session {name}: {exc}. Build its hit table first (python -m measure.build)") \
            from exc
    try:
        rows = dataset(table, min_rows=0).rows
    except ModelDataError:
        rows = []
    return table, rows


def hit_swing(session: str, hit_id: str, sessions_dir: Path | None = None) -> dict[str, Any] | None:
    """The swing file the measuring step wrote for one hit, or None when there is none or it can't be read."""
    from measure.hit_files import HitFileError, swing_path

    try:
        path = swing_path(str(session), str(hit_id), SESSIONS if sessions_dir is None else Path(sessions_dir))
    except HitFileError:
        return None
    if not path.is_file():
        return None
    try:
        return read_swing(path)
    except InputFileError:
        return None


def stored_model(player: str, models_dir: Path | None = None):
    """The player's stored learned model, or None (no model, or a file that can't be read)."""
    from model.store import ModelStoreError, load

    try:
        return load(player, models_dir)
    except ModelStoreError:
        return None


def plain(obj: Any) -> Any:
    """The same data with numpy types turned into plain ones and NaN into null."""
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


def _fold(p: Path | str) -> str:
    return os.path.normcase(str(p)).casefold().rstrip(os.sep)


def _inside(full: Path, folder: Path) -> bool:
    """Is `full` (already resolved) the folder or inside it? The folder is checked as written and resolved,
    without regard to case."""
    f = _fold(full)
    for d in {folder, folder.resolve()}:
        d_ = _fold(d)
        if f == d_ or f.startswith(d_ + os.sep):
            return True
    return False


def check_path(path: str | Path, repo: Path = REPO) -> Path:
    """The resolved path a report may be written to, or WriteRefused with the reason."""
    full = Path(path).expanduser().resolve()  # resolves every symlink on the way, the final file's own included
    data = repo / "data"
    if _inside(full, data / "raw") or _inside(full, data / "processed" / "trials"):
        raise WriteRefused(f"{path} is inside data/raw or data/processed/trials, where this package never writes")
    if _inside(full, repo / "docs" / "showcase" / "results.json"):
        raise WriteRefused("this package never writes docs/showcase/results.json: give another path")
    if _inside(full, data / "processed") and not _inside(full, data / "processed" / "frontier" / "gradphys"):
        raise WriteRefused(f"{path} is under data/processed but outside data/processed/frontier/gradphys: give a path "
                           "there or outside data/processed")
    return full


def write_json(path: str | Path, payload: dict[str, Any], repo: Path = REPO) -> Path:
    """Write one report as a new file. Refused: see the module docstring. Never replaces a file."""
    if payload.get(REPORT_ONLY) is not True:
        raise WriteRefused('every output of this package carries "report_only": true; this one does not')
    full = check_path(path, repo)
    full.parent.mkdir(parents=True, exist_ok=True)
    full = check_path(full, repo)  # again, now the folders exist: a symlinked folder is resolved too
    try:
        fd = os.open(full, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    except FileExistsError as exc:
        raise WriteRefused(f"{full} already exists: this package never replaces a file, give a new path") from exc
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(json.dumps(plain(payload), indent=1, ensure_ascii=False) + "\n")
    return full


def default_json(mode: str, stamp: str) -> Path:
    """A new file name under the package's own folder, e.g. data/processed/frontier/gradphys/synthetic-<stamp>.json."""
    return DEFAULT_OUT / f"{mode}-{stamp}.json"


__all__ = ["COMMITTED_SWINGS", "DEFAULT_OUT", "REPO", "REPORT_ONLY", "SESSIONS", "check_path", "check_session_names",
           "default_json",
           "hit_swing", "load_session", "plain", "read_swing", "session_names", "stored_model", "write_json"]
