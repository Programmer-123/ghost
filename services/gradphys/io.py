"""All file reading and writing of the gradphys package. Owner: aryan.

Reads: swing files (JSON, through mechanics.io.read_swing), a session's hit table (through coach.hits.load_table)
and its per-hit swing files (measure.hit_files.swing_path), and a stored learned model (model.store.load).
Writes: one JSON report, only where write_json allows.

Never read here: .env files, and anything under data/processed/trials (the blind trials' secret order). Sessions
are listed by name from data/processed/sessions only, and a session whose name has the role "trial" is refused
before anything is opened. Since the review, every session folder and every file under it is resolved first
(symlinks followed): the real folder must sit directly in the real sessions folder, have the role "data" itself
and lie under no folder named trials (letter case ignored), and each file must resolve inside that real folder.
Anything else is refused, or left out of the listing, before a byte is read.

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
    if _inside(p.resolve(), REPO / "data" / "processed" / "trials") or _under_trials(p.resolve()):
        raise InputFileError(f"{p} is under data/processed/trials, which this package never opens")
    try:
        return _read(p)
    except MechanicsError as exc:
        raise InputFileError(str(exc)) from exc
    except OSError as exc:
        raise InputFileError(f"can't read {p}: {exc}") from exc
    except (TypeError, ValueError, KeyError, IndexError) as exc:  # a damaged file (a null joint, a short frame)
        raise InputFileError(f"{p} is not a usable swing file ({type(exc).__name__}: {exc})") from exc


def _under_trials(full: Path) -> bool:
    """Does the resolved path lie under any folder named trials, in any letter case?"""
    return any(part.casefold() == "trials" for part in full.parts[:-1])


def _sessions_root(sessions_dir: Path | None) -> Path:
    return SESSIONS if sessions_dir is None else Path(sessions_dir)


def session_folder(name: str, sessions_dir: Path | None = None) -> Path:
    """The resolved folder of one data session, or InputFileError. Nothing inside it is opened. The name must
    have the role "data"; the folder, after every symlink is followed, must sit directly in the resolved sessions
    folder, have the role "data" itself, and lie under no trials folder (letter case ignored)."""
    from measure.session_name import role_of

    if not name or role_of(str(name)) != "data":
        raise InputFileError(f"{name!r} is not a data session's name (YYYY-MM-DD-data...): this report only reads "
                             "the data days' sessions, never a trial")
    root = _sessions_root(sessions_dir).resolve()
    full = (root / str(name)).resolve()
    if (_fold(full.parent) != _fold(root) or role_of(full.name) != "data" or _under_trials(full)
            or _inside(full, REPO / "data" / "processed" / "trials")):
        raise InputFileError(f"session {name!r} resolves to {full}, which is not a data session folder directly "
                             f"in {root}: refused before anything is opened (a symlink to a trial is never read)")
    return full


def session_file(folder: Path, *parts: str) -> Path:
    """A file under a resolved session folder (from session_folder), resolved; InputFileError unless it stays
    inside that folder and under no trials folder. Nothing is opened."""
    full = Path(folder, *parts).resolve()
    if not _inside(full, folder) or _fold(full) == _fold(folder) or _under_trials(full):
        raise InputFileError(f"{Path(folder, *parts)} resolves to {full}, outside its session folder: refused before "
                             "anything is opened")
    return full


def session_names(sessions_dir: Path | None = None) -> list[str]:
    """Data sessions with a hit table: names only, nothing opened. A trial session is never listed."""
    from measure.session_name import role_of

    root = _sessions_root(sessions_dir)
    if not root.is_dir():
        return []
    names = []
    for p in root.iterdir():
        if role_of(p.name) != "data":
            continue
        try:
            folder = session_folder(p.name, root)
            if session_file(folder, "hits.parquet").is_file():
                names.append(p.name)
        except InputFileError:
            continue  # a link out of the sessions folder, or to a trial: never listed
    return sorted(names)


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
    from model.data import ModelDataError, dataset

    folder = session_folder(name, sessions_dir)  # resolved and checked; refuses before anything is opened
    session_file(folder, "hits.parquet")
    try:
        # load_table opens <sessions>/<folder name>/hits.parquet: the folder and the file just checked
        table = load_table(folder.name, sessions_dir=folder.parent)
    except (HitTableError, OSError, ValueError) as exc:
        raise InputFileError(f"can't read session {name}: {exc}. Build its hit table first (python -m measure.build)") \
            from exc
    try:
        rows = dataset(table, min_rows=0).rows
    except ModelDataError:
        rows = []
    return table, rows


def hit_swing(session: str, hit_id: str, sessions_dir: Path | None = None) -> dict[str, Any] | None:
    """The swing file the measuring step wrote for one hit, or None when there is none or it can't be read.
    InputFileError when the session or the file links out of its data session folder (refused, nothing opened)."""
    from measure.hit_files import HitFileError, swing_path

    folder = session_folder(session, sessions_dir)  # InputFileError for a link to a trial, before anything opens
    try:
        path = swing_path(folder.name, str(hit_id), folder.parent)
    except HitFileError:
        return None
    try:
        rel = path.relative_to(folder).parts
    except ValueError:
        return None
    path = session_file(folder, *rel)  # a swing file that links out of its session is refused (InputFileError)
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
           "hit_swing", "load_session", "plain", "read_swing", "session_file", "session_folder", "session_names",
           "stored_model", "write_json"]
