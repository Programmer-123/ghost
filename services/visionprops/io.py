"""All of the visionprops package's file reading and writing, and the guards around both. Owner: aryan.

Reads (only --real): a session's swing files under data/processed/sessions/<session>/swings/, one at a time,
through check_read. Writes: one JSON report, only through write_new; and, in --live only, the registry that
discovery's code writes, after check_write_target.

check_read refuses anything under data/processed/trials (the blind trials' secret order) and any session whose
name has the role "trial". It resolves every symlink first, the final file included, and compares without regard
to letter case (aryan's Mac disk ignores case: data/Processed/Trials is data/processed/trials).

check_write_target and write_new refuse data/raw, docs/showcase/results.json and everything under data/processed
except this package's own folder data/processed/frontier/visionprops/, also after resolving symlinks and ignoring
case. A file that already exists (or a symlink, even a dangling one) is never overwritten: the file is created
with O_CREAT | O_EXCL (and O_NOFOLLOW where the system has it).

Nothing here opens .env or .env.local, and nothing here reads or writes video.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from coach.hits import PROCESSED_SESSIONS, REPO_ROOT
from visionprops.errors import GuardError, InputError

OWN = ("data", "processed", "frontier", "visionprops")
TRIALS = ("data", "processed", "trials")


def own_out_dir(repo_root: Path = REPO_ROOT) -> Path:
    """Where the commands write unless told otherwise (git-ignored)."""
    return Path(repo_root).joinpath(*OWN)


def _fold(path: str) -> str:
    return os.path.normcase(os.path.abspath(path)).casefold().rstrip(os.sep)


def _inside(full: str, folder: Path) -> bool:
    """Is `full` the folder or inside it? The folder is taken as written and resolved, without regard to case."""
    f = _fold(full)
    for d in {str(folder), os.path.realpath(folder)}:
        d_ = _fold(d)
        if f == d_ or f.startswith(d_ + os.sep):
            return True
    return False


def _has_part(full: str, parts: tuple[str, ...]) -> bool:
    """Does the path run through .../<parts>/... anywhere (any copy of the repo, any case)?"""
    folded = [p for p in _fold(full).split(os.sep) if p]
    n = len(parts)
    return any(tuple(folded[i:i + n]) == parts for i in range(len(folded) - n + 1))


def check_read(path: Path, repo_root: Path = REPO_ROOT) -> Path:
    """The resolved path, or GuardError when it is (or leads through a symlink to) a blind trial's files."""
    written = os.path.abspath(path)
    full = os.path.realpath(path)            # every symlink, the final file included
    for p in (written, full):
        if _inside(p, Path(repo_root).joinpath(*TRIALS)) or _has_part(p, TRIALS):
            raise GuardError(f"{path} is (or leads to) data/processed/trials, the blind trials' files: this "
                             "package never opens them")
    return Path(full)


def check_session_name(session: str) -> None:
    """Refuse a blind-trial session by its name (measure.session_name.role_of)."""
    from measure.session_name import role_of

    if not session or not str(session).strip() or "/" in session or "\\" in session or session in (".", ".."):
        raise InputError(f"{session!r} is not a session name such as 2026-12-05-data1")
    if role_of(session) == "trial" or role_of(session.lower()) == "trial":
        raise GuardError(f"{session} is a blind trial session (in any letter case): this package never reads those")


def _check_place(p: Path, full: str, repo: Path) -> None:
    """GuardError when `full` (resolved) or `p` (as written) is a place this package never writes: the blind
    trials (any copy, any case), data/raw, results.json, or data/processed anywhere but own_out_dir(repo)."""
    data = repo / "data"
    for where in (os.path.abspath(p), full):
        if _inside(where, repo.joinpath(*TRIALS)) or _has_part(where, TRIALS):
            raise GuardError(f"{p} is (or leads into) data/processed/trials, the blind trials' files: this package "
                             "never writes there")
    if _inside(full, repo / "docs" / "showcase" / "results.json"):
        raise GuardError("this package never writes docs/showcase/results.json: give another path")
    if _inside(full, data / "raw") or _has_part(full, ("data", "raw")):
        raise GuardError(f"{p} is inside data/raw, where this package never writes")
    own = own_out_dir(repo)
    in_processed = _inside(full, data / "processed") or _has_part(full, ("data", "processed"))
    if in_processed and not _inside(full, own):
        raise GuardError(f"{p} is inside a data/processed folder but not in {own}, the only folder there this "
                         "package writes")


def check_write_target(path: Path, repo_root: Path = REPO_ROOT) -> Path:
    """The resolved path a new file may be created at, or GuardError."""
    p = Path(path)
    if os.path.lexists(p):
        raise GuardError(f"{p} already exists: this package never overwrites a file. Choose a new path")
    full = os.path.join(os.path.realpath(p.parent), p.name)      # a symlinked folder is followed and checked
    _check_place(p, full, Path(repo_root))
    if os.path.lexists(full):
        raise GuardError(f"{full} already exists: this package never overwrites a file. Choose a new path")
    return Path(full)


def check_append_target(path: Path, repo_root: Path = REPO_ROOT) -> Path:
    """An existing file discovery's registry may append to: a regular file (not a symlink) inside
    own_out_dir(repo), and nowhere check_write_target refuses. Anything else is a GuardError."""
    p = Path(path)
    if os.path.islink(p) or not os.path.isfile(p):
        raise GuardError(f"{p} is not a regular file: this package appends only to its own registry files")
    full = os.path.realpath(p)
    repo = Path(repo_root)
    _check_place(p, full, repo)
    if not _inside(full, own_out_dir(repo)):
        raise GuardError(f"{p} is not inside {own_out_dir(repo)}: this package appends only to a registry in its "
                         "own folder")
    return Path(full)


def write_new(path: Path, text: str, repo_root: Path = REPO_ROOT) -> Path:
    """Create a new file with this text. Refuses (GuardError) every place check_write_target refuses and any
    file that exists by the time it is opened."""
    full = check_write_target(path, repo_root)
    full.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(full, flags, 0o644)
    except FileExistsError:
        raise GuardError(f"{full} already exists: this package never overwrites a file. Choose a new path") from None
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(text)
    return full


def plain(obj: Any) -> Any:
    """The same data with numpy types made plain and NaN made null."""
    if isinstance(obj, dict):
        return {str(k): plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [plain(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return plain(obj.tolist())
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        return float(obj) if np.isfinite(obj) else None
    return obj


def write_json(path: Path, payload: dict[str, Any], repo_root: Path = REPO_ROOT) -> Path:
    """One report, through write_new. Every output carries "report_only": true."""
    if payload.get("report_only") is not True:
        raise GuardError('every output of this package carries "report_only": true; this one does not')
    return write_new(path, json.dumps(plain(payload), indent=1, ensure_ascii=False, allow_nan=False) + "\n",
                     repo_root)


def next_free(folder: Path, stem: str) -> Path:
    """folder/stem-1.json, or -2, -3, ... : the first name not taken (the default --json name)."""
    k = 1
    while os.path.lexists(Path(folder) / f"{stem}-{k}.json"):
        k += 1
    return Path(folder) / f"{stem}-{k}.json"


def check_session_tree(session: str, sessions_dir: Path | None = None, repo_root: Path = REPO_ROOT) -> int:
    """Before discovery loads a session for --live: the name, the session folder and every entry under it (files,
    folders and symlinks, which are resolved, never followed into) checked by check_read. Returns how many entries
    were checked. Nothing is opened."""
    check_session_name(session)
    base = PROCESSED_SESSIONS if sessions_dir is None else Path(sessions_dir)
    folder = check_read(base / session, repo_root)
    n = 0
    for root, dirs, files in os.walk(folder, followlinks=False):
        for name in dirs + files:
            check_read(Path(root) / name, repo_root)
            n += 1
    return n


def list_swings(session: str, sessions_dir: Path | None = None) -> list[Path]:
    """The session's swing files, sorted, each checked by check_read. An explicitly given sessions folder that
    does not exist is an InputError; the default one missing means there is no session yet (an empty list)."""
    check_session_name(session)
    base = PROCESSED_SESSIONS if sessions_dir is None else Path(sessions_dir)
    if sessions_dir is not None and not base.is_dir():
        raise InputError(f"{base} is not a folder: give the folder that holds the sessions")
    folder = check_read(base / session / "swings")
    if (base / session).exists() and not (base / session).is_dir():
        raise InputError(f"{base / session} is not a folder")
    if os.path.lexists(base / session / "swings") and not folder.is_dir():
        raise InputError(f"{base / session / 'swings'} is not a folder of swing files")
    if not folder.is_dir():
        return []
    return [check_read(p) for p in sorted(folder.glob("*.json"))]


def load_swing(path: Path) -> dict[str, Any]:
    """One swing file as the arrays the strip draws. A file that is not JSON, JSON that is not a swing, or a swing
    discovery's read_swing cannot read (frames, times or contact unusable) is an InputError."""
    from discovery.io import read_swing

    full = check_read(path)
    try:
        data = json.loads(full.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        raise InputError(f"{path} is not a readable JSON file: {exc}") from None
    if not isinstance(data, dict) or not isinstance(data.get("frames"), list):
        raise InputError(f"{path} is not a swing file: it has no list of frames")
    try:
        swing = read_swing(full, None, "right")
    except (TypeError, ValueError, KeyError, IndexError) as exc:
        raise InputError(f"{path} is not a usable swing file: {type(exc).__name__}: {exc}") from None
    if swing is None:
        raise InputError(f"{path} is not a usable swing file: discovery's read_swing found its frames, times or "
                         "contact unusable")
    return swing


__all__ = ["check_append_target", "check_read", "check_session_name", "check_session_tree", "check_write_target",
           "list_swings",
           "load_swing", "next_free", "own_out_dir", "plain", "write_json", "write_new"]
