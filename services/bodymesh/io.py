"""Every file the bodymesh package reads or writes, and the guards around them. Owner: aryan.

    check_out_path(path)          the write guard, run before any work starts
    write_json_new(path, payload) one report or contract file, created new (never overwrites)
    data_sessions(dir)            the data sessions' names (role "data"), nothing opened
    session_folder(name, dir)     one data session's folder, resolved and checked
    session_clips(name, ...)      its swing files and, for each, the model output file if the runner wrote one
    read_contract(path)           a model output file (contract.py), checked
    read_swing(path)              a swing file through fusion.io.load_swing_json, plus its 2D pixels
    watch_paths(session, clip)    "" when fusion's watch reader may open this hit's sync file and raw folder

Writes go only to data/processed/frontier/bodymesh/ (git-ignored) or a path the caller gives outside data/raw and
data/processed. The guard resolves symlinks (the final file too). Its refusals (data/raw, data/processed, trials,
results.json) ignore letter case, as a Mac disk does; its one allowance, the package's own folder, must match
exactly as written, in case too, and that folder must not be (or sit under) a symlink. The file is created with
O_CREAT | O_EXCL, so nothing is ever overwritten.
Never opened: .env files, and anything under data/processed/trials (the blind trials' secret order). A session
folder is opened only when its resolved path sits directly in the resolved sessions folder and its resolved name
has the role "data"; every file is resolved and must sit inside that folder. fusion's watch reader opens the
session's sync file and the raw session folder itself, so validate checks those paths here first (watch_paths).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from bodymesh.contract import MeshOutput, from_json
from bodymesh.core import JOINTS, REPORT_ONLY, BodymeshError

REPO_ROOT = Path(__file__).resolve().parents[2]


def _cf(p: Path | str) -> str:
    return os.path.normcase(str(p)).casefold().rstrip(os.sep)


def _inside(full: Path, folder: Path) -> bool:
    """Is `full` (already resolved) the folder or inside it? The folder is checked as written and resolved, and
    without regard to case."""
    f = _cf(full)
    for d in {folder, folder.resolve()}:
        d_ = _cf(d)
        if f == d_ or f.startswith(d_ + os.sep):
            return True
    return False


def own_folder(root: Path = REPO_ROOT) -> Path:
    """data/processed/frontier/bodymesh under the resolved data/processed: the one place under data it writes."""
    return (Path(root) / "data" / "processed").resolve() / "frontier" / "bodymesh"


DEFAULT_OUT = own_folder()
OUTPUTS = DEFAULT_OUT / "outputs"  # the Mac runner's model outputs: outputs/<session>/<hit_id>.json


def _trial_path(full: Path) -> bool:
    return any(part.casefold() == "trials" for part in full.parts)


def _own_folder_plain(root: Path) -> Path:
    """The package's own folder, refused (BodymeshError) when it is, or sits under, a symlink: then it is not the
    folder it names, and this package writes nothing anywhere until it is a plain folder again."""
    own = own_folder(root)
    if own.resolve() != own:
        raise BodymeshError(f"{own} resolves to {own.resolve()}: the package's own folder must be a plain folder, "
                            "not a symlink; this package writes nothing until it is")
    return own


def _in_own_folder(full: Path, root: Path) -> bool:
    """Is `full` (already resolved) in the package's own folder, matched exactly as written (letter case too)?"""
    own = _own_folder_plain(root)
    return full == own or full.is_relative_to(own)


def check_out_path(path: str | Path, root: Path = REPO_ROOT) -> Path:
    """The resolved file a write would create. Refused (BodymeshError): an existing path (a dangling symlink
    included), docs/showcase/results.json, anything under data/raw, anything under data/processed outside
    data/processed/frontier/bodymesh, and any path through a folder named trials."""
    given = Path(path)
    full = given.resolve()
    root = Path(root)
    _own_folder_plain(root)
    if os.path.lexists(given) or full.exists():
        raise BodymeshError(f"{given} already exists: this package never overwrites a file; give a new path")
    if _inside(full, root / "docs" / "showcase" / "results.json"):
        raise BodymeshError("this package never writes docs/showcase/results.json: give another path")
    if _trial_path(full):
        raise BodymeshError(f"{given} goes through a folder named trials, which this package never touches")
    if _inside(full, root / "data" / "raw"):
        raise BodymeshError(f"{given} is under data/raw, where this package never writes")
    if _inside(full, root / "data" / "processed") and not _in_own_folder(full, root):
        raise BodymeshError(f"{given} is under data/processed but outside data/processed/frontier/bodymesh (exactly, "
                            "in letter case too), the only folder there this package writes to")
    return full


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


def write_json_new(path: str | Path, payload: dict[str, Any], root: Path = REPO_ROOT) -> Path:
    """Create one JSON file. It must carry "report_only": true. Refused as check_out_path refuses."""
    if payload.get("report_only") is not REPORT_ONLY:
        raise BodymeshError('every output of this package carries "report_only": true; this one does not')
    full = check_out_path(path, root)
    full.parent.mkdir(parents=True, exist_ok=True)
    full = check_out_path(path, root)  # again, after the folders exist: nothing appeared or moved meanwhile
    fd = os.open(full, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(json.dumps(plain(payload), indent=1, ensure_ascii=False) + "\n")
    return full


# ---- sessions (read only) -------------------------------------------------------------------------------------------

def sessions_root(sessions_dir: str | Path | None = None) -> Path:
    if sessions_dir is not None:
        return Path(sessions_dir)
    from coach.hits import PROCESSED_SESSIONS  # the repo's own idea of where sessions live

    return PROCESSED_SESSIONS


def _check_name(name: Any) -> str:
    from measure.session_name import role_of

    if not isinstance(name, str) or not name.strip():
        raise BodymeshError("name the session, for example 2026-12-05-data1")
    if any(c in name for c in ("/", "\\", os.sep)) or ".." in name or name.startswith("."):
        raise BodymeshError(f"{name!r} is not a plain session folder name")
    if "trial" in name.casefold() or role_of(name) != "data":
        raise BodymeshError(f"{name!r} is not a data session (a folder named YYYY-MM-DD-data...): this report reads "
                            "data sessions only and never a trial's")
    return name


def session_folder(name: str, sessions_dir: str | Path | None = None) -> Path:
    """A data session's folder, resolved. Refused unless the resolved folder sits directly in the resolved
    sessions folder and its resolved name has the role "data" (so a symlink into the trials is refused)."""
    from measure.session_name import role_of

    _check_name(name)
    base = sessions_root(sessions_dir).resolve()
    folder = (sessions_root(sessions_dir) / name).resolve()
    if _cf(folder.parent) != _cf(base) or role_of(folder.name) != "data" or _trial_path(folder):
        raise BodymeshError(f"session {name!r} resolves to {folder}, which is not a data session folder directly in "
                            f"{base}: refused")
    if not folder.is_dir():
        raise BodymeshError(f"no session folder {folder}")
    return folder


def safe_file(folder: Path, relative: str | Path) -> Path:
    """A file inside a checked folder, resolved; refused when it resolves outside the folder or into trials."""
    full = (folder / relative).resolve()
    if not _inside(full, folder) or _trial_path(full):
        raise BodymeshError(f"{folder / relative} resolves to {full}, outside {folder}: refused")
    return full


def data_sessions(sessions_dir: str | Path | None = None) -> list[str]:
    """Every data session folder's name that passes session_folder's check. Only names are read here."""
    base = sessions_root(sessions_dir)
    if not base.is_dir():
        return []
    out = []
    for p in sorted(base.iterdir(), key=lambda q: q.name):
        try:
            session_folder(p.name, sessions_dir)
        except BodymeshError:
            continue
        out.append(p.name)
    return out


def outputs_folder(session: str, outputs_dir: str | Path | None = None, root: Path = REPO_ROOT) -> Path:
    """Where the runner writes this session's model outputs: inside data/processed/frontier/bodymesh/outputs
    unless another folder (outside data/raw and the rest of data/processed) is given."""
    _check_name(session)
    base = Path(outputs_dir) if outputs_dir is not None else _own_folder_plain(root) / "outputs"
    full = (base / session).resolve()
    if _trial_path(full) or _inside(full, root / "data" / "raw") or (
            _inside(full, root / "data" / "processed") and not _in_own_folder(full, root)):
        raise BodymeshError(f"{full} is not a place this package keeps model outputs: refused")
    return full


def session_clips(session: str, sessions_dir: str | Path | None = None, outputs_dir: str | Path | None = None,
                  root: Path = REPO_ROOT) -> list[tuple[str, Path, Path | None]]:
    """(hit_id, swing file, model output file or None) for each swing file of a data session, resolved."""
    folder = session_folder(session, sessions_dir)
    swings = safe_file(folder, "swings")
    if not swings.is_dir():
        return []
    outs = outputs_folder(session, outputs_dir, root)
    found = []
    for p in sorted(swings.iterdir(), key=lambda q: q.name):
        if p.suffix.casefold() != ".json":
            continue
        swing = safe_file(swings, p.name)
        out = None
        if outs.is_dir():
            cand = (outs / p.name).resolve()
            if _inside(cand, outs) and not _trial_path(cand) and cand.is_file():
                out = cand
        found.append((p.stem, swing, out))
    return found


def _read_json(path: Path, what: str) -> Any:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError) as err:
        raise BodymeshError(f"{path}: cannot read this {what} ({err})") from err


def read_contract(path: Path) -> MeshOutput:
    return from_json(_read_json(path, "model output"), str(path))


def read_swing(path: Path) -> tuple[Any, np.ndarray]:
    """(fusion.io.SwingArrays, (T, N_JOINTS, 2) 2D pixels with NaN where missing) for one swing file."""
    from fusion.config import FusionError
    from fusion.io import load_swing_json

    d = _read_json(path, "swing file")
    try:
        s = load_swing_json(d)
    except (FusionError, TypeError, ValueError) as err:
        raise BodymeshError(f"{path}: {err}") from err
    frames = d["frames"]
    uv = np.full((len(frames), len(JOINTS), 2), np.nan)
    for i, f in enumerate(frames):
        px = f.get("px") if isinstance(f, dict) else None
        if px is None:
            continue
        if not isinstance(px, list) or len(px) < 33:
            raise BodymeshError(f"{path}: frame {i} px must be 33 entries of [x, y] or null")
        for k, j in enumerate(JOINTS):
            p = px[j]
            if p is None:
                continue
            if not isinstance(p, list) or len(p) != 2:
                raise BodymeshError(f"{path}: frame {i} px joint {j} must be [x, y] or null")
            try:
                uv[i, k] = [float(p[0]), float(p[1])]
            except (TypeError, ValueError) as err:
                raise BodymeshError(f"{path}: frame {i} px joint {j} is not a number ({err})") from err
    uv[~np.isfinite(uv).all(axis=2)] = np.nan
    return s, uv


def raw_sessions_root(raw_dir: str | Path | None = None) -> Path:
    if raw_dir is not None:
        return Path(raw_dir)
    from coach.hits import RAW_SESSIONS  # where fusion's watch reader looks by default

    return RAW_SESSIONS


def watch_paths(session: str, clip: Any, sessions_dir: str | Path | None = None,
                raw_dir: str | Path | None = None) -> str:
    """"" when fusion's watch reader may open this hit's files, else why not. fusion opens
    <session>/sync/<clip stem>.json and the raw session folder itself, so both are checked here first: the sync
    file as safe_file checks a file, and the raw folder (and every entry in it) must resolve inside the resolved
    raw sessions folder, with no trials part on the way."""
    from measure.session_name import role_of

    if not clip:
        return "the hit table's row names no clip"
    folder = session_folder(session, sessions_dir)
    try:
        safe_file(folder, Path("sync") / f"{Path(str(clip)).stem}.json")
    except BodymeshError as err:
        return f"watch skipped: {err}"
    base = raw_sessions_root(raw_dir).resolve()
    raw = (raw_sessions_root(raw_dir) / session).resolve()
    if _cf(raw.parent) != _cf(base) or role_of(raw.name) != "data" or _trial_path(raw):
        return f"watch skipped: the raw session folder resolves to {raw}, not a data session folder in {base}"
    if raw.is_dir():
        for entry in sorted(raw.rglob("*")):
            full = entry.resolve()
            if _trial_path(full) or not _inside(full, raw):
                return f"watch skipped: {entry} resolves to {full}, outside the raw session folder"
    return ""


def read_hit_rows(session: str, sessions_dir: str | Path | None = None) -> dict[str, dict[str, Any]]:
    """The session's hit table rows by hit_id ({} when there is no hits.parquet)."""
    from coach.hits import read_parquet

    folder = session_folder(session, sessions_dir)
    table = safe_file(folder, "hits.parquet")
    if not table.is_file():
        return {}
    try:
        return {str(r.get("hit_id")): dict(r) for r in read_parquet(table)}
    except (OSError, ValueError) as err:  # a damaged parquet file raises pyarrow's ValueError subclasses
        raise BodymeshError(f"{table}: cannot read the hit table ({err})") from err


__all__ = ["DEFAULT_OUT", "OUTPUTS", "REPO_ROOT", "check_out_path", "data_sessions", "outputs_folder", "own_folder",
           "plain", "raw_sessions_root", "read_contract", "read_hit_rows", "read_swing", "safe_file", "session_clips",
           "session_folder", "sessions_root", "watch_paths", "write_json_new"]
