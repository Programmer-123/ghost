"""All of wristlive's file reading and writing, with the read guard and the write guard. Owner: aryan.

Reading (only for --real): data sessions' hit tables (coach/hits.py load_table), their watch clock fits
(data/processed/sessions/<session>/sync/*.json, written by measure/build.py) and the watch exports those fits
name (wrist/load.py). Only sessions whose name has the role data or pilot (measure/session_name.py) are read,
never a trial's. Every folder and file is resolved (symlinks followed) before it is opened: a session folder must
sit directly in the resolved sessions folder and its resolved name must have the data or pilot role; its files
must resolve inside it; a session folder that is itself a link is refused; a watch export must resolve inside the
same session's raw folder, which must itself sit directly in the resolved raw sessions folder with that role. A
watch export folder is walked (os.walk, links not followed) before the wrist loader reads anything in it: any link
inside it, anything that resolves outside it, or anything in a trials folder is refused. Nothing that resolves into
data/processed/trials/ (any letter case) is opened. A damaged file raises InputError (exit 2), never a guess.

Writing: a report or golden file is always a new file (O_CREAT | O_EXCL, so nothing is overwritten and a symlink
in its place is refused). Its resolved path must not be inside data/raw/, docs/showcase/ or data/processed/
(these refusals ignore letter case, because aryan's Mac disk does), except this package's own folder
(root/"data"/"processed").resolve()/"frontier"/"wristlive", which is matched letter for letter. The own folder must
not be a link and must resolve to itself, and a path written inside it must not pass through a link. Paths are
checked before a run starts.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from coach.hits import PROCESSED_SESSIONS, RAW_SESSIONS, REPO_ROOT

READABLE_ROLES = ("data", "pilot")
DEFAULT_OUT = REPO_ROOT / "data" / "processed" / "frontier" / "wristlive"


class WriteError(ValueError):
    """A path this package refuses to write to: the message says why and what to give instead."""


class InputError(ValueError):
    """An input that can't be read (a damaged file, a refused folder): the run exits 2."""


def _fold(p: Path | str) -> str:
    return os.path.normcase(str(p)).casefold().rstrip(os.sep)


def _inside(full: Path, folder: Path) -> bool:
    """Is the resolved path `full` the folder or inside it, letter case ignored?"""
    f, d = _fold(full), _fold(folder)
    return f == d or f.startswith(d + os.sep)


def _within(full: Path, folder: Path) -> bool:
    """Is `full` the folder or inside it, letter for letter (for allow-lists; refusals use _inside)?"""
    f, d = str(full).rstrip(os.sep), str(folder).rstrip(os.sep)
    return f == d or f.startswith(d + os.sep)


def own_folder(root: Path = REPO_ROOT) -> Path:
    return (Path(root) / "data" / "processed").resolve() / "frontier" / "wristlive"


def check_new(path: Path | str, root: Path = REPO_ROOT) -> Path:
    """The resolved path a new file may be written at, or WriteError. Nothing is created here."""
    path = Path(path)
    if os.path.lexists(path):
        raise WriteError(f"{path} already exists (or is a link): reports are always new files; give a new path")
    full = path.resolve()
    if full.exists():
        raise WriteError(f"{path} leads to an existing file ({full}): give a new path")
    root = Path(root)
    processed = (root / "data" / "processed").resolve()
    own = own_folder(root)
    if os.path.islink(own) or (os.path.lexists(own) and own.resolve() != own):
        raise WriteError(f"its own folder {own} is a link or resolves elsewhere ({own.resolve()}): remove the link "
                         "or give a path outside data/")
    lex = Path(os.path.abspath(path))
    lex_own = Path(os.path.abspath(root / "data" / "processed" / "frontier" / "wristlive"))
    if _inside(lex, lex_own) and full != own.joinpath(*lex.parts[len(lex_own.parts):]):
        raise WriteError(f"{path} lies in its own folder but resolves to {full}: a link or a change of letter case "
                         "on the way; give the folder's exact name and no links")
    for bad in {root / "data" / "raw", (root / "data" / "raw").resolve(), root / "docs" / "showcase",
                (root / "docs" / "showcase").resolve()}:
        if _inside(full, bad):
            raise WriteError(f"{path} resolves inside {bad}, where this package never writes")
    if (_inside(full, processed) or _inside(full, root / "data" / "processed")) and not _within(full, own):
        raise WriteError(f"{path} resolves inside data/processed but not inside its own folder "
                         f"{own_folder(root)}: give a path there or outside data/")
    return full


def write_new(path: Path | str, payload: dict[str, Any], root: Path = REPO_ROOT) -> Path:
    """Write one JSON document to a new file (checked again, then created with O_CREAT | O_EXCL)."""
    if payload.get("report_only") is not True:
        raise WriteError('every output of this package carries "report_only": true; this one does not')
    full = check_new(path, root)
    full.parent.mkdir(parents=True, exist_ok=True)
    if Path(full.parent).resolve() != full.parent:
        raise WriteError(f"the folder {full.parent} changed while writing: give another path")
    text = json.dumps(plain(payload), indent=1, ensure_ascii=False) + "\n"
    try:
        fd = os.open(full, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), 0o644)
    except FileExistsError as exc:
        raise WriteError(f"{full} already exists: reports are always new files") from exc
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(text)
    return full


def new_folder(out: str | Path | None, prefix: str, root: Path = REPO_ROOT) -> Path:
    """The folder for a run's files: the one given, or a new time-stamped one in the package's own folder."""
    if out:
        return Path(out)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return own_folder(root) / f"{prefix}-{stamp}"


def plain(obj: Any) -> Any:
    """Plain JSON: numpy numbers become Python ones, NaN and infinity become null."""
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
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, Path):
        return str(obj)
    return obj


# ---- reading, for --real ------------------------------------------------------------------------------------------

def _role(name: str) -> str | None:
    from measure.session_name import role_of
    return role_of(name)


def _trials(root: Path = REPO_ROOT) -> list[Path]:
    return [Path(root) / "data" / "processed" / "trials", (Path(root) / "data" / "processed").resolve() / "trials"]


def _refuse_trials(full: Path, what: str) -> None:
    """Refuse a resolved path inside data/processed/trials, any folder named trials, or any trial session's folder,
    letter case ignored (so 2026-12-09-Trial3 and data/processed/TRIALS are refused too)."""
    if any(_inside(full, t) for t in _trials()) or any(part.casefold() == "trials" for part in full.parts) \
            or any(_role(part.lower()) == "trial" for part in full.parts):
        raise InputError(f"{what} resolves to {full}, inside a blind trial's folder: it is never opened")


def check_name(name: str) -> None:
    if not name or name != name.strip() or any(ch in name for ch in ("/", "\\", "\0")) or ".." in name:
        raise InputError(f"session name {name!r} is not a plain folder name")
    if _role(name) not in READABLE_ROLES:
        raise InputError(f"{name!r} does not have the data or pilot role (YYYY-MM-DD-data1); a trial's session "
                         "is never read")


def session_folder(name: str, base: Path) -> Path:
    """The resolved folder of a session, after the checks in the module docstring."""
    check_name(name)
    rbase = Path(base).resolve()
    full = (Path(base) / name).resolve()
    _refuse_trials(full, f"session {name}")
    if full.parent != rbase:
        raise InputError(f"session {name} resolves to {full}, which is not directly in {rbase}")
    if _role(full.name) not in READABLE_ROLES:
        raise InputError(f"session {name} resolves to a folder named {full.name!r}, which has no data role")
    if os.path.islink(Path(base) / name):
        raise InputError(f"session {name} is a link (to {full}): a session folder is read only under its own name")
    return full


def inside_file(path: Path, folder: Path, what: str) -> Path:
    """The resolved file, refused unless it lies inside the resolved folder and outside every trial."""
    full = Path(path).resolve()
    _refuse_trials(full, what)
    if not _inside(full, folder):
        raise InputError(f"{what} resolves to {full}, outside {folder}")
    return full


def check_export(folder: Path, what: str) -> None:
    """Walk a watch export folder, links not followed, before anything in it is read. InputError on any link,
    anything that resolves outside the folder, or anything in a trials folder or a trial session's folder."""
    folder = Path(folder)
    _refuse_trials(folder.resolve(), what)
    if not folder.is_dir():
        return
    for top, dirs, files in os.walk(folder, followlinks=False):
        for n in sorted(dirs) + sorted(files):
            p = Path(top) / n
            if os.path.islink(p):
                raise InputError(f"{what}: {p} is a link; a watch export is read only when nothing in it is a link")
            full = p.resolve()
            _refuse_trials(full, f"{what}: {n}")
            if not _inside(full, folder):
                raise InputError(f"{what}: {p} resolves to {full}, outside the export folder {folder}")


def data_sessions(base: Path | None = None) -> list[str]:
    """Names of the data and pilot sessions with a hits.parquet (names checked before anything inside is read)."""
    base = PROCESSED_SESSIONS if base is None else Path(base)
    if not base.is_dir():
        return []
    out = []
    for name in sorted(os.listdir(base)):
        if _role(name) not in READABLE_ROLES:
            continue
        try:
            folder = session_folder(name, base)
        except InputError:
            continue
        try:
            if (folder / "hits.parquet").is_file() and inside_file(folder / "hits.parquet", folder, "hits.parquet"):
                out.append(name)
        except InputError:
            continue
    return out


@dataclass
class Clip:
    """One clip's watch recording and the hit-table rows on it, with the watch clock of each contact."""

    clip: str
    watch_path: Path
    t: np.ndarray  # even grid, watch clock (s)
    gyro: np.ndarray  # rad/s
    acc_g: np.ndarray  # g
    rate_hz: float
    gaps: tuple[tuple[float, float], ...]
    mock: bool
    rows: list[dict[str, Any]]
    t_watch: list[float]  # each row's contact on the watch's clock
    sync_unc_ms: list[float]


@dataclass
class SessionData:
    session: str
    label: str  # MEASURED, or MOCK when the hit table or a watch file is MOCK
    rows: int  # rows in the hit table
    clips: list[Clip]
    left_out: list[dict[str, str]] = field(default_factory=list)


def read_session(name: str, base: Path | None = None, raw_base: Path | None = None) -> SessionData:
    """A session's hits with their watch recordings, every path checked (module docstring). InputError on damage."""
    import yaml
    from coach.hits import HitTableError, load_table
    from measure.watch import Track, clock_fit_from_sync, sound_delay_s, sync_unc_s
    from wrist.load import LoadError, load_recording
    from wristnet.io import resolve_watch
    from wristnet.windows import G

    base = PROCESSED_SESSIONS if base is None else Path(base)
    raw_base = RAW_SESSIONS if raw_base is None else Path(raw_base)
    folder = session_folder(name, base)
    inside_file(folder / "hits.parquet", folder, "hits.parquet")
    raw_folder = None
    if (Path(raw_base) / name).exists():
        raw_folder = session_folder(name, raw_base)
    yaml_path = RAW_SESSIONS / name / "session.yaml"  # load_table reads this for the session's geometry
    if os.path.lexists(yaml_path):
        _refuse_trials(Path(yaml_path).resolve(), "session.yaml")
    try:
        table = load_table(name, sessions_dir=folder.parent)
    except (HitTableError, OSError, ValueError, KeyError, TypeError, yaml.YAMLError) as exc:
        raise InputError(f"can't read the hit table of {name}: {exc}") from exc
    label = "MOCK" if table.mock else "MEASURED"
    syncs: dict[str, tuple[Path, dict[str, Any]]] = {}
    sync_dir = folder / "sync"
    if sync_dir.is_dir():
        sync_real = inside_file(sync_dir, folder, "the sync folder")
        for p in sorted(sync_real.glob("*.json")):
            full = inside_file(p, sync_real, f"sync file {p.name}")
            try:
                data = json.loads(full.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                raise InputError(f"sync file {p.name} of {name} is damaged: {exc}") from exc
            src = data.get("source") if isinstance(data, dict) else None
            if src is not None and not isinstance(src, dict):
                raise InputError(f"sync file {p.name} of {name} is damaged: its source is a "
                                 f"{type(src).__name__}, not an object")
            clip = src.get("clip") if src else None
            if clip:
                syncs.setdefault(Path(str(clip)).name.lower(), (full, data))
    by_clip: dict[str, list[dict[str, Any]]] = {}
    left: list[dict[str, str]] = []
    for row in table.rows:
        t = row.get("t_contact_s")
        clip = Path(str(row.get("clip"))).name.lower()
        if not isinstance(t, (int, float)) or not math.isfinite(float(t)):
            left.append({"hit": str(row.get("hit_id")), "why": "no contact time"})
        elif clip not in syncs:
            left.append({"hit": str(row.get("hit_id")), "why": f"no watch clock fit for clip {row.get('clip')}"})
        else:
            by_clip.setdefault(clip, []).append(row)
    clips: list[Clip] = []
    for clip, rows in by_clip.items():
        sync_path, sync = syncs[clip]
        if sync.get("label") == "MOCK":
            label = "MOCK"
        named = (sync.get("source") or {}).get("watch")  # source checked to be an object above
        path = resolve_watch(str(named), name, raw_base) if named else None
        if path is None or raw_folder is None:
            why = f"{sync_path.name} names no watch file that is there" if path is None else \
                f"no raw folder for {name} in {raw_base}"
            left += [{"hit": str(r.get("hit_id")), "why": why} for r in rows]
            continue
        wpath = inside_file(path, raw_folder, f"watch file {Path(str(named)).name}")
        check_export(wpath, f"watch file {Path(str(named)).name}")
        try:
            rec = load_recording(wpath, device="auto")
            fit = clock_fit_from_sync(sync)
        except (LoadError, OSError, ValueError, KeyError, TypeError) as exc:
            raise InputError(f"watch file {wpath.name} or {sync_path.name} of {name} is damaged: {exc}") from exc
        if rec.device != "watch":
            left += [{"hit": str(r.get("hit_id")), "why": f"{wpath.name} holds phone sensors"} for r in rows]
            continue
        label = "MOCK" if rec.mock else label
        if not math.isfinite(float(rec.rate_hz)) or abs(float(rec.rate_hz) - 100.0) > 0.5:
            left += [{"hit": str(r.get("hit_id")), "why": f"{wpath.name} runs at {float(rec.rate_hz):.1f} Hz, not "
                      "the 100 Hz the finder and the buffer assume"} for r in rows]
            continue
        track = Track(rec=rec, fit=fit, rots=None, orientation="none", sign=1, sync=sync)
        tw, unc = [], []
        for r in rows:
            t_hit = float(r["t_contact_s"]) - sound_delay_s(track)
            tw.append(float(track.fit.to_watch(t_hit)))
            unc.append(round(1000.0 * sync_unc_s(track, t_hit), 3))
        clips.append(Clip(clip=clip, watch_path=wpath, t=np.asarray(rec.t, float), gyro=np.asarray(rec.gyro, float),
                          acc_g=np.asarray(rec.acc, float) / G, rate_hz=float(rec.rate_hz),
                          gaps=tuple(getattr(rec, "gaps", ())), mock=bool(rec.mock), rows=rows, t_watch=tw,
                          sync_unc_ms=unc))
    return SessionData(session=name, label=label, rows=len(table.rows), clips=clips, left_out=left)


__all__ = ["Clip", "DEFAULT_OUT", "InputError", "READABLE_ROLES", "SessionData", "WriteError", "check_export",
           "check_name", "check_new", "data_sessions", "inside_file", "new_folder", "own_folder", "plain",
           "read_session", "session_folder", "write_new"]
