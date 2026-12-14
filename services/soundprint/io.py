"""All of soundprint's file reading and writing: a real session's hits, its contact labels, and reports. Owner: aryan.

Reads (never writes):
- the hit table, only through coach.hits.load_table (one player's rows; its geometry from session.yaml);
- each labelled hit's clip, data/raw/sessions/<session>/phone/<clip>, through acoustic.audio.load_audio (which
  refuses slowed-down audio), cut at the row's paired racket onset (window.from_row);
- contact labels, data/processed/frontier/<racket|twoview>/contact/<session>.json (label_file). No counted code
  writes or reads that file, and its layout is ASSUMED here: {"label": "PREDICTED", "hits": [{"hit_id": "...",
  "u_m": 0.01, "v_m": -0.02}, ...]}, with (u, v) metres from the sweet spot. racket/contact.py gives (u, v) from
  the string centre, not the sweet spot, so its points would need the sweet spot's offset first; twoview has no
  on-string contact estimate at all (its "contact" is the court position of the string centre).
Read guard: a session named as a blind trial (role "trial") is refused. Every folder and file is resolved
(symlinks followed) before it is opened, and refused if it resolves under a processed/trials folder or into a
folder named as a trial session, compared without regard to letter case; a clip name with a path separator or
".." is refused. So data/processed/trials is never opened, even through a symlink.

Writes one JSON report, only through write_json. Refused: anything under data/raw; anything under data/processed
except this package's own folder data/processed/frontier/soundprint (REPORT_DIR, taken from the resolved
data/processed); that folder or the final file being a symlink; any existing file anywhere (a report is always a
new file, created with O_CREAT | O_EXCL); and docs/showcase/results.json. Paths are compared after following
symlinks and without regard to letter case (a Mac disk ignores case: data/Raw is data/raw).
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

import yaml

import coach.hits as hits_module
from coach.hits import PROCESSED_SESSIONS, RAW_SESSIONS, REPO_ROOT, HitTableError, finite, load_table
from measure.session_name import role_of
from soundprint import features as feat
from soundprint import window as win
from soundprint.core import ASSUMED, MEASURED, MOCK, PREDICTED, REPORT_ONLY, STATED, SoundprintError

REPORT_DIR = REPO_ROOT / "data" / "processed" / "frontier" / "soundprint"
FRONTIER_DIR = REPO_ROOT / "data" / "processed" / "frontier"
LABEL_SOURCES = ("racket", "twoview")


def label_file(session: str, labels: str, frontier_dir: Path | None = None) -> Path:
    if labels not in LABEL_SOURCES:
        raise SoundprintError(f"--labels must be one of {', '.join(LABEL_SOURCES)}, not {labels!r}")
    return (FRONTIER_DIR if frontier_dir is None else Path(frontier_dir)) / labels / "contact" / f"{session}.json"


def _is_trial_name(name: str) -> bool:
    return role_of(name.casefold()) == "trial" or "trial" in name.casefold()


def check_session_name(session: str | None) -> str:
    if not session or not str(session).strip():
        raise SoundprintError("name the session with --session, for example 2026-12-08-data1")
    s = str(session).strip()
    if "/" in s or "\\" in s or s.startswith("."):
        raise SoundprintError(f"{s!r} is not a session name: use the folder name in data/processed/sessions")
    if _is_trial_name(s):
        raise SoundprintError(f"{s} is a blind trial session: its conditions are secret and soundprint never reads "
                              "it. Run it on a data session instead")
    return s


def guard_read(path: Path, what: str, session_folder: bool = False) -> Path:
    """The resolved path, or SoundprintError if it leads into a blind trial: under a processed/trials folder, or
    into any folder named as a trial session (YYYY-MM-DD-trial...). A session folder's own resolved name must not
    say trial at all. Letter case is ignored. Nothing is opened here."""
    full = Path(path).resolve()
    parts = [p.casefold() for p in full.parts]
    if any(a == "processed" and b == "trials" for a, b in zip(parts, parts[1:])):
        raise SoundprintError(f"{what} ({path}) leads into a processed/trials folder, which soundprint never opens")
    if any(role_of(p) == "trial" for p in parts) or (session_folder and _is_trial_name(full.name)):
        raise SoundprintError(f"{what} ({path}) leads into a blind trial session, which soundprint never opens")
    return full


def check_clip_name(clip: str) -> str:
    if not clip or "/" in clip or "\\" in clip or ".." in clip or os.sep in clip:
        raise SoundprintError(f"the hit table names the clip {clip!r}: a clip is a file name in the session's "
                              "phone folder, with no path separator or ..")
    return clip


def session_exists(session: str, sessions_dir: Path | None = None) -> bool:
    base = PROCESSED_SESSIONS if sessions_dir is None else Path(sessions_dir)
    folder = guard_read(base / session, "the session folder", session_folder=True)
    return guard_read(folder / "hits.parquet", "the hit table").is_file()


def read_labels(path: Path) -> tuple[dict[str, tuple[float, float]], str]:
    """{hit_id: (u_m, v_m)} and the file's label. A missing file gives no labels; a broken one raises."""
    path = guard_read(path, "the contact-label file")
    if not path.is_file():
        return {}, PREDICTED
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise SoundprintError(f"can't read the contact labels in {path}: {exc}") from exc
    if not isinstance(data, dict) or not isinstance(data.get("hits"), list):
        raise SoundprintError(f'{path} must be a JSON object with a "hits" list (see soundprint/io.py)')
    label = MOCK if str(data.get("label", PREDICTED)).upper() == MOCK else PREDICTED
    out: dict[str, tuple[float, float]] = {}
    for h in data["hits"]:
        if not isinstance(h, dict):
            continue
        u, v = finite(h.get("u_m")), finite(h.get("v_m"))
        if h.get("hit_id") is not None and u is not None and v is not None:
            out[str(h["hit_id"])] = (u, v)
    return out, label


@dataclass
class RealData:
    """A real session's labelled hits that have a usable racket window, and how many were left out and why."""

    session: str
    inputs_label: str  # MEASURED (real recordings) or MOCK (the hit table is the MOCK fixture or a MOCK session)
    labels_label: str  # PREDICTED (racket's or twoview's estimate), MOCK in tests
    distance_label: str  # STATED (session.yaml) or ASSUMED
    n_rows: int  # drives in the hit table
    n_labelled: int  # drives with a contact label
    X: np.ndarray
    L: np.ndarray
    y: np.ndarray
    groups: np.ndarray
    block_names: list[str]
    left_out: list[str] = field(default_factory=list)

    @property
    def n_used(self) -> int:
        return len(self.y)


def _path_for(row: dict[str, Any], table) -> feat.SoundPath:
    geo = table.geometry
    contact = np.array(geo.contact, dtype=float)
    cx, cz = finite(row.get("contact_x_m")), finite(row.get("contact_z_m"))
    if cx is not None:
        contact[0] = geo.x_from_forehand(cx)
    if cz is not None:
        contact[2] = cz
    d = float(np.linalg.norm(contact - np.asarray(geo.phone, dtype=float)))
    label = STATED if table.geometry_label == MEASURED else (MOCK if table.mock else ASSUMED)
    return feat.SoundPath(distance_m=d, label=label)


def real_hits(session: str, labels: str = "racket", sessions_dir: Path | None = None, raw_dir: Path | None = None,
              frontier_dir: Path | None = None) -> RealData:
    """Every labelled drive's features. Raises SoundprintError for an input that can't be read."""
    from acoustic.audio import load_audio

    session = check_session_name(session)
    sessions_dir = PROCESSED_SESSIONS if sessions_dir is None else Path(sessions_dir)
    raw_dir = RAW_SESSIONS if raw_dir is None else Path(raw_dir)
    labels_path = label_file(session, labels, frontier_dir)
    # Every path is checked before anything is opened (see the read guard in the module docstring).
    folder = guard_read(sessions_dir / session, "the session folder", session_folder=True)
    guard_read(folder / "hits.parquet", "the hit table")
    yaml_folder = guard_read(hits_module.RAW_SESSIONS / session, "the raw session folder", session_folder=True)
    guard_read(yaml_folder / "session.yaml", "session.yaml")
    raw_folder = guard_read(raw_dir / session, "the raw session folder", session_folder=True)
    phone = guard_read(raw_folder / "phone", "the phone folder")
    guard_read(labels_path, "the contact-label file")
    try:
        table = load_table(session, sessions_dir=sessions_dir)
    except (HitTableError, OSError, ValueError, yaml.YAMLError) as exc:
        raise SoundprintError(f"can't read session {session}'s hit table: {exc}. Build it first "
                              "(python -m measure.build)") from exc
    rows = [r for r in table.rows if str(r.get("event", "drive")) == "drive"]
    marks, labels_label = read_labels(labels_path)
    clips: dict[str, Any] = {}
    X, L, y, g, names, left = [], [], [], [], [], []
    labelled = 0
    distance_label = ASSUMED
    for r in rows:
        hid = str(r.get("hit_id"))
        if hid not in marks:
            continue
        labelled += 1
        clip = str(r.get("clip") or "")
        if not clip:
            left.append(f"{hid}: the hit table names no clip")
            continue
        check_clip_name(clip)
        try:
            if clip not in clips:
                clips[clip] = load_audio(guard_read(phone / clip, "a clip"))
            w = win.from_row(clips[clip], r)
            path = _path_for(r, table)
            x, loud = feat.features(w, path)
        except (SoundprintError, OSError, RuntimeError, ValueError) as exc:
            left.append(f"{hid}: {type(exc).__name__}: {exc}")
            continue
        distance_label = path.label
        block = str(r.get("block"))
        if block not in names:
            names.append(block)
        u, v = marks[hid]
        X.append(x), L.append(loud), y.append(math.hypot(u, v)), g.append(names.index(block))
    return RealData(session=session, inputs_label=MOCK if table.mock else MEASURED, labels_label=labels_label,
                    distance_label=distance_label, n_rows=len(rows), n_labelled=labelled,
                    X=np.array(X).reshape(-1, len(feat.FEATURES)), L=np.array(L), y=np.array(y), groups=np.array(g),
                    block_names=names, left_out=left)


def plain(obj: Any) -> Any:
    """The same data with numpy types turned into plain ones and NaN into null."""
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
        return float(obj) if math.isfinite(float(obj)) else None
    return obj


def _norm(p: Path) -> str:
    return os.path.normcase(str(p)).casefold().rstrip(os.sep)


def inside(full: Path, folder: Path) -> bool:
    """Is `full` (already resolved) the folder or inside it? The folder is tried as written and resolved, and
    letter case is ignored."""
    f = _norm(full)
    for d in {folder, folder.resolve()}:
        d_ = _norm(d)
        if f == d_ or f.startswith(d_ + os.sep):
            return True
    return False


def _exists_any_case(full: Path, folder: Path) -> bool:
    """Does a file at `full` (inside `folder`) exist under any spelling of its letter case? On a Mac disk,
    data/processed/frontier/soundprint/A.json and .../a.json are the same file."""
    base = folder.resolve()
    rel_parts = None
    for d in (folder, base):
        if _norm(full) == _norm(d) or _norm(full).startswith(_norm(d) + os.sep):
            rel_parts = full.parts[len(d.parts):]
            break
    if rel_parts is None:
        return False
    level = [base]
    for part in rel_parts:
        nxt = []
        for d in level:
            if d.is_dir():
                nxt += [e for e in d.iterdir() if e.name.casefold() == part.casefold()]
        if not nxt:
            return False
        level = nxt
    return True


def write_json(path: Path | str, payload: dict[str, Any], repo_root: Path | None = None) -> Path:
    """Write one new report (see the module docstring for what is refused)."""
    root = REPO_ROOT if repo_root is None else Path(repo_root)
    if payload.get("report_only") is not REPORT_ONLY:
        raise SoundprintError('every output of soundprint carries "report_only": true; this one does not')
    path = Path(path)
    full = path.resolve()
    data = root / "data"
    processed = (data / "processed").resolve()
    own = processed / "frontier" / "soundprint"
    own_written = data / "processed" / "frontier" / "soundprint"
    if path.is_symlink():
        raise SoundprintError(f"{path} is a symlink: soundprint writes only a new, plain file. Give another path")
    if inside(full, root / "docs" / "showcase" / "results.json"):
        raise SoundprintError("soundprint never writes docs/showcase/results.json: give another path")
    if inside(full, data / "raw"):
        raise SoundprintError(f"{path} is inside data/raw, where soundprint never writes: give another path")
    to_own = inside(path.absolute(), own_written) or _inside_exact(full, own)
    if to_own and any(p.is_symlink() for p in (own_written, own_written.parent, own, own.parent)):
        raise SoundprintError(f"{own_written} or its frontier folder is a symlink, so a report there could land "
                              "anywhere: make it a plain folder")
    if inside(full, data / "processed") and not _inside_exact(full, own):
        raise SoundprintError(f"{path} is inside data/processed but not in data/processed/frontier/soundprint, "
                              "the only folder there soundprint writes to: give another path")
    if full.exists() or path.exists() or (_inside_exact(full, own) and _exists_any_case(full, own)):
        raise SoundprintError(f"{path} already exists, and soundprint never overwrites a file: give a new name")
    full.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(plain(payload), indent=1, ensure_ascii=False) + "\n"
    try:
        fd = os.open(full, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    except FileExistsError as exc:
        raise SoundprintError(f"{path} already exists, and soundprint never overwrites a file: give a new name") \
            from exc
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(text)
    return full


def _inside_exact(full: Path, folder: Path) -> bool:
    """Is `full` the folder or inside it, comparing with `folder` exactly as given (letter case ignored)?"""
    f, d = _norm(full), _norm(folder)
    return f == d or f.startswith(d + os.sep)


__all__ = ["FRONTIER_DIR", "LABEL_SOURCES", "REPORT_DIR", "RealData", "check_clip_name", "check_session_name",
           "guard_read", "inside", "label_file", "plain", "read_labels", "real_hits", "session_exists", "write_json"]
