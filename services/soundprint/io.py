"""All of soundprint's file reading and writing: a real session's hits, its contact labels, and reports. Owner: aryan.

Reads (never writes):
- the hit table, only through coach.hits.load_table (one player's rows; its geometry from session.yaml);
- each labelled hit's clip, data/raw/sessions/<session>/phone/<clip>, through acoustic.audio.load_audio (which
  refuses slowed-down audio), cut at the row's paired racket onset (window.from_row);
- contact labels, data/processed/frontier/<racket|twoview>/contact/<session>.json (LABEL_FILE). Neither package
  writes that file yet, so its layout is ASSUMED here: {"label": "PREDICTED", "hits": [{"hit_id": "...",
  "u_m": 0.01, "v_m": -0.02}, ...]}, with (u, v) metres from the sweet spot.
A session named as a blind trial (role "trial") is refused, and data/processed/trials is never opened.

Writes one JSON report, only through write_json. Refused: anything under data/raw; anything under data/processed
except this package's own folder data/processed/frontier/soundprint (REPORT_DIR); an existing file in that folder
(nothing there is overwritten); and docs/showcase/results.json. Paths are compared after following symlinks and
without regard to letter case (a Mac disk ignores case: data/Raw is data/raw).
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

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


def check_session_name(session: str | None) -> str:
    if not session or not str(session).strip():
        raise SoundprintError("name the session with --session, for example 2026-12-08-data1")
    s = str(session).strip()
    if "/" in s or "\\" in s or s.startswith("."):
        raise SoundprintError(f"{s!r} is not a session name: use the folder name in data/processed/sessions")
    if role_of(s) == "trial" or "trial" in s.casefold():
        raise SoundprintError(f"{s} is a blind trial session: its conditions are secret and soundprint never reads "
                              "it. Run it on a data session instead")
    return s


def session_exists(session: str, sessions_dir: Path | None = None) -> bool:
    base = PROCESSED_SESSIONS if sessions_dir is None else Path(sessions_dir)
    return (base / session / "hits.parquet").is_file()


def read_labels(path: Path) -> tuple[dict[str, tuple[float, float]], str]:
    """{hit_id: (u_m, v_m)} and the file's label. A missing file gives no labels; a broken one raises."""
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
    raw_dir = RAW_SESSIONS if raw_dir is None else Path(raw_dir)
    try:
        table = load_table(session, sessions_dir=PROCESSED_SESSIONS if sessions_dir is None else Path(sessions_dir))
    except (HitTableError, OSError, ValueError) as exc:
        raise SoundprintError(f"can't read session {session}'s hit table: {exc}. Build it first "
                              "(python -m measure.build)") from exc
    rows = [r for r in table.rows if str(r.get("event", "drive")) == "drive"]
    marks, labels_label = read_labels(label_file(session, labels, frontier_dir))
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
        try:
            if clip not in clips:
                clips[clip] = load_audio(raw_dir / session / "phone" / clip)
            w = win.from_row(clips[clip], r)
            path = _path_for(r, table)
            x, loud = feat.features(w, path)
        except (SoundprintError, OSError, RuntimeError, ValueError) as exc:
            left.append(f"{hid}: {exc}")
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
    """Write one report (see the module docstring for what is refused)."""
    root = REPO_ROOT if repo_root is None else Path(repo_root)
    if payload.get("report_only") is not REPORT_ONLY:
        raise SoundprintError('every output of soundprint carries "report_only": true; this one does not')
    path = Path(path)
    full = path.resolve()
    data = root / "data"
    own = data / "processed" / "frontier" / "soundprint"
    if inside(full, root / "docs" / "showcase" / "results.json"):
        raise SoundprintError("soundprint never writes docs/showcase/results.json: give another path")
    if inside(full, data / "raw"):
        raise SoundprintError(f"{path} is inside data/raw, where soundprint never writes: give another path")
    if inside(full, data / "processed"):
        if not inside(full, own):
            raise SoundprintError(f"{path} is inside data/processed but not in data/processed/frontier/soundprint, "
                                  "the only folder there soundprint writes to: give another path")
        if full.exists() or path.exists() or path.is_symlink() or _exists_any_case(full, own):
            raise SoundprintError(f"{path} already exists, and soundprint never overwrites a file in "
                                  "data/processed/frontier/soundprint: give a new name")
    full.parent.mkdir(parents=True, exist_ok=True)
    full.write_text(json.dumps(plain(payload), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return full


__all__ = ["FRONTIER_DIR", "LABEL_SOURCES", "REPORT_DIR", "RealData", "check_session_name", "inside", "label_file",
           "plain", "read_labels", "real_hits", "session_exists", "write_json"]
