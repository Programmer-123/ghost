"""Every file the feasible package reads or writes. Owner: aryan.

Reads, never writes: the committed swing files (COMMITTED_SWINGS, the ones the mechanics package also reads), and
the swing files of a built data session, data/processed/sessions/<date>-data.../swings/<hit_id>.json, only for the
hits coach.hits.load_table keeps (one player's rows, never a reference player's). Before anything inside a session
is opened, its name must have the role data (measure/session_name.py), contain no "..", and its folder, resolved
through every symlink, must sit directly in the resolved sessions folder and have the role data too. Each swing
file is resolved the same way and must sit directly in that folder's swings/. The session's hits.parquet must not
be a symlink and must resolve directly inside the session's own folder, checked before coach.hits.load_table opens
it (data_sessions skips such a session, session_swings refuses it). A session's body mass is read from
data/raw/sessions/<name>/session.yaml (body_mass_kg) when it is there; otherwise the mass is ASSUMED.

Writes: one JSON report, only where --json points. The guard resolves the path through every symlink (the final
file included). The deny checks fold letter case (aryan's Mac disk ignores it): nothing under the repo's data/
folder, and nothing under docs/showcase. The one allowed folder under data/, data/processed/frontier/feasible/
(the default), is compared exactly, without folding, against the resolved path, and is refused outright when it
or a folder above it inside data/processed is a symlink (own_dir(root).resolve() must equal own_dir(root)). The
file is created with O_CREAT | O_EXCL | O_NOFOLLOW, so an existing file is never overwritten.
"""

from __future__ import annotations

import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from coach.hits import PROCESSED_SESSIONS, REPO_ROOT, HitTableError, load_table
from feasible.core import REPORT_ONLY, FeasibleError, SwingInputError
from measure.hit_files import swing_path
from measure.session_name import role_of
from physics.metrics import contact_frame
from physics.skeleton import swing_hand, to_array

COMMITTED_SWINGS = ("public/swings/swing_fh_over_rotation.json", "public/swings/swing_2116_bh_stereo.json",
                    "data/samples/swing_sample.json")
RAW_SESSIONS = REPO_ROOT / "data" / "raw" / "sessions"
OWN_DIR_PARTS = ("frontier", "feasible")
EVEN_TOLERANCE = 0.05  # frame gaps may differ from their median by this share and still count as evenly spaced


class WriteRefused(FeasibleError):
    """A report may not be written where it was asked to go."""


def own_dir(root: Path = REPO_ROOT) -> Path:
    """The only folder under data/ this package writes in: (root/data/processed).resolve()/frontier/feasible."""
    return (Path(root) / "data" / "processed").resolve().joinpath(*OWN_DIR_PARTS)


def default_report(mode: str, root: Path = REPO_ROOT) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    return own_dir(root) / f"validate_{mode}-{stamp}.json"


def _fold(p: Path) -> str:
    return os.path.normcase(str(p)).casefold().rstrip(os.sep)


def _inside_exact(full: Path, folder: Path) -> bool:
    """Is `full` the folder or inside it, comparing the path exactly as written (letter case counts)?"""
    return full == folder or folder in full.parents


def _under(full: Path, folder: Path) -> bool:
    """Is the resolved path `full` the folder or inside it, ignoring letter case? The folder is compared both as
    written and resolved."""
    f = _fold(full)
    for d in {Path(folder), Path(folder).resolve()}:
        d_ = _fold(d)
        if f == d_ or f.startswith(d_ + os.sep):
            return True
    return False


def check_json_path(path: str | Path, root: Path = REPO_ROOT) -> Path:
    """The resolved path a report may be written to, or WriteRefused. Run before any work starts."""
    p = Path(path)
    if str(path) == "" or p.name in ("", ".", ".."):
        raise WriteRefused(f"--json {path!r} names no file: give a file name such as report.json")
    full = p.resolve()  # follows every symlink that exists, the final file included
    if p.is_symlink() or full.exists() or os.path.lexists(p):
        raise WriteRefused(f"{path} already exists (or is a link): reports never overwrite anything; give a new path")
    data = Path(root) / "data"
    if _under(full, data):
        own = own_dir(root)
        if own.resolve() != own:
            raise WriteRefused(f"{own} is (or sits under) a symlink to {own.resolve()}: this package writes under "
                               "data/ only in its own real folder, never through a link; remove the link")
        if not _inside_exact(full, own):
            raise WriteRefused(f"{path} is under data/ but not under data/processed/frontier/feasible/ (exact "
                               "letter case), the only place under data/ this package writes: give another --json "
                               "path")
    if _under(full, Path(root) / "docs" / "showcase"):
        raise WriteRefused("this package never writes under docs/showcase: give another --json path")
    return full


def jsonable(x: Any) -> Any:
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return jsonable(x.tolist())
    if isinstance(x, (np.bool_, bool)):
        return bool(x)
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, (np.floating, float)):
        v = float(x)
        return v if math.isfinite(v) else None
    if isinstance(x, Path):
        return str(x)
    return x


def write_json(path: str | Path, payload: dict[str, Any], root: Path = REPO_ROOT) -> Path:
    """Write one report, after check_json_path, creating the file exclusively (never overwriting)."""
    if payload.get("report_only") is not REPORT_ONLY:
        raise WriteRefused('every output of this package carries "report_only": true; this one does not')
    full = check_json_path(path, root)
    full.parent.mkdir(parents=True, exist_ok=True)
    full = check_json_path(full, root)  # again: making the folders must not have opened a way out
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(full, flags, 0o644)
    except FileExistsError as exc:
        raise WriteRefused(f"{full} appeared while the report was being made; nothing was overwritten") from exc
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(jsonable(payload), f, indent=1, ensure_ascii=False)
        f.write("\n")
    return full


# ---- reading swings --------------------------------------------------------------------------------------------

def read_swing(path: str | Path) -> dict[str, Any]:
    """A Swing dict from a file, checked for the shape this package needs."""
    p = Path(path)
    if not p.is_file():
        raise SwingInputError(f"no swing file at {p}: check the path")
    try:
        swing = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise SwingInputError(f"the swing file {p} can't be read as JSON ({exc}): write it again") from exc
    check_swing(swing, str(p))
    return swing


def _finite3(v: Any) -> bool:
    return (isinstance(v, list) and len(v) == 3
            and all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) for x in v))


def check_swing(swing: Any, where: str) -> None:
    frames = swing.get("frames") if isinstance(swing, dict) else None
    if not isinstance(frames, list) or len(frames) < 2:
        raise SwingInputError(f"{where} has no frames: it is not a swing file, or it is damaged")
    if "metadata" in swing and swing["metadata"] is not None and not isinstance(swing["metadata"], dict):
        raise SwingInputError(f"metadata in {where} is not a mapping: the file is damaged")
    for i, f in enumerate(frames):
        for key in ("racketTip", "racketThroat"):
            if isinstance(f, dict) and f.get(key) is not None and not _finite3(f.get(key)):
                raise SwingInputError(f"{key} of frame {i} in {where} is neither null nor three finite numbers: the "
                                      "file is damaged")
        joints = f.get("joints") if isinstance(f, dict) else None
        if not isinstance(joints, list) or len(joints) != 33:
            raise SwingInputError(f"frame {i} of {where} does not hold 33 joints: the file is damaged")
        for k, j in enumerate(joints):
            if not _finite3(j):
                raise SwingInputError(f"joint {k} of frame {i} in {where} is not three finite numbers (a null or "
                                      "damaged joint): the file is damaged; a lost joint is written [0, 0, 0]")


def even_run(swing: dict[str, Any]) -> tuple[np.ndarray, float, int, str]:
    """(P, fps, contact, hand) of the swing's evenly spaced run: metadata.full_rate_frames when the file has it
    (a session's swing file), else the whole swing. Raises SwingInputError when the run is not evenly spaced."""
    check_swing(swing, str(swing.get("id", "the swing")))
    P_all = to_array(swing)
    hand = swing_hand(swing, P_all)
    meta = swing.get("metadata") if isinstance(swing.get("metadata"), dict) else {}
    n = len(swing["frames"])
    lo, hi = 0, n - 1
    run = meta.get("full_rate_frames")
    if isinstance(run, list) and len(run) == 2 and all(isinstance(v, int) for v in run):
        lo, hi = int(run[0]), int(run[1])
        if not 0 <= lo < hi < n:
            raise SwingInputError(f"{swing.get('id')}: metadata.full_rate_frames {run} is outside the swing's frames")
    try:
        c = contact_frame(swing, P_all, hand)
    except (ValueError, TypeError) as exc:
        raise SwingInputError(f"{swing.get('id')}: no contact frame ({exc})") from exc
    if not lo <= c <= hi:
        raise SwingInputError(f"{swing.get('id')}: the contact frame {c} is outside the evenly spaced run {lo}-{hi}")
    times = [f.get("t") for f in swing["frames"][lo:hi + 1]]
    if all(isinstance(t, (int, float)) and not isinstance(t, bool) for t in times):
        dt = np.diff(np.asarray(times, dtype=float))
        med = float(np.median(dt)) if len(dt) else 0.0
        if med <= 0 or np.any(np.abs(dt - med) > EVEN_TOLERANCE * med):
            raise SwingInputError(f"{swing.get('id')}: its frames are not evenly spaced in time, so no speed or "
                                  "acceleration can be filtered from them")
        fps = 1.0 / med
    else:
        fps = float(swing.get("fpsReal") or swing.get("fps") or 0.0)
        if not (math.isfinite(fps) and fps > 0):
            raise SwingInputError(f"{swing.get('id')}: no frame times and no fps")
    return P_all[lo:hi + 1], fps, c - lo, hand


def committed_swings(root: Path = REPO_ROOT) -> tuple[list[tuple[str, dict[str, Any]]], list[str]]:
    """([(path, swing)] one per swing id, [notes]): a file whose swing id was already read is skipped and noted."""
    out, notes, seen = [], [], set()
    for rel in COMMITTED_SWINGS:
        swing = read_swing(Path(root) / rel)
        sid = str(swing.get("id"))
        if sid in seen:
            notes.append(f"{rel} holds swing {sid}, already read from another file: counted once")
            continue
        seen.add(sid)
        out.append((rel, swing))
    return out, notes


# ---- sessions ----------------------------------------------------------------------------------------------------

def session_folder(name: str, sessions_dir: Path | None = None) -> Path:
    """The resolved folder of a data session, after every check in the module docstring. Opens nothing inside."""
    if not isinstance(name, str) or not name or name != name.strip() or ".." in name or "/" in name or \
            "\\" in name or "trial" in name.casefold():
        raise SwingInputError(f"{name!r} is not a data session's name (a trial's, a path, or empty); only "
                              "YYYY-MM-DD-data... sessions are read")
    if role_of(name) != "data":
        raise SwingInputError(f"{name!r} does not have the role data, so it is not read (never a trial's)")
    root = (PROCESSED_SESSIONS if sessions_dir is None else Path(sessions_dir)).resolve()
    folder = (root / name).resolve()
    if folder.parent != root or role_of(folder.name) != "data" or "trial" in folder.name.casefold():
        raise SwingInputError(f"{name!r} resolves to {folder}, which is not a data session directly inside "
                              f"{root}: refused (a link to another folder is never followed)")
    if not folder.is_dir():
        raise SwingInputError(f"no session folder {name!r} in {root}: build it with python -m measure.build")
    return folder


def hit_table_path(folder: Path, name: str) -> Path:
    """<folder>/hits.parquet, refused when it is a symlink or resolves outside the session's own folder. Run before
    coach.hits.load_table opens it."""
    hp = Path(folder) / "hits.parquet"
    if hp.is_symlink() or hp.resolve().parent != Path(folder):
        raise SwingInputError(f"the hit table of {name} is a symlink or resolves outside {folder}: refused (a link "
                              "is never followed, so a trial's table can't be read through it)")
    return hp


def data_sessions(sessions_dir: Path | None = None) -> list[str]:
    """Names of the data sessions with a hits.parquet, oldest first. Names are filtered before any folder is
    looked inside, and every name passes session_folder first."""
    root = PROCESSED_SESSIONS if sessions_dir is None else Path(sessions_dir)
    if not root.is_dir():
        return []
    names = sorted(n for n in os.listdir(root) if role_of(n) == "data" and "trial" not in n.casefold())
    out = []
    for n in names:
        try:
            folder = session_folder(n, sessions_dir)
            hp = hit_table_path(folder, n)
        except SwingInputError:
            continue
        if hp.is_file():
            out.append(n)
    return out


def session_swings(name: str, sessions_dir: Path | None = None) -> tuple[list[tuple[str, dict[str, Any]]], int]:
    """([(hit_id, swing)] of the player's hits that have a swing file, rows in the table). Read only."""
    folder = session_folder(name, sessions_dir)
    root = folder.parent
    hit_table_path(folder, name)
    try:
        table = load_table(folder.name, sessions_dir=root)
    except (HitTableError, OSError, ValueError, yaml.YAMLError) as exc:
        raise SwingInputError(f"can't read the hit table of {name}: {exc}") from exc
    swings_dir = (folder / "swings").resolve()
    out = []
    for row in table.rows:
        hid = row.get("hit_id")
        if not isinstance(hid, str) or not hid:
            continue
        p = swing_path(folder.name, hid, root)
        full = p.resolve()
        if full.parent != swings_dir or not _under(full, folder):
            raise SwingInputError(f"the swing file of hit {hid} resolves outside {name}/swings: refused")
        if full.is_file():
            out.append((hid, read_swing(full)))
    return out, len(table.rows)


def session_mass(name: str, raw_dir: Path | None = None) -> float | None:
    """body_mass_kg from data/raw/sessions/<name>/session.yaml when it is there (read only), else None."""
    if role_of(name) != "data" or ".." in name:
        raise SwingInputError(f"{name!r} is not a data session's name")
    root = (RAW_SESSIONS if raw_dir is None else Path(raw_dir)).resolve()
    p = (root / name / "session.yaml").resolve()
    if p.parent.parent != root:
        raise SwingInputError(f"{name}/session.yaml resolves outside {root}: refused")
    if not p.is_file():
        return None
    try:
        info = yaml.safe_load(p.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as exc:
        raise SwingInputError(f"{p} can't be read as YAML ({exc}): fix the file") from exc
    if info is None:
        return None
    if not isinstance(info, dict):
        raise SwingInputError(f"{p} must hold a YAML mapping")
    m = info.get("body_mass_kg")
    if m is None:
        return None
    if not isinstance(m, (int, float)) or isinstance(m, bool) or not 20 <= float(m) <= 250:
        raise SwingInputError(f"body_mass_kg in {p} must be a number of kilograms between 20 and 250, got {m!r}")
    return float(m)


__all__ = ["COMMITTED_SWINGS", "WriteRefused", "check_json_path", "check_swing", "committed_swings", "data_sessions",
           "default_report", "even_run", "hit_table_path", "jsonable", "own_dir", "read_swing", "session_folder",
           "session_mass", "session_swings", "write_json"]
