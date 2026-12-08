"""All of synthview's file reading and writing, behind two guards. Owner: aryan.

Write guard (check_out_path, write_new). Nothing is ever written under data/raw/ or data/processed/ except the
package's own folder data/processed/frontier/synthview/. The guard:
- resolves every path, symlinks included (the final file too), and refuses a path that already exists, even as a
  dangling link; files are opened with O_CREAT | O_EXCL | O_NOFOLLOW, so nothing is overwritten;
- refuses when the own folder itself resolves somewhere other than its written path (a symlinked own folder);
- compares the allow-list (the own folder) exactly, without case folding, both as written and as resolved;
- uses case folding only for the deny checks (data/raw, any "trials" part, results.json), because aryan's Mac
  disk is case-insensitive;
- refuses ".." anywhere in a path.

Read guard (session_folder, safe_file). Real data is read only from data sessions (names whose role is "data",
measure/session_name.py): data/processed/sessions/<name>/ and data/raw/sessions/<name>/. Every folder and file is
resolved before it is opened: the folder must sit directly in the resolved sessions folder under its own name,
every file must resolve to exactly its own place inside that folder (no symlink anywhere on the way), and no
resolved part may be "trials" in any case. A sessions base that is, or resolves into, a trials folder is refused
before anything lists it (check_base). synthview never opens data/processed/trials/, and it never hands a
path to another package's reader without checking it first: hits.parquet is read with coach.hits.read_parquet
(not load_table, which opens session.yaml itself), session.yaml with yaml.safe_load, and clips with
cv2.VideoCapture, each on a checked path.
"""

from __future__ import annotations

import json
import os
import zlib
from pathlib import Path
from typing import Any, Iterator

import numpy as np

from coach.hits import PROCESSED_SESSIONS, RAW_SESSIONS, REPO_ROOT
from measure.session_name import role_of
from synthview.encoder import ContractError, FeatureSet, check_contract

DATA = REPO_ROOT / "data"
OWN = DATA / "processed" / "frontier" / "synthview"  # git-ignored; the only place under data/ ever written


class SynthviewInputError(ValueError):
    """Input synthview can't use (a refused path, a damaged file, a missing folder); validate exits 2 on it."""


# ---- the write guard ---------------------------------------------------------------------------------------

def _absolute(path: Path | str) -> Path:
    p = Path(path)
    if any(part == ".." for part in p.parts):
        raise SynthviewInputError(f"refusing {p}: '..' is not allowed in an output path")
    return p if p.is_absolute() else Path.cwd() / p


def _fold(p: Path) -> tuple[str, ...]:
    return tuple(part.casefold() for part in p.parts)


def _under_folded(p: Path, base: Path) -> bool:
    a, b = _fold(p), _fold(base)
    return a[:len(b)] == b


def _under_exact(p: Path, base: Path) -> bool:
    return p.parts[:len(base.parts)] == base.parts


def _denied(p: Path, root: Path) -> str | None:
    """Why p (written or resolved) is refused by the deny checks, which fold case; None when it is not."""
    if "trials" in _fold(p):
        return "it is inside a trials folder (the blind trials' secret order)"
    if _under_folded(p, root / "data" / "raw"):
        return "it is under data/raw/, which is never written"
    if p.name.casefold() == "results.json":
        return "results.json is written only by the repo's own scripts"
    return None


def own_folder(root: Path = REPO_ROOT) -> Path:
    return root / "data" / "processed" / "frontier" / "synthview"


def check_out_path(path: Path | str, root: Path = REPO_ROOT) -> Path:
    """The absolute path to write, or SynthviewInputError saying why it is refused. Nothing is created."""
    p = _absolute(path)
    root = Path(root)
    if os.path.lexists(p):
        raise SynthviewInputError(f"refusing {p}: it already exists, and synthview never overwrites a file")
    resolved = p.resolve()
    for q in (p, resolved):
        why = _denied(q, root)
        if why:
            raise SynthviewInputError(f"refusing {p}: {why}")
    data = root / "data"
    if _under_folded(p, data) or _under_folded(resolved, data):
        own = own_folder(root)
        if own.resolve() != own:
            raise SynthviewInputError(f"refusing {p}: the package's own folder {own} resolves to {own.resolve()}, "
                                      "somewhere other than its written path (a symlink?)")
        if not (_under_exact(p, own) and _under_exact(resolved, own)):
            raise SynthviewInputError(f"refusing {p}: under data/ synthview writes only inside {own} (exactly that "
                                      "spelling); give --json a path there or outside data/")
    return p


def _open_new(path: Path, root: Path) -> int:
    p = check_out_path(path, root)
    p.parent.mkdir(parents=True, exist_ok=True)
    p = check_out_path(p, root)  # again, after the folders exist
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    try:
        return os.open(p, flags, 0o644)
    except FileExistsError as exc:
        raise SynthviewInputError(f"refusing {p}: it appeared while writing; nothing was overwritten") from exc


def write_new(path: Path | str, data: bytes, root: Path = REPO_ROOT) -> Path:
    """Write bytes to a new file that passes the write guard."""
    fd = _open_new(Path(path), root)
    with os.fdopen(fd, "wb") as fh:
        fh.write(data)
    return _absolute(path)


def write_json_new(path: Path | str, obj: Any, root: Path = REPO_ROOT) -> Path:
    return write_new(path, (json.dumps(obj, indent=1, default=_plain) + "\n").encode("utf-8"), root)


def write_features(folder: Path | str, stem: str, fs: FeatureSet, root: Path = REPO_ROOT) -> tuple[Path, Path]:
    """The contract on disk: <stem>.npy (frames x dims, float16) and <stem>.json. Both new files, both guarded."""
    check_contract(fs)
    if not stem or any(c in stem for c in "/\\") or ".." in stem:
        raise SynthviewInputError(f"bad feature file name {stem!r}")
    folder = Path(folder)
    npy, js = folder / f"{stem}.npy", folder / f"{stem}.json"
    check_out_path(npy, root)
    check_out_path(js, root)
    import io as _io

    buf = _io.BytesIO()
    np.save(buf, fs.features, allow_pickle=False)
    write_new(npy, buf.getvalue(), root)
    write_json_new(js, fs.meta, root)
    return npy, js


def _plain(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return str(value)


# ---- the read guard ----------------------------------------------------------------------------------------

def check_session_name(name: Any) -> str:
    """A data session's name, or SynthviewInputError. Trial sessions and odd names are refused."""
    if not isinstance(name, str) or not name or name != name.strip():
        raise SynthviewInputError(f"bad session name {name!r}")
    if any(c in name for c in "/\\\0") or ".." in name or "trial" in name.casefold():
        raise SynthviewInputError(f"refusing session {name!r}: only data sessions are read, never a trial")
    if role_of(name) != "data":
        raise SynthviewInputError(f"refusing session {name!r}: its role is not 'data' (measure/session_name.py)")
    return name


def _no_trials(p: Path, what: str) -> None:
    if "trials" in _fold(p):
        raise SynthviewInputError(f"refusing {what} {p}: it leads into a trials folder")


def check_base(base: Path | str, what: str = "sessions folder") -> Path:
    """A sessions base (processed or raw), refused before anything looks inside it when it is, or resolves into,
    a trials folder in any case. Only lstat and readlink run here; nothing in the base is listed or opened."""
    base = Path(base)
    if "trials" in _fold(base) or "trials" in _fold(base.resolve()):
        raise SynthviewInputError(f"refusing {what} {base}: it is, or leads into, a trials folder")
    return base


def session_folder(base: Path | str, name: str) -> Path:
    """The resolved folder base/name, which must sit directly in the resolved base under its own name."""
    name = check_session_name(name)
    base = check_base(base)
    if not base.is_dir():
        raise SynthviewInputError(f"no sessions folder at {base}")
    rb = base.resolve()
    _no_trials(rb, "sessions folder")
    folder = base / name
    if folder.is_symlink():
        raise SynthviewInputError(f"refusing {folder}: the session folder is a symlink")
    if not folder.is_dir():
        raise SynthviewInputError(f"no session folder {folder}")
    rf = folder.resolve()
    _no_trials(rf, "session folder")
    if rf.parent != rb or rf.name != name:
        raise SynthviewInputError(f"refusing {folder}: it resolves to {rf}, outside {rb}")
    return rf


def safe_file(folder: Path, rel: str) -> Path:
    """folder/rel resolved, refused unless it is a regular file at exactly that place (no symlink on the way)."""
    parts = Path(rel).parts
    if not parts or Path(rel).is_absolute() or any(p in ("..", ".", "") for p in parts):
        raise SynthviewInputError(f"bad file name {rel!r}")
    p = Path(folder)
    for part in parts:
        p = p / part
        if p.is_symlink():
            raise SynthviewInputError(f"refusing {p}: it is a symlink")
    rp = p.resolve()
    _no_trials(rp, "file")
    if rp != Path(folder).resolve().joinpath(*parts):
        raise SynthviewInputError(f"refusing {p}: it resolves to {rp}, not to its own place")
    if not rp.is_file():
        raise SynthviewInputError(f"no file {p}")
    return rp


def data_sessions(base: Path | str = PROCESSED_SESSIONS) -> list[str]:
    """Data session names in base that have a hits.parquet, oldest first; trial and odd names never listed."""
    base = check_base(base)  # before any listing: a trials base is refused, never listed
    if not base.is_dir():
        return []
    out = []
    for p in sorted(base.iterdir()):
        try:
            folder = session_folder(base, p.name)
            safe_file(folder, "hits.parquet")
        except SynthviewInputError:
            continue
        out.append(p.name)
    return out


def read_hits(name: str, sessions_dir: Path | str = PROCESSED_SESSIONS) -> list[dict[str, Any]]:
    """A data session's hit table rows, through the read guard."""
    from coach.hits import HitTableError, check_columns, read_parquet

    folder = session_folder(sessions_dir, name)
    path = safe_file(folder, "hits.parquet")
    try:
        rows = read_parquet(path)
        check_columns(rows, str(path))
    except (HitTableError, OSError, ValueError, TypeError, KeyError) as exc:
        raise SynthviewInputError(f"the hit table {path} could not be read: {exc}") from exc
    except Exception as exc:  # pyarrow raises its own errors for a damaged file
        raise SynthviewInputError(f"the hit table {path} is damaged: {type(exc).__name__}: {exc}") from exc
    return rows


def read_session_yaml(name: str, raw_dir: Path | str = RAW_SESSIONS) -> dict[str, Any]:
    """session.yaml of a data session's raw folder (empty when it has none), through the read guard."""
    import yaml

    folder = session_folder(raw_dir, name)
    p = folder / "session.yaml"
    if not os.path.lexists(p):
        return {}
    path = safe_file(folder, "session.yaml")
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (yaml.YAMLError, OSError, UnicodeDecodeError) as exc:
        raise SynthviewInputError(f"{path} could not be read: {exc}") from exc
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise SynthviewInputError(f"{path} must hold a mapping at the top level")
    return data


def clip_path(name: str, clip: Any, raw_dir: Path | str = RAW_SESSIONS) -> Path:
    """A clip in data/raw/sessions/<name>/phone/, through the read guard."""
    if not isinstance(clip, str) or not clip or any(c in clip for c in "/\\\0") or clip.startswith("."):
        raise SynthviewInputError(f"bad clip name {clip!r} in the hit table")
    return safe_file(session_folder(raw_dir, name), f"phone/{clip}")


def clip_if_here(name: str, clip: Any, raw_dir: Path | str = RAW_SESSIONS) -> Path | None:
    """The checked clip path, or None when this machine has no raw folder for the session or no such clip.
    A refused path (a symlink, a link into trials, a bad name) raises SynthviewInputError instead."""
    name = check_session_name(name)
    if not isinstance(clip, str) or not clip or any(c in clip for c in "/\\\0") or clip.startswith("."):
        raise SynthviewInputError(f"bad clip name {clip!r} in the hit table")
    if not os.path.lexists(check_base(raw_dir, "raw sessions folder") / name):
        return None
    folder = session_folder(raw_dir, name)
    phone = folder / "phone"
    if phone.is_symlink():
        raise SynthviewInputError(f"refusing {phone}: the phone folder is a symlink")
    if not os.path.lexists(phone / clip):
        return None
    return safe_file(folder, f"phone/{clip}")


def clip_frame_count(path: Path) -> int:
    """The checked clip's frame count from its header; SynthviewInputError when it can't be opened or reads 0."""
    import cv2

    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise SynthviewInputError(f"{path.name} could not be opened as a video")
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    finally:
        cap.release()
    if count <= 0:
        raise SynthviewInputError(f"{path.name}: its frame count reads 0, so no window can be placed in it")
    return count


def read_windows(path: Path, starts: list[int], n: int,
                 size: tuple[int, int] = (640, 360)) -> Iterator[tuple[int, np.ndarray]]:
    """(start, frames) for every window [start, start + n) of one checked clip, each (n, h, w, 3) uint8 BGR shrunk
    to `size`, in order of start. The clip is decoded in order from frame 0 in one pass and never seeks: grab()
    for each frame outside every window, read() for each frame inside one. So window frame i is index start + i
    of the same ordered frame table measure's index_of uses (measure.body.pose_clip reads the same way). A seek
    with CAP_PROP_POS_FRAMES can land frames off on a clip with dropped frames."""
    import cv2

    want = sorted({int(s) for s in starts})
    if not want:
        return
    if want[0] < 0:
        raise SynthviewInputError(f"{path.name}: a window starts before the clip")
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise SynthviewInputError(f"{path.name} could not be opened as a video")
        if int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0) <= 0:
            raise SynthviewInputError(f"{path.name}: its frame count reads 0, so no window can be placed in it")
        need = {i for s in want for i in range(s, s + n)}
        held: dict[int, np.ndarray] = {}
        pending = list(want)
        for i in range(max(need) + 1):
            if i in need:
                ok, frame = cap.read()
                if not ok or frame is None or getattr(frame, "ndim", 0) != 3:
                    raise SynthviewInputError(f"{path.name}: frame {i} could not be read")
                held[i] = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
            elif not cap.grab():
                raise SynthviewInputError(f"{path.name}: frame {i} could not be read")
            while pending and pending[0] + n - 1 == i:
                s0 = pending.pop(0)
                window = np.stack([held[j] for j in range(s0, s0 + n)])
                low = pending[0] if pending else i + 1
                for j in [j for j in held if j < low]:
                    del held[j]
                yield s0, window
    finally:
        cap.release()


def read_window(path: Path, start: int, n: int, size: tuple[int, int] = (640, 360)) -> np.ndarray:
    """n frames from frame `start` of a checked clip, read in order from frame 0 (read_windows), never a seek."""
    gen = read_windows(path, [start], n, size)
    try:
        return next(gen)[1]
    except StopIteration as exc:  # pragma: no cover - read_windows yields one window or raises
        raise SynthviewInputError(f"{path.name}: no frames read") from exc
    finally:
        gen.close()


def window_start(hit_id: str, contact_frame: int, lo: int, hi: int) -> tuple[int, int]:
    """(first frame, place of contact inside the window): the place is fixed per hit by a checksum of its id,
    uniform over [lo, hi), so the head never sees the sound's frame at one fixed place."""
    place = lo + zlib.crc32(str(hit_id).encode("utf-8")) % (hi - lo)
    return int(contact_frame) - place, place


def read_features(folder: Path | str, stem: str, root: Path = REPO_ROOT) -> FeatureSet:
    """A contract pair <stem>.npy / <stem>.json from inside the package's own folder, through the read guard."""
    folder = Path(folder)
    own = own_folder(root)
    if not _under_exact(folder.resolve(), own) or own.resolve() != own:
        raise SynthviewInputError(f"features are read only from inside {own}")
    npy, js = safe_file(folder, f"{stem}.npy"), safe_file(folder, f"{stem}.json")
    try:
        X = np.load(npy, allow_pickle=False)
        meta = json.loads(js.read_text(encoding="utf-8"))
        if not isinstance(meta, dict):
            raise ContractError("the feature JSON must hold a mapping")
        return check_contract(FeatureSet(features=X, meta=meta))
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        raise SynthviewInputError(f"features {npy.name} could not be read: {exc}") from exc


__all__ = ["DATA", "OWN", "SynthviewInputError", "check_base", "check_out_path", "check_session_name",
           "clip_frame_count", "clip_if_here", "clip_path", "data_sessions", "own_folder", "read_features",
           "read_hits", "read_session_yaml", "read_window", "read_windows", "safe_file", "session_folder",
           "window_start", "write_features", "write_json_new", "write_new"]
