"""Every file bowltarget reads or writes, and the paths it refuses. Owner: aryan.

The rules are serve's (services/serve/io.py, copied with credit because nothing outside serve may import it):

Reads (read only): session.yaml, a clip's frames (OpenCV), the label page's append-only click log (jsonl) or a labels
snapshot (json), and optional per-delivery files: radar readings and body or watch measures (csv or json).

Writes: only new files, under a folder given with --out (default data/processed/frontier/bowltarget/, which git
ignores). Writing under data/raw, data/processed/trials or docs/showcase is refused, and so is any other place under
data/processed outside data/processed/frontier/. Anything under data/processed/trials is never opened, not even to
read. Paths are resolved (symlinks, case) before the check. A file is never overwritten: each output is created with
O_EXCL under a new name. The label page's click log (<out>/labels/<session>.jsonl) is the one file bowltarget
appends to, never through a symlink.
"""

from __future__ import annotations

import csv
import json
import math
import os
import re
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[2]
DEFAULT_OUT = REPO / "data" / "processed" / "frontier" / "bowltarget"
NO_WRITE = ("data/raw", "data/processed/trials", "docs/showcase")
NO_READ = ("data/processed/trials",)
SESSION_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


class BowlError(ValueError):
    """Anything bowltarget refuses to do; the message says what to fix (command-line exit code 2)."""


class UnsafePathError(BowlError):
    """A path bowltarget must never read or write."""


def _norm(path: str | Path) -> str:
    return Path(path).expanduser().resolve().as_posix().lower() + "/"


def check_read(path: str | Path) -> Path:
    posix = _norm(path)
    for bad in NO_READ:
        if f"/{bad}/" in posix:
            raise UnsafePathError(f"bowltarget never opens anything under {bad} (the blind trials' files)")
    p = Path(path).expanduser()
    if not p.exists():
        raise BowlError(f"{p} does not exist: check the path")
    return p


def check_file(path: str | Path) -> Path:
    p = check_read(path)
    if not p.is_file():
        raise BowlError(f"{p} is a folder, not a file: give the file itself")
    return p


def check_session(name: Any) -> str:
    """A session name that is safe as a file name: letters, digits, '.', '_' and '-', 1 to 64 long."""
    if not isinstance(name, str) or not SESSION_RE.match(name) or ".." in name:
        raise BowlError(f"--session {name!r}: use 1 to 64 letters, digits, '.', '_' or '-', starting with a letter or "
                        "digit, such as nets-2026-12-20")
    return name


def check_out(path: str | Path) -> Path:
    posix = _norm(path)
    for bad in NO_WRITE:
        if f"/{bad}/" in posix:
            raise UnsafePathError(f"bowltarget never writes under {bad}: give --out a folder outside it, such as "
                                  f"{DEFAULT_OUT}")
    if "/data/processed/" in posix and "/data/processed/frontier/" not in posix:
        raise UnsafePathError("under data/processed, bowltarget writes only inside data/processed/frontier/")
    return Path(path).expanduser().resolve()


def out_folder(out: str | Path | None) -> Path:
    d = check_out(out if out is not None else DEFAULT_OUT)
    if d.suffix:
        raise BowlError(f"--out is a folder, not a file ({d.name})")
    return d


def session_log(out: Path, session: str) -> Path:
    """<out>/labels/<session>.jsonl, refused unless it lies inside out."""
    log = Path(out) / "labels" / f"{check_session(session)}.jsonl"
    root = Path(out).expanduser().resolve()
    if root not in log.resolve().parents:
        raise UnsafePathError(f"the click log {log} would fall outside --out {root}: choose another --session")
    return log


def new_name(folder: Path, stem: str, suffix: str) -> Path:
    """folder/stem.suffix, or stem_2, stem_3, ... when it exists (never an overwrite)."""
    p = folder / f"{stem}{suffix}"
    k = 2
    while p.exists() or p.is_symlink():
        p = folder / f"{stem}_{k}{suffix}"
        k += 1
    return p


def plain(value: Any) -> Any:
    """JSON-safe copy: numpy to Python, non-finite floats to None."""
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return plain(value.tolist())
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(float(value)) else None
    return value


def _create(path: Path, text: str) -> Path:
    given = Path(path).expanduser()
    if given.is_symlink():
        raise UnsafePathError(f"{given} is a symlink: bowltarget writes only new, plain files")
    p = check_out(given)
    p.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    except FileExistsError as exc:
        raise BowlError(f"{p} exists: bowltarget never overwrites a file; choose a new path") from exc
    with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
        f.write(text)
    return p


def write_json(path: str | Path, report: dict[str, Any]) -> Path:
    """A labelled, report-only JSON file, created new."""
    if report.get("report_only") is not True or not report.get("label"):
        raise BowlError("a bowltarget output must carry \"report_only\": true and a label before it is written")
    return _create(Path(path), json.dumps(plain(report), indent=1, allow_nan=False) + "\n")


def write_text(path: str | Path, text: str) -> Path:
    return _create(Path(path), text)


def stamp(report: dict[str, Any], label: str) -> dict[str, Any]:
    """The report with its label and "report_only": true set (a new dict)."""
    return dict(report, label=label, report_only=True)


# ---- reading ------------------------------------------------------------------------------------------------

def read_json(path: str | Path) -> Any:
    p = check_file(path)
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise BowlError(f"{p} is not valid JSON ({exc})") from exc


def read_yaml(path: str | Path) -> dict[str, Any]:
    import yaml

    p = check_file(path)
    try:
        data = yaml.safe_load(p.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, yaml.YAMLError) as exc:
        raise BowlError(f"{p} is not readable YAML ({exc})") from exc
    if not isinstance(data, dict):
        raise BowlError(f"{p}: expected a mapping at the top")
    return data


def session_yaml(folder: str | Path) -> tuple[Path, dict[str, Any]]:
    """(path, contents) of session.yaml in a raw session folder (or the file itself)."""
    p = Path(folder).expanduser()
    p = p / "session.yaml" if p.is_dir() else p
    if not p.is_file():
        raise BowlError(f"no session.yaml at {p}: give the raw session folder that holds it")
    return p, read_yaml(p)


def read_log(path: str | Path) -> list[dict[str, Any]]:
    """The label page's click log: one JSON record per line, bad lines skipped."""
    p = check_file(path)
    try:
        text = p.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise BowlError(f"{p} is not a text click log ({exc})") from exc
    out = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(rec, dict):
            out.append(rec)
    return out


def append_record(path: Path, record: dict[str, Any]) -> None:
    """Append one record to the label page's own click log, never through a symlink, only to a .jsonl file."""
    given = Path(path).expanduser()
    if given.suffix.lower() != ".jsonl":
        raise UnsafePathError(f"{given}: bowltarget appends only to its own .jsonl click log")
    if given.is_symlink():
        raise UnsafePathError(f"{given} is a symlink: bowltarget never appends through a symlink")
    p = check_out(given)
    if p.exists() and not p.is_file():
        raise UnsafePathError(f"{p} is not a plain file: give another --session")
    p.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_WRONLY | os.O_APPEND | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(given, flags, 0o644)
    except OSError as exc:
        raise UnsafePathError(f"{given} cannot be appended to safely ({exc})") from exc
    with os.fdopen(fd, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(plain(record)) + "\n")


def read_rows(path: str | Path) -> tuple[list[dict[str, Any]], str | None]:
    """Per-delivery rows from a csv or a json file (a list, or {"label": ..., "deliveries": list or map}), each
    with delivery_id; and the file's own label (MOCK or MEASURED) when it says one."""
    p = check_file(path)
    label = None
    if p.suffix.lower() == ".json":
        data = read_json(p)
        if isinstance(data, dict):
            label = data.get("label") if isinstance(data.get("label"), str) else None
            data = data.get("deliveries", data)
        if isinstance(data, dict):
            data = [dict(v, delivery_id=k) for k, v in data.items() if isinstance(v, dict)]
        rows = data
    else:
        try:
            rows = list(csv.DictReader(p.read_text(encoding="utf-8").splitlines()))
        except (UnicodeDecodeError, csv.Error) as exc:
            raise BowlError(f"{p} is not a readable csv ({exc})") from exc
    if not isinstance(rows, list) or not all(isinstance(r, dict) and r.get("delivery_id") for r in rows):
        raise BowlError(f"{p}: each row needs a delivery_id (such as d001) and its numbers")
    ids = [str(r["delivery_id"]) for r in rows]
    if len(set(ids)) != len(ids):
        raise BowlError(f"{p}: a delivery_id appears twice; keep one row per delivery")
    return rows, label


# ---- video --------------------------------------------------------------------------------------------------

def video_info(path: str | Path) -> dict[str, Any]:
    import cv2

    p = check_read(path)
    cap = cv2.VideoCapture(str(p))
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    finally:
        cap.release()
    if not (fps > 0 and n > 0 and w > 0 and h > 0):
        raise BowlError(f"{p}: OpenCV cannot read this video (fps {fps}, {n} frames, {w}x{h})")
    return {"fps": fps, "n_frames": n, "size": [w, h], "clip": str(p)}


class VideoFrames:
    """Frames of one clip by index, read in order when the next frame is asked for (seeking HEVC is slow)."""

    def __init__(self, path: str | Path):
        import cv2

        self.info = video_info(path)
        self._cv2 = cv2
        self._cap = cv2.VideoCapture(str(check_read(path)))
        self._next = 0

    def frame(self, i: int) -> np.ndarray:
        if not 0 <= i < self.info["n_frames"]:
            raise BowlError(f"frame {i} is outside the clip (0 to {self.info['n_frames'] - 1})")
        if i != self._next:
            self._cap.set(self._cv2.CAP_PROP_POS_FRAMES, i)
        ok, img = self._cap.read()
        if not ok:
            raise BowlError(f"frame {i} could not be decoded")
        self._next = i + 1
        return img

    def close(self) -> None:
        self._cap.release()


__all__ = ["BowlError", "DEFAULT_OUT", "UnsafePathError", "append_record", "check_out", "check_session",
           "new_name", "out_folder", "plain", "read_json", "read_log", "read_rows", "read_yaml", "session_log",
           "session_yaml", "stamp", "write_json", "write_text", "VideoFrames"]
