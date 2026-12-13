"""Every file serve reads or writes, and the paths it refuses. Owner: aryan.

Reads (read only): a clip's frames (OpenCV), the label page's append-only click log (jsonl) or a labels snapshot
(json), a calibration, a pose file, a serve table, a damp-ball tape sheet (csv or json), a watch export (through
wrist.load.load_recording, the repo's own reader for Sensor Logger and GhostCapture watch exports) and a sync.json
written by `python -m sync.run`.

Writes: only new files, under a folder given with --out (default data/processed/frontier/serve/, which git
ignores). Writing under data/raw, data/processed/trials or docs/showcase is refused, and so is any other place
under data/processed outside data/processed/frontier/. Anything under data/processed/trials is never opened,
not even to read (it holds the blind trials' order). Paths are resolved (symlinks, case) before the check. A file
is never overwritten: each output is created with O_EXCL, and a path that exists or is a symlink is refused. The
label page's click log (<out>/labels/<session>.jsonl, the session name checked by check_session) is the one file
serve appends to. It is never appended through a symlink, and a log that already exists is appended to only when
it is a serve click log for the same clip (labelpage.Labeller checks its meta line).
"""

from __future__ import annotations

import csv
import io as _io
import json
import math
import os
import re
from pathlib import Path
from typing import Any

import numpy as np

from serve.errors import BadInputError, UnsafePathError

REPO = Path(__file__).resolve().parents[2]
DEFAULT_OUT = REPO / "data" / "processed" / "frontier" / "serve"
NO_WRITE = ("data/raw", "data/processed/trials", "docs/showcase")
NO_READ = ("data/processed/trials",)
SESSION_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


def _norm(path: str | Path) -> str:
    return Path(path).expanduser().resolve().as_posix().lower() + "/"


def check_read(path: str | Path) -> Path:
    """The path, unless it lies under data/processed/trials (never opened) or does not exist."""
    posix = _norm(path)
    for bad in NO_READ:
        if f"/{bad}/" in posix:
            raise UnsafePathError(f"serve never opens anything under {bad} (the blind trials' files): give a file "
                                  "from your serve session instead")
    p = Path(path).expanduser()
    if not p.exists():
        raise BadInputError(f"{p} does not exist: check the path")
    return p


def check_file(path: str | Path) -> Path:
    """check_read, and the path must be a file (not a folder)."""
    p = check_read(path)
    if not p.is_file():
        raise BadInputError(f"{p} is a folder, not a file: give the file itself")
    return p


def check_session(name: Any) -> str:
    """A session name that is safe as a file name: letters, digits, '.', '_' and '-', 1 to 64 long."""
    if not isinstance(name, str) or not SESSION_RE.match(name) or ".." in name:
        raise BadInputError(f"--session {name!r}: use 1 to 64 letters, digits, '.', '_' or '-', starting with a letter "
                            "or digit, such as 2026-12-20")
    return name


def session_log(out: Path, session: str) -> Path:
    """<out>/labels/<session>.jsonl, refused unless it lies inside out."""
    log = Path(out) / "labels" / f"{check_session(session)}.jsonl"
    root = Path(out).expanduser().resolve()
    if root not in log.resolve().parents:
        raise UnsafePathError(f"the click log {log} would fall outside --out {root}: choose another --session")
    return log


def check_out(path: str | Path) -> Path:
    """The resolved path, unless it is somewhere serve must never write."""
    posix = _norm(path)
    for bad in NO_WRITE:
        if f"/{bad}/" in posix:
            raise UnsafePathError(f"serve never writes under {bad}: give --out a folder outside it, such as "
                                  f"{DEFAULT_OUT}")
    if "/data/processed/" in posix and "/data/processed/frontier/" not in posix:
        raise UnsafePathError("under data/processed, serve writes only inside data/processed/frontier/: choose a "
                              "folder there, or outside data/")
    return Path(path).expanduser().resolve()


def check_new_file(path: str | Path) -> Path:
    """The resolved path of a file serve is about to create; refused when it exists, is a symlink, or is unsafe."""
    given = Path(path).expanduser()
    if given.is_symlink():
        raise UnsafePathError(f"{given} is a symlink: serve writes only new, plain files; choose a new path")
    p = check_out(given)
    if given.exists() or p.exists():
        raise BadInputError(f"{p} exists: serve never overwrites a file; choose another --out folder or name")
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


def _create(p: Path, text: str) -> Path:
    p.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    except FileExistsError as exc:
        raise BadInputError(f"{p} exists: serve never overwrites a file; choose a new path") from exc
    with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
        f.write(text)
    return p


def write_json(path: str | Path, report: dict[str, Any]) -> Path:
    """A labelled, report-only JSON file, created new."""
    if report.get("report_only") is not True or not report.get("label"):
        raise BadInputError("a serve output must carry \"report_only\": true and a label before it is written")
    p = check_new_file(path)
    return _create(p, json.dumps(plain(report), indent=1, allow_nan=False) + "\n")


def write_text(path: str | Path, text: str) -> Path:
    """A markdown or csv file, created new. Markdown must say report only and carry a label."""
    p = check_new_file(path)
    if p.suffix.lower() == ".md" and ("report only" not in text.lower() or not any(
            w in text for w in ("MEASURED", "MOCK", "PREDICTED"))):
        raise BadInputError("a serve markdown report must say it is report only and carry a label")
    return _create(p, text)


def csv_text(rows: list[dict[str, Any]], columns: list[str]) -> str:
    buf = _io.StringIO()
    w = csv.writer(buf)
    w.writerow(columns)
    for r in rows:
        w.writerow(["" if r.get(c) is None else r.get(c) for c in columns])
    return buf.getvalue()


def out_folder(out: str | Path | None) -> Path:
    """The --out folder (default data/processed/frontier/serve/), checked; created when files are written."""
    d = check_out(out if out is not None else DEFAULT_OUT)
    if d.suffix:
        raise BadInputError(f"--out is a folder, not a file ({d.name})")
    return d


def new_name(folder: Path, stem: str, suffix: str) -> Path:
    """folder/stem.suffix, or stem_2, stem_3, ... when it exists (never an overwrite)."""
    p = folder / f"{stem}{suffix}"
    k = 2
    while p.exists() or p.is_symlink():
        p = folder / f"{stem}_{k}{suffix}"
        k += 1
    return p


# ---- reading ------------------------------------------------------------------------------------------------


def read_json(path: str | Path) -> Any:
    p = check_file(path)
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise BadInputError(f"{p} is not valid JSON ({exc}): give the file serve wrote") from exc


def read_log(path: str | Path) -> list[dict[str, Any]]:
    """The label page's click log: one JSON record per line, bad lines skipped."""
    p = check_file(path)
    out = []
    try:
        text = p.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise BadInputError(f"{p} is not a text click log ({exc}): give the label page's .jsonl") from exc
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
    """Append one record to the label page's own click log (the one file serve appends to), never through a
    symlink and never to anything but a .jsonl file."""
    given = Path(path).expanduser()
    if given.suffix.lower() != ".jsonl":
        raise UnsafePathError(f"{given}: serve appends only to its own .jsonl click log")
    if given.is_symlink():
        raise UnsafePathError(f"{given} is a symlink: serve never appends through a symlink; give another --session")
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


def read_tape(path: str | Path) -> list[dict[str, Any]]:
    """Tape-measured damp-ball marks: csv or json rows with serve_id and either from_centre_m and
    from_service_line_m (box coordinates: from the centre service line towards the sideline, and in front of the
    service line towards the net) or x_m and y_m (court coordinates). Each serve once, every number finite."""
    p = check_file(path)
    if p.suffix.lower() == ".json":
        data = read_json(p)
        rows = data.get("marks", data) if isinstance(data, dict) else data
    else:
        try:
            rows = list(csv.DictReader(p.read_text(encoding="utf-8").splitlines()))
        except (UnicodeDecodeError, csv.Error) as exc:
            raise BadInputError(f"{p} is not a readable csv ({exc})") from exc
    if not isinstance(rows, list) or not rows:
        raise BadInputError(f"{p}: no tape rows; each row needs serve_id and from_centre_m, from_service_line_m")
    out: list[dict[str, Any]] = []
    seen: dict[str, int] = {}
    for i, r in enumerate(rows):
        try:
            sid = str(r["serve_id"]).strip()
            if r.get("x_m") not in (None, "") and r.get("y_m") not in (None, ""):
                rec: dict[str, Any] = {"serve_id": sid, "x_m": float(r["x_m"]), "y_m": float(r["y_m"])}
            else:
                rec = {"serve_id": sid, "from_centre_m": float(r["from_centre_m"]),
                       "from_service_line_m": float(r["from_service_line_m"])}
        except (KeyError, TypeError, ValueError, AttributeError) as exc:
            raise BadInputError(f"{p} row {i + 1}: needs serve_id and from_centre_m, from_service_line_m (metres) "
                                f"or x_m, y_m ({exc})") from exc
        if not sid or sid.lower() == "none":
            raise BadInputError(f"{p} row {i + 1}: the serve_id is empty; write the serve's id, such as s001")
        bad = [k for k, v in rec.items() if k != "serve_id" and not math.isfinite(v)]
        if bad:
            raise BadInputError(f"{p} row {i + 1} ({sid}): {', '.join(bad)} is not a number; write it in metres")
        if sid in seen:
            raise BadInputError(f"{p} rows {seen[sid]} and {i + 1} are both serve {sid}: each damp mark is measured "
                                "once; delete the repeated row (or keep only the re-measured mark)")
        seen[sid] = i + 1
        out.append(rec)
    return out


def read_watch(path: str | Path) -> Any:
    """A watch export through the repo's own reader (wrist.load.load_recording, device auto)."""
    from wrist.load import LoadError, load_recording

    p = check_read(path)
    try:
        return load_recording(p)
    except LoadError as exc:
        raise BadInputError(f"{p}: {exc}") from exc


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
        raise BadInputError(f"{p}: OpenCV cannot read this video (fps {fps}, {n} frames, {w}x{h})")
    return {"fps": fps, "n_frames": n, "size": [w, h], "clip": str(p)}


class VideoFrames:
    """Frames of one clip by index, read in order when the next frame is asked for (seeking 4K HEVC is slow)."""

    def __init__(self, path: str | Path):
        import cv2

        self.info = video_info(path)
        self._cv2 = cv2
        self._cap = cv2.VideoCapture(str(check_read(path)))
        self._next = 0

    def frame(self, i: int) -> np.ndarray:
        if not 0 <= i < self.info["n_frames"]:
            raise BadInputError(f"frame {i} is outside the clip (0 to {self.info['n_frames'] - 1})")
        if i != self._next:
            self._cap.set(self._cv2.CAP_PROP_POS_FRAMES, i)
        ok, img = self._cap.read()
        if not ok:
            raise BadInputError(f"frame {i} could not be decoded")
        self._next = i + 1
        return img

    def close(self) -> None:
        self._cap.release()
