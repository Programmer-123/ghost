"""Every file shotq reads or writes: session, clicks, hit table, bounces, clips and outputs. Owner: aryan.

Reads (read only): the raw session folder's session.yaml and pilot_eye.yaml, a hit table (coach.hits.read_parquet),
a bounces.json written by the bounce package and a calibration.json written by bounce.courttest (both read as JSON,
bounce never imported), and the clip's frames (decoded in
order from the start, as measure.wall_point does, so a frame number never lands a frame off) and frame clock
(measure.pilot.default_frame_clock for a real clip; a MOCK clip's nominal rate). data/processed/trials is never
opened.

Writes: only inside the --out folder, never over an existing file (a file is opened with O_EXCL and O_NOFOLLOW, so a
planted link is refused), never inside data/raw, the session folder, any folder named raw or trials, or docs/showcase,
checked on the path as given and again with every link followed; the --out folder itself may not be a link.
"""

from __future__ import annotations

import json
import math
import os
import re
from pathlib import Path
from typing import Any, Iterator

import numpy as np

from shotq.outcomes import EYE_COMMENTS

REPO = Path(__file__).resolve().parents[2]
DEFAULT_OUT = REPO / "data" / "processed" / "frontier" / "shotq"
VIDEO_SUFFIXES = (".mov", ".mp4", ".m4v", ".avi")
FOURCC = "mp4v"  # checked in this environment: avc1 and H264 are not available to opencv's writer, mp4v is


class ShotqIOError(ValueError):
    """A file that cannot be read, or a place shotq will not write. Exit code 2."""


def _parts(p: Path) -> tuple[str, ...]:
    return tuple(x.lower() for x in p.parts)


def _in_trials(p: Path) -> bool:
    parts = _parts(p)
    return "trials" in parts


def check_read(path: str | Path) -> Path:
    """A path shotq may read: never data/processed/trials (checked before and after following links)."""
    p = Path(path).expanduser()
    if _in_trials(p.absolute()) or _in_trials(p.resolve()):
        raise ShotqIOError(f"{p}: shotq never opens a trials folder (data/processed/trials holds the blind order)")
    return p


def _refuse_place(p: Path, session: Path | None) -> None:
    parts = _parts(p)
    if "raw" in parts or "trials" in parts:
        raise ShotqIOError(f"{p}: shotq never writes inside a raw or trials folder (data/raw, data/processed/trials); "
                           "give another --out")
    for showcase in {(REPO / "docs" / "showcase").absolute(), (REPO / "docs" / "showcase").resolve()}:
        if showcase in (p, *p.parents):
            raise ShotqIOError(f"{p}: shotq never writes in docs/showcase")
    if session is not None:
        for s in {session.expanduser().absolute(), session.expanduser().resolve()}:
            if s in (p, *p.parents):
                raise ShotqIOError(f"{p}: shotq never writes inside the session folder; give another --out")


def safe_name(name: str) -> str:
    """A session name safe to use as a folder name: letters, digits, '.', '-' and '_', no '..', not starting with a
    dot (after review: a session.yaml name with '../' sent the default --out outside DEFAULT_OUT)."""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,120}", name or "") or ".." in name:
        raise ShotqIOError(f"session name {name!r} is not a plain folder name (letters, digits, '.', '-', '_')")
    return name


def default_out(session: str, command: str) -> Path:
    """DEFAULT_OUT/<session>/<command>, refused unless it stays inside DEFAULT_OUT once links are followed."""
    p = DEFAULT_OUT / safe_name(session) / command
    if DEFAULT_OUT.resolve() not in p.resolve().parents:
        raise ShotqIOError(f"{p} would leave {DEFAULT_OUT}; give --out")
    return p


def check_out(path: str | Path, session: Path | None = None) -> Path:
    """The --out folder, refused when it is somewhere shotq must not write, before and after following links (so a
    link cannot lead into data/raw, a trials folder, docs/showcase or the session), or when it is itself a link."""
    raw = Path(path).expanduser()
    if raw.is_symlink():
        raise ShotqIOError(f"{raw} is a symbolic link; shotq never writes through one, give a plain folder")
    p = raw.absolute()
    _refuse_place(p, session)
    _refuse_place(p.resolve(), session)
    if p.exists() and not p.is_dir():
        raise ShotqIOError(f"{p} exists and is not a folder")
    return p


def new_file(folder: Path, name: str) -> Path:
    """A path for a new file inside the --out folder: refused if it exists, or if the name leaves the folder."""
    if "/" in name or "\\" in name or name in ("", ".", ".."):
        raise ShotqIOError(f"{name!r} is not a plain file name")
    path = folder / name
    if path.exists() or path.is_symlink():
        raise ShotqIOError(f"{path} already exists: shotq never overwrites, give a new --out")
    return path


def write_new(path: Path, data: str) -> Path:
    """Create a text file (refuses to overwrite or to follow a link)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.parent.is_symlink():
        raise ShotqIOError(f"{path.parent} is a symbolic link; shotq never writes through one")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(path, flags, 0o644)
    except FileExistsError as exc:
        raise ShotqIOError(f"{path} already exists: shotq never overwrites, give a new --out") from exc
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(data)
    return path


def plain(o: Any) -> Any:
    """JSON-ready copy: numpy numbers to floats, NaN to None, tuples to lists."""
    if isinstance(o, dict):
        return {str(k): plain(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [plain(v) for v in o]
    if isinstance(o, np.ndarray):
        return [plain(v) for v in o.tolist()]
    if isinstance(o, (np.floating, float)):
        v = float(o)
        return round(v, 6) if math.isfinite(v) else None
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def write_json(path: Path, report: dict[str, Any]) -> Path:
    return write_new(path, json.dumps(plain(report), indent=1) + "\n")


def read_yaml(path: Path) -> dict[str, Any]:
    import yaml

    p = check_read(path)
    if not p.is_file():
        raise ShotqIOError(f"{p}: not found")
    try:
        data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError) as exc:
        raise ShotqIOError(f"{p}: cannot read it as YAML ({exc})") from exc
    if not isinstance(data, dict):
        raise ShotqIOError(f"{p}: expected a mapping at the top")
    return data


def read_session(folder: Path) -> dict[str, Any]:
    """The raw session folder's session.yaml."""
    folder = check_read(folder)
    if not folder.is_dir():
        raise ShotqIOError(f"{folder}: not a session folder (give the raw session folder with session.yaml)")
    return read_yaml(folder / "session.yaml")


def read_eye(folder: Path) -> dict[str, Any]:
    """pilot_eye.yaml (hand clicks), or {} when the session has none. YAML drops comments, so the file's comment text
    is kept under EYE_COMMENTS: a header such as "NOT hand clicks" then refuses MEASURED (after review)."""
    p = folder / "pilot_eye.yaml"
    if not p.is_file():
        return {}
    eye = read_yaml(p)
    text = check_read(p).read_text(encoding="utf-8")
    return eye | {EYE_COMMENTS: [ln.split("#", 1)[1].strip() for ln in text.splitlines() if "#" in ln]}


def read_hits(path: Path) -> list[dict[str, Any]]:
    from coach.hits import HitTableError, read_parquet

    p = check_read(path)
    if not p.is_file():
        raise ShotqIOError(f"{p}: no hit table (build the session with python -m measure.build, or give --hits)")
    try:
        return read_parquet(p)
    except (HitTableError, OSError, ValueError) as exc:
        raise ShotqIOError(f"{p}: cannot read the hit table ({exc})") from exc


def read_summary_label(hits_path: Path) -> str | None:
    """The label in summary.json beside the hit table (measure.build writes it), or None."""
    p = hits_path.parent / "summary.json"
    if not p.is_file() or _in_trials(p.resolve()):
        return None
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return str(data.get("label")) if isinstance(data, dict) and data.get("label") else None


def read_json(path: Path) -> dict[str, Any]:
    p = check_read(path)
    if not p.is_file():
        raise ShotqIOError(f"{p}: not found")
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ShotqIOError(f"{p}: cannot read it as JSON ({exc})") from exc
    if not isinstance(data, dict):
        raise ShotqIOError(f"{p}: expected a JSON object")
    return data


def read_bounces(path: Path) -> dict[str, Any]:
    """bounces.json from the bounce package (read as data; bounce is never imported). Checks its shape."""
    data = read_json(path)
    rows = data.get("bounces")
    if not isinstance(rows, list) or not all(isinstance(r, dict) and "hit_id" in r for r in rows):
        raise ShotqIOError(f"{path}: not a bounces.json (expected a 'bounces' list of objects with hit_id)")
    return data


def read_calibration(path: Path) -> dict[str, Any]:
    """calibration.json from python -m bounce.courttest (contract bounce-calibration-v1), read as data; bounce is
    never imported. shotq.calibration.check decides whether it keeps the contract."""
    return read_json(path)


def find_clip(folder: Path, name: str) -> Path | None:
    stem = Path(str(name)).stem.lower()
    for sub in (folder / "phone", folder):
        if sub.is_dir():
            for c in sorted(sub.iterdir()):
                if c.suffix.lower() in VIDEO_SUFFIXES and c.stem.lower() == stem:
                    return c
    return None


def frame_times(clip: Path, mock: bool) -> tuple[np.ndarray, str]:
    """Each frame's time on the clip's audio clock (real clip, measure's frame clock) or i / fps (MOCK clip)."""
    clip = check_read(clip)
    if mock:
        import cv2

        cap = cv2.VideoCapture(str(clip))
        try:
            n, fps = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0), float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        finally:
            cap.release()
        if n < 2 or fps <= 0:
            raise ShotqIOError(f"can't read the frame count and rate of {clip.name}")
        return np.arange(n) / fps, "nominal rate (MOCK clip)"
    from measure.frames import FrameError
    from measure.pilot import default_frame_clock

    try:
        fc = default_frame_clock(clip)
    except (FrameError, OSError, ValueError) as exc:
        raise ShotqIOError(f"{clip.name}: no frame times ({exc})") from exc
    return np.asarray(fc.t, float), fc.source


def read_frames(clip: Path, wanted: set[int],
                scale_to: int | None = None) -> Iterator[tuple[int, np.ndarray, float]]:
    """Yield (frame number, BGR frame, scale from the clip's pixels) for each wanted frame, decoded in order from
    the start (grab every frame, retrieve only the wanted ones), autorotated as the video plays, optionally resized
    to width scale_to."""
    import cv2

    cap = cv2.VideoCapture(str(check_read(clip)))
    auto = getattr(cv2, "CAP_PROP_ORIENTATION_AUTO", None)
    if auto is not None:
        cap.set(auto, 1)
    try:
        if not cap.isOpened():
            raise ShotqIOError(f"can't read the video of {clip.name}")
        top = max(wanted, default=-1)
        for i in range(top + 1):
            if not cap.grab():
                break
            if i in wanted:
                ok, img = cap.retrieve()
                if not ok or img is None:
                    continue
                scale = 1.0
                if scale_to and img.shape[1] != scale_to:
                    scale = scale_to / img.shape[1]
                    h = int(round(img.shape[0] * scale / 2.0)) * 2
                    img = cv2.resize(img, (scale_to, h), interpolation=cv2.INTER_AREA)
                yield i, img, scale
    finally:
        cap.release()


class VideoOut:
    """An mp4 written frame by frame into a new file (mp4v; refuses to overwrite)."""

    def __init__(self, path: Path, fps: float, size: tuple[int, int]) -> None:
        import cv2

        if path.exists() or path.is_symlink():
            raise ShotqIOError(f"{path} already exists: shotq never overwrites, give a new --out")
        if path.parent.is_symlink():
            raise ShotqIOError(f"{path.parent} is a symbolic link; shotq never writes through one")
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path, self.size, self.n = path, size, 0
        self._w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*FOURCC), float(fps), size)
        if not self._w.isOpened():
            raise ShotqIOError(f"opencv can't write {path.name} with the {FOURCC} codec here")

    def write(self, img: np.ndarray) -> None:
        if (img.shape[1], img.shape[0]) != self.size:
            raise ShotqIOError(f"frame {img.shape[1]}x{img.shape[0]} does not match the video's {self.size}")
        self._w.write(np.ascontiguousarray(img))
        self.n += 1

    def close(self) -> None:
        self._w.release()


def read_video(path: Path) -> Iterator[np.ndarray]:
    """Every frame of a video shotq wrote (to assemble the reel from its per-shot cuts)."""
    import cv2

    cap = cv2.VideoCapture(str(path))
    try:
        while True:
            ok, img = cap.read()
            if not ok or img is None:
                break
            yield img
    finally:
        cap.release()
