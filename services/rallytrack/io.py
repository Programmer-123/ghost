"""Every file rallytrack reads or writes, and the guards on both (SPEC 8.2 to 8.4 and 9). Owner: aryan.

Read here and nowhere else: court_clicks.yaml (SPEC 4.1), rally_marks.yaml (8.3), a session's clips (frames in
chunks, never all in memory), each clip's frame clock (measure.frames), its sound (acoustic.onsets), the watch
export measure.session pairs with it (wrist.load), and its clock fit, sync.json, from sync.run.

Never opened or listed: data/processed/trials. Every path goes through check_read first, which refuses it, and
anything that resolves into it through a link, before anything is opened or listed.

Written: JSON only, only under data/processed/frontier/rallytrack/ or a --json path that passes the same guard (never
under data/raw, data/processed/trials or docs/showcase), always by exclusive create, so nothing is overwritten, and
every file carries "report_only": true.
"""

from __future__ import annotations

import json
import math
import os
from collections.abc import Iterator
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from . import camera as cm
from . import core
from .core import InputError

REPO = Path(__file__).resolve().parents[2]
RAW_SESSIONS = REPO / "data" / "raw" / "sessions"
PROCESSED_SESSIONS = REPO / "data" / "processed" / "sessions"
OUT_DIR = REPO / "data" / "processed" / "frontier" / "rallytrack"
TRIALS = REPO / "data" / "processed" / "trials"
NO_WRITE = (REPO / "data" / "raw", TRIALS, REPO / "docs" / "showcase")
CLICKS_FILE = "court_clicks.yaml"
MARKS_FILE = "rally_marks.yaml"
CLIP_SUFFIXES = (".mov", ".mp4", ".m4v")
MARK_CALLS = ("in", "out")


# ---- the guards -------------------------------------------------------------------------------------------------

def _resolved(path: str | Path) -> Path:
    return Path(os.path.abspath(os.path.expanduser(str(path)))).resolve(strict=False)


def _inside(p: Path, root: Path) -> bool:
    root = root.resolve(strict=False)
    return p == root or root in p.parents


def check_read(path: str | Path) -> Path:
    """The path, resolved, or InputError when it is (or resolves into) data/processed/trials. A path spelled inside
    it is refused before the file system is asked anything; a link into it is refused once followed (which asks the
    file system about the link's target, but never opens or lists it)."""
    plain = Path(os.path.abspath(os.path.expanduser(str(path))))
    if plain == TRIALS or TRIALS in plain.parents:
        raise InputError(f"{path}: rallytrack never opens data/processed/trials")
    p = _resolved(path)
    if _inside(p, TRIALS):
        raise InputError(f"{path}: rallytrack never opens data/processed/trials")
    return p


def check_write(path: str | Path) -> Path:
    """The path, resolved, or InputError when it is under data/raw, data/processed/trials or docs/showcase."""
    p = _resolved(path)
    for root in NO_WRITE:
        if _inside(p, root):
            raise InputError(f"{path}: rallytrack never writes under {root.relative_to(REPO)}")
    if p.suffix.lower() != ".json":
        raise InputError(f"{path}: rallytrack writes JSON only; give a path ending in .json")
    return p


def default_out(stem: str) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    return OUT_DIR / f"{stem}-{stamp}.json"


def jsonable(obj: Any) -> Any:
    """numpy and tuples to plain JSON; NaN and infinity to null."""
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return jsonable(obj.tolist())
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        x = float(obj)
        return x if math.isfinite(x) else None
    if obj is None or isinstance(obj, (str, int)):
        return obj
    return str(obj)


def write_json(payload: dict[str, Any], path: str | Path | None = None, stem: str = "run") -> Path:
    """Writes payload with "report_only": true by exclusive create; refuses an existing file."""
    p = check_write(path if path is not None else default_out(stem))
    body = {"report_only": core.REPORT_ONLY}
    body.update({k: v for k, v in payload.items() if k != "report_only"})
    text = json.dumps(jsonable(body), indent=1, allow_nan=False)
    p.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    except FileExistsError as exc:
        raise InputError(f"{p}: already exists; rallytrack never overwrites a file") from exc
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(text + "\n")
    return p


# ---- the hand-made files ----------------------------------------------------------------------------------------

def read_yaml(path: str | Path) -> dict[str, Any]:
    import yaml

    p = check_read(path)
    if not p.is_file():
        raise InputError(f"{path}: no such file")
    try:
        data = yaml.safe_load(p.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as exc:
        raise InputError(f"{path}: not readable YAML ({exc})") from exc
    if not isinstance(data, dict):
        raise InputError(f"{path}: expected a mapping of keys at the top")
    return data


def _uv(value: Any, where: str) -> np.ndarray:
    try:
        a = np.asarray(value, float).reshape(-1)
    except (TypeError, ValueError) as exc:
        raise InputError(f"{where}: a click is [u, v] in pixels") from exc
    if a.shape != (2,) or not np.all(np.isfinite(a)):
        raise InputError(f"{where}: a click is [u, v] in pixels")
    return a


def read_clicks(path: str | Path) -> cm.Clicks:
    """court_clicks.yaml (SPEC 4.1) as Clicks; plain-word InputError for anything missing or malformed."""
    d = read_yaml(path)
    for key in ("source", "clicked_by", "size", "points"):
        if key not in d:
            raise InputError(f"{path}: the key {key!r} is missing (SPEC 4.1 lists the keys)")
    try:
        size = tuple(int(x) for x in d["size"])
    except (TypeError, ValueError) as exc:
        raise InputError(f"{path}: size is [width, height] in pixels") from exc
    if len(size) != 2 or min(size) <= 0:
        raise InputError(f"{path}: size is [width, height] in pixels")
    if not isinstance(d["points"], dict):
        raise InputError(f"{path}: points is a mapping of point name to [u, v]")
    points = {str(k): _uv(v, f"{path}: point {k}") for k, v in d["points"].items()}
    lines_raw = d.get("lines") or {}
    if not isinstance(lines_raw, dict):
        raise InputError(f"{path}: lines is a mapping of line name to a list of [u, v]")
    lines = {str(k): [_uv(q, f"{path}: line {k}") for q in (v or [])] for k, v in lines_raw.items()}
    tape = [_uv(q, f"{path}: net_tape") for q in (d.get("net_tape") or [])]
    frame = d.get("frame")
    clicks = cm.Clicks(points=points, lines=lines, net_tape=tape, size=(size[0], size[1]),
                       source=str(d.get("source", "")), clicked_by=str(d.get("clicked_by", "")),
                       clip=str(d.get("clip", "")), frame=int(frame) if frame is not None else None)
    try:
        cm.check_clicks(clicks)
    except core.RallyError as exc:
        raise InputError(f"{path}: {exc}") from exc
    return clicks


def read_marks(path: str | Path) -> dict[str, Any]:
    """rally_marks.yaml (SPEC 8.3), checked: who clicked, the spans, and each bounce's clicked ball centres."""
    d = read_yaml(path)
    for key in ("source", "clicked_by", "clip", "fps", "bounces"):
        if key not in d:
            raise InputError(f"{path}: the key {key!r} is missing (SPEC 8.3 shows the file)")
    words = f"{d['source']} {d['clicked_by']}".lower()
    if any(w in words for w in core.MACHINE_WORDS):
        raise InputError(f"{path}: the marks name a machine, not a person; truth must be a person's clicks")
    spans = []
    for s in d.get("spans") or []:
        try:
            a, b = float(s[0]), float(s[1])
        except (TypeError, ValueError, IndexError) as exc:
            raise InputError(f"{path}: a span is [start, end] in seconds") from exc
        if not b > a:
            raise InputError(f"{path}: a span must end after it starts")
        spans.append((a, b))
    if not isinstance(d["bounces"], list):
        raise InputError(f"{path}: bounces is a list")
    bounces = []
    for i, b in enumerate(d["bounces"]):
        where = f"{path}: bounce {i + 1}"
        if not isinstance(b, dict) or "id" not in b or "seen" not in b:
            raise InputError(f"{where}: each bounce has an id and seen: true or false")
        ball = []
        for q in b.get("ball") or []:
            try:
                f, u, v = int(q[0]), float(q[1]), float(q[2])
            except (TypeError, ValueError, IndexError) as exc:
                raise InputError(f"{where}: a ball click is [frame, u, v]") from exc
            ball.append((f, u, v))
        if bool(b["seen"]) and len(ball) < 2 * core.REAL_MARKS_EACH_SIDE:
            raise InputError(f"{where}: a seen bounce needs at least {core.REAL_MARKS_EACH_SIDE} clicks each side")
        call = b.get("mark_call")
        if call is not None and call not in MARK_CALLS:
            raise InputError(f"{where}: mark_call is in or out")
        bounces.append({"id": str(b["id"]), "seen": bool(b["seen"]), "ball": ball, "mark_call": call})
    return {"source": str(d["source"]), "clicked_by": str(d["clicked_by"]), "clip": str(d["clip"]),
            "fps": float(d["fps"]), "spans": spans, "bounces": bounces}


# ---- a session on disk -------------------------------------------------------------------------------------------

def session_folder(name: str) -> Path:
    """A session folder: a path to one, or a name under data/raw/sessions."""
    given = check_read(name)
    p = given if given.is_dir() else check_read(RAW_SESSIONS / name)
    if not p.is_dir():
        raise InputError(f"session {name!r}: no folder {p}; give a session name under data/raw/sessions or a path")
    return p


def find_file(folder: Path, name: str) -> Path | None:
    for p in (folder / name, folder / "phone" / name):
        q = check_read(p)
        if q.is_file():
            return q
    return None


def takes(folder: Path) -> tuple[list[Any], str]:
    """The session's clips as measure.session Takes (sidecar and watch export paired), and a note. A folder that
    measure.session cannot read (no session.yaml, say) still gives its clips, with no sidecar and no watch."""
    from measure.session import SessionError, Take, load_session

    folder = check_read(folder)
    try:
        s = load_session(folder)
        got = [t for t in s.takes if Path(t.clip).suffix.lower() in CLIP_SUFFIXES]
        for t in got:
            check_read(t.clip)
        return got, ""
    except (SessionError, OSError, ValueError, KeyError) as exc:
        note = f"measure.session could not read the folder ({exc}); clips read with no sidecar and no watch"
    out = []
    for d in (folder / "phone", folder):
        d = check_read(d)
        if d.is_dir():
            for p in sorted(d.iterdir()):
                if p.suffix.lower() in CLIP_SUFFIXES:
                    out.append(Take(clip=check_read(p), sidecar=None, block=p.stem, block_source="file name",
                                    watch=None, watch_source="not paired"))
    return out, note


def frame_clock(clip: Path, sidecar: dict[str, Any] | None) -> Any:
    from measure.frames import FrameError, frame_clock as _fc
    from sync.run import media_info

    clip = check_read(clip)
    try:
        clock = _fc(clip, sidecar, media_info(clip))
    except (FrameError, OSError, ValueError) as exc:
        raise InputError(f"{clip.name}: the frame times could not be read ({exc})") from exc
    if clock is None:
        raise InputError(f"{clip.name}: a sound-only file has no frames")
    return clock


def iter_frames(clip: Path, every: int = 4, phase: int = 0, chunk: int = 32
                ) -> Iterator[tuple[np.ndarray, list[np.ndarray]]]:
    """(frame numbers, BGR frames) in chunks: frames phase, phase + every, and so on. Never the whole clip at once."""
    import cv2

    clip = check_read(clip)
    cap = cv2.VideoCapture(str(clip))
    if not cap.isOpened():
        raise InputError(f"{clip.name}: OpenCV cannot open the clip")
    try:
        k = 0
        nums: list[int] = []
        frames: list[np.ndarray] = []
        while True:
            ok, img = cap.read()
            if not ok:
                break
            if k >= phase and (k - phase) % every == 0:
                nums.append(k)
                frames.append(img)
                if len(frames) == chunk:
                    yield np.asarray(nums, int), frames
                    nums, frames = [], []
            k += 1
        if frames:
            yield np.asarray(nums, int), frames
    finally:
        cap.release()


def read_frame(clip: Path, index: int) -> np.ndarray:
    import cv2

    clip = check_read(clip)
    cap = cv2.VideoCapture(str(clip))
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
        ok, img = cap.read()
    finally:
        cap.release()
    if not ok:
        raise InputError(f"{clip.name}: frame {index} cannot be read")
    return img


def read_onsets(clip: Path) -> tuple[dict[str, np.ndarray], str]:
    """acoustic.onsets on the clip's own sound: t, unc, level; empty with the reason when there is no sound."""
    from acoustic.audio import load_audio
    from acoustic.onsets import onsets

    clip = check_read(clip)
    try:
        ons = onsets(load_audio(clip))
    except (OSError, ValueError) as exc:
        empty = {"t": np.zeros(0), "unc": np.zeros(0), "level": np.zeros(0)}
        return empty, f"no sound read ({exc})"
    return ({"t": np.array([o.t for o in ons]), "unc": np.array([o.unc_s for o in ons]),
             "level": np.array([o.level_db for o in ons])}, "")


def read_watch(take: Any) -> tuple[Any, str]:
    """The watch recording paired with the clip, or None and why."""
    from wrist.load import load_recording

    if getattr(take, "watch", None) is None:
        return None, f"no watch export paired with {Path(take.clip).name} ({getattr(take, 'watch_source', '')})"
    try:
        rec = load_recording(check_read(take.watch), device="auto")
    except (OSError, ValueError) as exc:
        return None, f"the watch export could not be read ({exc})"
    if getattr(rec, "device", "watch") != "watch":
        return None, f"the motion file is from a {rec.device}, not a watch"
    return rec, ""


def read_sync(session: str, clip: Path) -> tuple[dict[str, Any] | None, str]:
    """sync.run's clock fit for the clip (data/processed/sessions/<session>/sync/<clip stem>.json), or None and why."""
    p = check_read(PROCESSED_SESSIONS / Path(session).name / "sync" / f"{Path(clip).stem}.json")
    if not p.is_file():
        return None, f"no clock fit {p.name} for this clip (run sync first)"
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise InputError(f"{p}: not readable JSON ({exc})") from exc
    if not isinstance(data, dict):
        raise InputError(f"{p}: expected a JSON object")
    return data, ""


def read_calibration(folder: Path) -> tuple[float, float] | None:
    """calibration.json's per-axis scales (SPEC 4.7 point 4), when the session has one."""
    p = check_read(folder / "calibration.json")
    if not p.is_file():
        return None
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
        return float(d["scale_x"]), float(d["scale_y"])
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise InputError(f"{p}: calibration.json needs scale_x and scale_y ({exc})") from exc
