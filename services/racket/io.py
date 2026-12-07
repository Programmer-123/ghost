"""Every file the racket package reads or writes: clicks, real hits, frames, inputs and reports. Owner: aryan.

Nothing else in the package touches a file. Layout (all git-ignored, never committed):

    data/processed/frontier/racket/labels/<session>.jsonl   one line per click, undo, comment or skip
    data/processed/frontier/racket/inputs/<session>.jsonl   per hit: contact time, gyro on the video clock,
                                                            launch (written by a bridge, see the doc)
    data/processed/frontier/racket/                         reports from validate and observe (--json)

Read only: data/processed/sessions/<session>/overlays/*.json (measure/hit_files.py: clip, contact frame,
image landmarks at contact) and data/raw/sessions/<session>/phone/<clip> (the videos; frames are cut as
needed and never saved).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from racket.keypoints import GyroData

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = REPO_ROOT / "data" / "processed" / "frontier" / "racket"
LABEL_DIR = OUT_DIR / "labels"
INPUT_DIR = OUT_DIR / "inputs"
PROCESSED_SESSIONS = REPO_ROOT / "data" / "processed" / "sessions"
RAW_SESSIONS = REPO_ROOT / "data" / "raw" / "sessions"
VIDEO_SUFFIXES = (".mov", ".MOV", ".mp4", ".MP4", ".m4v")
# MediaPipe pose landmark numbers (pipeline/pose.py): wrists and elbows
WRIST_INDEX = {"right": 16, "left": 15}
ELBOW_INDEX = {"right": 14, "left": 13}


class RacketIOError(ValueError):
    """A file that is missing or does not hold what it should."""


def labels_path(session: str, label_dir: Path = LABEL_DIR) -> Path:
    if not session or "/" in session or session.startswith("."):
        raise RacketIOError(f"{session!r} is not a session name; use the folder name, e.g. 2026-12-03-pilot")
    return Path(label_dir) / f"{session}.jsonl"


def append_record(path: Path, record: dict) -> None:
    """Add one line and push it to the disk at once, so a closed tab or a crash loses nothing."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def read_records(path: Path) -> list[dict]:
    """Every record in a jsonl file, skipping a half-written last line."""
    path = Path(path)
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return out


def write_json(path: Path, obj: object) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, default=_plain), encoding="utf-8")
    return path


def _plain(x: object) -> object:
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.floating, np.integer, np.bool_)):
        return x.item()
    return str(x)


# ---- real hits ----------------------------------------------------------------------------------------------

def real_hits(session: str, hand: str = "right", sessions_dir: Path = PROCESSED_SESSIONS) -> list[dict]:
    """The session's hits from the measuring code's overlays: hit_id, clip, contact frame, racket-hand pixel."""
    folder = Path(sessions_dir) / session / "overlays"
    if not folder.is_dir():
        raise RacketIOError(f"no overlays in {folder}: run python -m measure.build for session {session} first")
    hits = []
    for path in sorted(folder.glob("*.json")):
        try:
            rec = json.loads(path.read_text(encoding="utf-8"))
            frame = int(rec["contact"]["frame"])
        except (OSError, ValueError, KeyError, TypeError):
            continue
        sk = rec["contact"].get("skeleton_px") or []
        wi = WRIST_INDEX.get(hand, 16)
        wrist = sk[wi] if len(sk) > wi and sk[wi] is not None else None
        hits.append({"hit_id": str(rec.get("hit_id", path.stem)), "clip": str(rec.get("clip", "")),
                     "contact_frame": frame, "hand_px": None if wrist is None else [float(wrist[0]), float(wrist[1])]})
    if not hits:
        raise RacketIOError(f"the overlays in {folder} hold no hit with a contact frame")
    return hits


def video_path(session: str, clip: str, raw_dir: Path = RAW_SESSIONS) -> Path:
    phone = Path(raw_dir) / session / "phone"
    direct = phone / clip
    if direct.is_file():
        return direct
    for suffix in VIDEO_SUFFIXES:
        cand = phone / f"{Path(clip).stem}{suffix}"
        if cand.is_file():
            return cand
    raise RacketIOError(f"the clip {clip!r} is not in {phone}: copy the session's phone videos there")


def read_frame(video: Path, index: int) -> np.ndarray:
    """One frame as a height x width x 3 float array (red, green, blue, 0..1). Nothing is saved."""
    import cv2

    cap = cv2.VideoCapture(str(video))
    try:
        if not cap.isOpened():
            raise RacketIOError(f"could not open the video {video}")
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
        ok, bgr = cap.read()
    finally:
        cap.release()
    if not ok or bgr is None:
        raise RacketIOError(f"frame {index} could not be read from {video}")
    return bgr[:, :, ::-1].astype(float) / 255.0


def encode_png(image: np.ndarray) -> bytes:
    """An image (0..1 floats, RGB) as PNG bytes for the page; kept in memory only."""
    import cv2

    rgb = np.clip(np.asarray(image, float) * 255.0 + 0.5, 0, 255).astype(np.uint8)
    ok, buf = cv2.imencode(".png", rgb[:, :, ::-1])
    if not ok:
        raise RacketIOError("a frame could not be encoded for the page")
    return buf.tobytes()


# ---- inputs for validate --real -----------------------------------------------------------------------------

def inputs_path(session: str, input_dir: Path = INPUT_DIR) -> Path:
    return Path(input_dir) / f"{session}.jsonl"


def read_inputs(session: str, input_dir: Path = INPUT_DIR) -> dict[str, dict]:
    """Per hit: t_contact (video clock, s), fps, gyro (on the video clock), launch, launch_sd, block.

    Format of one line: {"hit_id", "t_contact", "fps", "contact_frame", "block",
    "gyro_t": [...], "gyro_omega": [[x, y, z], ...] (rad/s, watch axes), "full_scale_dps",
    "launch": [speed, elevation_deg, direction_deg] or null, "launch_sd": [...] or null}.
    """
    out = {}
    for rec in read_records(inputs_path(session, input_dir)):
        try:
            hid = str(rec["hit_id"])
            gyro = None
            if rec.get("gyro_t"):
                gyro = GyroData(t=np.asarray(rec["gyro_t"], float), omega=np.asarray(rec["gyro_omega"], float),
                                full_scale=float(np.radians(rec.get("full_scale_dps", 2000.0))))
            out[hid] = {"t_contact": float(rec["t_contact"]), "fps": float(rec.get("fps", 240.0)),
                        "contact_frame": int(rec.get("contact_frame", 0)), "block": rec.get("block", 0),
                        "gyro": gyro, "launch": None if rec.get("launch") is None else np.asarray(rec["launch"], float),
                        "launch_sd": None if rec.get("launch_sd") is None else np.asarray(rec["launch_sd"], float)}
        except (KeyError, TypeError, ValueError):
            continue
    return out


def write_inputs(path: Path, records: list[dict]) -> Path:
    """Write per-hit inputs in the format read_inputs reads (used by the tests' made-up session)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, default=_plain) + "\n" for r in records), encoding="utf-8")
    return path


__all__ = ["INPUT_DIR", "LABEL_DIR", "OUT_DIR", "RacketIOError", "append_record", "encode_png", "inputs_path",
           "labels_path", "read_frame", "read_inputs", "read_records", "real_hits", "video_path", "write_inputs",
           "write_json"]
