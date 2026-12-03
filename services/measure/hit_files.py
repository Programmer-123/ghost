"""The files the measuring step writes for each hit, beside hits.parquet. Owner: aryan.

`python -m measure.build` (Plan Prompts 7 and 8) calls these writers once per hit. Overlays hold only what
the measuring code found by itself, written before any hand fix. coach/vision_check.py scores the
tracking against the hand fixes, so a fixed value must never reach an overlay: a hand fix shows up
as a src_* flag "hand" in hits.parquet instead. A skeleton is posed around the hit table's contact, a
hand-clicked one included (its metadata.src_contact says which), because the model's fix search
re-measures it against the hit table's body numbers, which were read at that same contact.

    overlay_record(...), write_overlay(...)   overlays/<hit_id>.json, and the two frames as JPEGs
    swing_record(...), write_swing(...)       swings/<hit_id>.json, the hit's skeleton
    write_swings(session, records, folder)    measure.build's whole set, removing its own stale ones
    frame_times_on_audio_clock(sidecar, video_minus_audio_s)
                                              each frame's time on the phone's audio clock
    check_session(session)                    reads every file back the way the coach does

Both folders are in data/processed/sessions/<session>/. Who reads them, and what they expect:

- overlays/<hit_id>.json: coach/vision_check.py (load_overlay), whose docstring is the contract.
  Pixel coordinates are in the clip's own frame size. A point that wasn't found is null, never [0, 0]
  or a guess. Write the two frames as images when you have them: with no image the coach reads the
  frame from data/raw/sessions/<session>/phone/<clip> by frame number, and seeking a 240 fps clip can
  land a frame off.
- swings/<hit_id>.json: coach/own_swing.py (load_swing, align) and the web app, a Swing as in
  lib/ghost/types.ts plus "metadata". Joints are MediaPipe's 33 world landmarks in order, in metres,
  hip-centred and y up (docs/interfaces.md), like the pipeline's own swings: MediaPipe's world is
  y down, so x and y change sign (a half-turn about z) and metadata says "coordinateSystem":
  "hip-centred-y-up-metres". A joint that wasn't found is [0, 0, 0], because JSON has no NaN and
  physics.skeleton.to_array reads all zeros as missing. The frame times t are on the phone's audio
  clock, the clock of the hit table's t_contact_s, and contactFrame is the frame nearest the moment
  of contact: t_contact_s less the racket sound's travel to the phone (measure/timing.py), which
  metadata records as sound_travel_s beside t_contact_s and t_hit_s (the moment itself). A reader
  holding the hit table's t_contact_s, a hand-fixed one included, uses
  measure.timing.moment_of_contact(t_contact_s, swing).
  Each frame also has "clipFrame", its frame number in the phone clip, and, when the pixel landmarks
  are given, "px": the 33 joints as [x, y] pixels in that frame, null where missing, and
  "visibility" when the pose model gave it. reference/contact_sheet.py draws its video panels from
  clipFrame and px.
  measure.build writes one per posed hit from the frames it posed for the body numbers, plus a
  follow-through: every frame from 150 ms before contact to 100 ms after, every 4th frame outside
  that. So the frames are not evenly spaced: use each frame's own t, never frame number / fps, except
  inside metadata.full_rate_frames (the first and last index of the run of consecutive clip frames
  around contact). Its joints are scaled like the hit table's body numbers (metadata.scale and
  scale_source, measure/body.py), and a hand-clicked contact shows as metadata.src_contact "hand".

Frame times come from the phone's own time stamps (the GhostCapture sidecar), never from frame
number / fps: one dropped frame would shift every later time (audit H3).

Run from services/:

    python -m measure.hit_files check 2026-12-05-sat
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from capture.sidecar import frame_times_s, measured_fps
from coach.hits import PROCESSED_SESSIONS, RAW_SESSIONS
from measure.timing import moment_of_contact

N_JOINTS = 33
L_HIP, R_HIP = 23, 24
BEFORE_S, AFTER_S = 0.600, 0.400  # kept around contact: more than own_swing's 0.400 s before and 0.250 s after
MIN_FRAMES = 2
JPEG_QUALITY = 92
SOURCE = "measure.hit_files"
# MediaPipe's world landmarks are y down; swing files are y up like the pipeline's (a half-turn about z).
Y_UP = np.array([-1.0, -1.0, 1.0])
COORDINATE_SYSTEM = "hip-centred-y-up-metres"
AXES = ("mediapipe", "y-up")


class HitFileError(ValueError):
    """Input a hit file can't be written from: wrong shape, times out of order, contact outside the frames."""


# ---- small helpers ----------------------------------------------------------------------------------

def _file_name(hit_id: str) -> str:
    """The hit id as a file name. The coach looks files up by the exact id, so an unsafe id is refused."""
    hid = str(hit_id)
    if not hid or hid != hid.strip() or any(c in hid for c in "/\\\0") or hid.startswith("."):
        raise HitFileError(f"hit id {hit_id!r} can't be a file name")
    return hid


def _write_atomic(path: Path, data: bytes) -> Path:
    """Write to a temporary file beside `path`, then rename it, so a reader never sees half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return path


def _frame(value: Any, what: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or int(value) < 0:
        raise HitFileError(f"{what} must be a frame number (an integer, 0 or more), not {value!r}")
    return int(value)


def px_point(p: Any) -> list[float] | None:
    """[x, y] in pixels, rounded to 0.1 px, or None when the point is missing, not finite or exactly [0, 0]."""
    if p is None:
        return None
    try:
        a = np.asarray(p, dtype=float).ravel()
    except (TypeError, ValueError):
        return None
    if a.size < 2 or not np.isfinite(a[:2]).all() or (a[0] == 0.0 and a[1] == 0.0):
        return None
    return [round(float(a[0]), 1), round(float(a[1]), 1)]


def px_skeleton(points: Any, what: str) -> list[list[float] | None]:
    """33 MediaPipe joints in pixels -> 33 entries of [x, y] or None. Extra columns (z) are dropped."""
    a = np.asarray(points, dtype=float)
    if a.ndim != 2 or a.shape[0] != N_JOINTS or a.shape[1] < 2:
        raise HitFileError(f"{what} must be {N_JOINTS} joints of [x, y] pixels, not shape {a.shape}")
    return [px_point(row[:2]) for row in a]


def px_racket(racket: Any) -> list[list[float]] | None:
    """[throat, tip] in pixels, or None when either end is missing (the coach draws both or neither)."""
    if racket is None:
        return None
    try:
        a = np.asarray(racket, dtype=float)
    except (TypeError, ValueError):
        return None
    if a.ndim != 2 or a.shape[0] != 2 or a.shape[1] < 2:
        return None
    throat, tip = px_point(a[0]), px_point(a[1])
    return None if throat is None or tip is None else [throat, tip]


# ---- overlays (coach/vision_check.py) ---------------------------------------------------------------

def overlay_record(hit_id: str, clip: str, contact_frame: int, skeleton_px: Any, *,
                   racket_px: Any = None, ball_contact_px: Any = None, wall_frame: int | None = None,
                   ball_wall_px: Any = None, wall_point_px: Any = None, wall_skeleton_px: Any = None,
                   frame_size: tuple[int, int] | None = None) -> dict[str, Any]:
    """One hit's tracking overlay, from the measuring code's automatic values.

    contact_frame, wall_frame: frame numbers in the clip (0 = the first frame). With no wall frame
        (the wall impact wasn't found) the overlay has no wall picture and the coach can't check it.
    skeleton_px: the 33 image landmarks at contact, pixels (pipeline.pose.extract_raw's "img").
    racket_px: [throat, tip] at contact. ball_contact_px, ball_wall_px: the ball mark in each frame.
    wall_point_px: where the mapped wall point falls in the wall frame.
    frame_size: (width, height) of the clip's frames; images written with the overlay must match it.
    """
    record: dict[str, Any] = {
        "hit_id": _file_name(hit_id),
        "clip": str(clip),
        "auto": True,
        "source": SOURCE,
        "contact": {
            "frame": _frame(contact_frame, "contact_frame"),
            "skeleton_px": px_skeleton(skeleton_px, "skeleton_px"),
            "racket_px": px_racket(racket_px),
            "ball_px": px_point(ball_contact_px),
        },
        "wall": {
            "frame": None if wall_frame is None else _frame(wall_frame, "wall_frame"),
            "ball_px": px_point(ball_wall_px),
            "wall_point_px": px_point(wall_point_px),
        },
    }
    if wall_skeleton_px is not None:
        record["wall"]["skeleton_px"] = px_skeleton(wall_skeleton_px, "wall_skeleton_px")
    if frame_size is not None:
        w, h = (int(v) for v in frame_size)
        if w <= 0 or h <= 0:
            raise HitFileError(f"frame_size must be (width, height) in pixels, not {frame_size!r}")
        record["size"] = [w, h]
    return record


def overlay_path(session: str, hit_id: str, sessions_dir: Path = PROCESSED_SESSIONS) -> Path:
    return sessions_dir / session / "overlays" / f"{_file_name(hit_id)}.json"


def _jpeg(image: np.ndarray, what: str, size: list[int] | None) -> bytes:
    import cv2

    img = np.asarray(image)
    if img.dtype != np.uint8 or img.ndim != 3 or img.shape[2] != 3:
        raise HitFileError(f"{what} must be a colour frame (height x width x 3, uint8), not {img.dtype} {img.shape}")
    if size is not None and [img.shape[1], img.shape[0]] != size:
        raise HitFileError(f"{what} is {img.shape[1]}x{img.shape[0]} but the clip's frames are {size[0]}x{size[1]}: "
                           "the pixel coordinates would not land on it")
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])
    if not ok:
        raise HitFileError(f"can't encode {what} as JPEG")
    return buf.tobytes()


def write_overlay(session: str, record: dict[str, Any], *, contact_image: np.ndarray | None = None,
                  wall_image: np.ndarray | None = None, sessions_dir: Path = PROCESSED_SESSIONS) -> Path:
    """Write overlays/<hit_id>.json, and the frames (BGR, as OpenCV decodes them) as <hit_id>-contact.jpg
    and <hit_id>-wall.jpg beside it when given. Returns the JSON's path."""
    path = overlay_path(session, record["hit_id"], sessions_dir)
    out = json.loads(json.dumps(record))  # a copy; the caller's record is left alone
    size = out.get("size")
    for part, image in (("contact", contact_image), ("wall", wall_image)):
        if image is None:
            out[part].pop("image", None)
            continue
        name = f"{out['hit_id']}-{part}.jpg"
        _write_atomic(path.parent / name, _jpeg(image, f"the {part} frame", size))
        out[part]["image"] = name
    if out["wall"].get("frame") is None and "image" not in out["wall"]:
        out["wall"]["note"] = "no wall frame: the wall impact wasn't found"
    return _write_atomic(path, (json.dumps(out, allow_nan=False) + "\n").encode("utf-8"))


# ---- skeletons (coach/own_swing.py) -----------------------------------------------------------------

def frame_times_on_audio_clock(sidecar: dict[str, Any], video_minus_audio_s: float) -> np.ndarray:
    """Each frame's time on the clip's audio clock, seconds, from the GhostCapture sidecar's own frame times.

    video_minus_audio_s: when the first frame comes after the first sound sample, from the container's
    stream start times (sync.run.media_info: video_start_s - audio_start_s), the way sync.clap_check
    puts frames on the audio clock.
    """
    t = frame_times_s(sidecar)
    if t.size == 0:
        raise HitFileError("the sidecar has no frame times (frames.frame_times_us)")
    if not math.isfinite(float(video_minus_audio_s)):
        raise HitFileError("video_minus_audio_s must be a finite number of seconds")
    if not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
        raise HitFileError("the sidecar's frame times are not increasing")
    return t + float(video_minus_audio_s)


def _contact_index(t: np.ndarray, t_contact_s: float | None, contact_index: int | None) -> tuple[int, str]:
    tc = None if t_contact_s is None else float(t_contact_s)
    if tc is not None and math.isfinite(tc) and t[0] <= tc <= t[-1]:
        return int(np.argmin(np.abs(t - tc))), "sound"
    if contact_index is not None:
        i = _frame(contact_index, "contact_index")
        if i >= len(t):
            raise HitFileError(f"contact_index {i} is past the last frame ({len(t) - 1})")
        return i, "frame"
    if tc is not None:
        raise HitFileError(f"t_contact_s {tc} is outside the frames ({t[0]:.3f} to {t[-1]:.3f} s) "
                           "and no contact_index was given")
    raise HitFileError("a swing needs t_contact_s (the contact from sound) or contact_index")


def _points(values: Any, n: int, what: str) -> np.ndarray | None:
    if values is None:
        return None
    a = np.asarray(values, dtype=float)
    if a.shape != (n, 3):
        raise HitFileError(f"{what} must be one [x, y, z] per frame, shape ({n}, 3), not {a.shape}")
    return a


def swing_record(hit_id: str, t: Any, joints: Any, *, t_contact_s: float | None = None,
                 contact_index: int | None = None, fps: float | None = None, racket_tip: Any = None,
                 racket_throat: Any = None, hand: str = "R", metadata: dict[str, Any] | None = None,
                 frame_offset: int = 0, before_s: float = BEFORE_S, after_s: float = AFTER_S,
                 axes: str = "mediapipe", px: Any = None, clip_frames: Any = None, visibility: Any = None,
                 sound_travel_s: float = 0.0) -> dict[str, Any]:
    """One hit's skeleton as a Swing: the frames from before_s before contact to after_s after it.

    t, joints (and the racket points) cover the same frames: the whole clip, or a stretch of it starting
    at clip frame frame_offset, or the clip frames listed in clip_frames (increasing; measure.build's posed
    frames, which skip frames away from contact).
    t: every frame's time on the phone's audio clock, seconds (frame_times_on_audio_clock), increasing.
    joints: (frames, 33, 3) world landmarks in metres (pipeline.pose.extract_raw's "world"), NaN where a
        joint wasn't found. They are hip-centred here, frame by frame; a frame with no hips has no joints.
    axes: "mediapipe" (the default: y down, as extract_raw gives them) turns the joints and racket points
        to y up after centring them; "y-up" means they already are, and keeps them as they are.
    px: (frames, 33, 2 or more) the same joints in the clip's pixels (extract_raw's "img"; a z column is
        dropped), NaN or [0, 0] where not found. Each kept frame then gets "px".
    t_contact_s: the hit table's contact time from sound: when the racket's sound reached the phone.
        sound_travel_s: that sound's travel time to the phone (measure.timing.travel_s); contact is placed at
        t_contact_s - sound_travel_s, the moment of contact. contact_index (an index into t) is used only
        when there is no sound contact inside the frames, and the file says which one it used.
    visibility: (frames, 33) the pose model's visibility for each joint; each kept frame then gets it.
    racket_tip, racket_throat: (frames, 3) in the same metres and axes as the joints, NaN where not found.
    fps: the clip's real capture rate; by default measured from t, leaving out dropped-frame gaps.
    metadata: more keys for "metadata" (session, clip, scale_source, ...).
    """
    hid = _file_name(hit_id)
    if hand not in ("R", "L"):
        raise HitFileError(f"hand must be 'R' or 'L', not {hand!r}")
    t = np.asarray(t, dtype=float)
    P = np.asarray(joints, dtype=float)
    if t.ndim != 1 or len(t) < MIN_FRAMES:
        raise HitFileError(f"t must be at least {MIN_FRAMES} frame times")
    if P.shape != (len(t), N_JOINTS, 3):
        raise HitFileError(f"joints must have shape ({len(t)}, {N_JOINTS}, 3), not {P.shape}")
    if not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
        raise HitFileError("frame times must be finite and increasing")
    if not (before_s > 0 and after_s > 0):
        raise HitFileError("before_s and after_s must be more than 0")
    if axes not in AXES:
        raise HitFileError(f"axes must be one of {AXES}, not {axes!r}")
    flip = Y_UP if axes == "mediapipe" else np.ones(3)
    tip = _points(racket_tip, len(t), "racket_tip")
    throat = _points(racket_throat, len(t), "racket_throat")
    pix = None
    if px is not None:
        pix = np.asarray(px, dtype=float)
        if pix.ndim != 3 or pix.shape[:2] != (len(t), N_JOINTS) or pix.shape[2] < 2:
            raise HitFileError(f"px must have shape ({len(t)}, {N_JOINTS}, 2 or more), not {pix.shape}")
    first = _frame(frame_offset, "frame_offset")
    if clip_frames is None:
        numbers = first + np.arange(len(t))
    else:
        numbers = np.asarray(clip_frames)
        if numbers.shape != (len(t),) or not all(isinstance(v, (int, np.integer)) and not isinstance(v, bool)
                                                 for v in numbers.tolist()):
            raise HitFileError(f"clip_frames must be one frame number per frame time ({len(t)} integers)")
        numbers = numbers.astype(int)
        if numbers[0] < 0 or np.any(np.diff(numbers) <= 0):
            raise HitFileError("clip_frames must be frame numbers (0 or more) in increasing order")
    vis = None
    if visibility is not None:
        vis = np.asarray(visibility, dtype=float)
        if vis.shape != (len(t), N_JOINTS):
            raise HitFileError(f"visibility must have shape ({len(t)}, {N_JOINTS}), not {vis.shape}")
    travel = float(sound_travel_s)
    if not math.isfinite(travel) or travel < 0:
        raise HitFileError(f"sound_travel_s must be a time in seconds, 0 or more, not {sound_travel_s!r}")

    heard = None if t_contact_s is None else float(t_contact_s)
    ci, how = _contact_index(t, None if heard is None else heard - travel, contact_index)
    tc = heard - travel if how == "sound" else float(t[ci])
    keep = np.flatnonzero((t >= tc - before_s - 1e-9) & (t <= tc + after_s + 1e-9))
    keep = np.union1d(keep, [ci])
    if len(keep) < MIN_FRAMES:
        raise HitFileError(f"fewer than {MIN_FRAMES} frames within {before_s} s before and {after_s} s after contact")
    lo = int(keep[0])

    rate = float(fps) if fps is not None else measured_fps(t)
    if rate is None or not math.isfinite(rate) or rate <= 0:
        raise HitFileError(f"fps must be a positive number, not {fps!r}")

    frames = []
    for i in keep:
        J = P[i].copy()
        J[~np.isfinite(J).all(axis=1)] = np.nan
        mid = (J[L_HIP] + J[R_HIP]) / 2
        J = (J - mid) * flip + 0.0 if np.isfinite(mid).all() else np.full_like(J, np.nan)  # + 0.0: no -0.0
        lost = ~np.isfinite(J).all(axis=1)
        J[lost] = 0.0
        f: dict[str, Any] = {"t": round(float(t[i]), 6), "clipFrame": int(numbers[i]), "joints": J.round(5).tolist()}
        for key, arr in (("racketTip", tip), ("racketThroat", throat)):
            if arr is not None and np.isfinite(arr[i]).all() and np.isfinite(mid).all():
                f[key] = ((arr[i] - mid) * flip + 0.0).round(5).tolist()
        if pix is not None:
            f["px"] = [px_point(row[:2]) for row in pix[i]]
        if vis is not None:
            f["visibility"] = [round(float(v), 3) if math.isfinite(v) else 0.0 for v in vis[i]]
        frames.append(f)
    contact = int(np.flatnonzero(keep == ci)[0])
    run = np.asarray([f["clipFrame"] for f in frames])
    lo_run = hi_run = contact
    while lo_run > 0 and run[lo_run] - run[lo_run - 1] == 1:
        lo_run -= 1
    while hi_run < len(run) - 1 and run[hi_run + 1] - run[hi_run] == 1:
        hi_run += 1

    meta: dict[str, Any] = {
        "hand": hand,
        "hit_id": hid,
        "auto": True,
        "source": SOURCE,
        "clock": "the phone's audio clock, seconds (the hit table's t_contact_s)",
        "contact_from": how,
        "t_contact_s": round(heard, 6) if how == "sound" else None,  # when the racket's sound reached the phone
        "sound_travel_s": round(travel, 6) if how == "sound" else None,
        "t_hit_s": round(tc, 6) if how == "sound" else None,  # the moment of contact: t_contact_s - sound_travel_s
        "first_frame": int(numbers[lo]),  # the clip's frame number of frames[0]
        "full_rate_frames": [lo_run, hi_run],  # frames[lo..hi] are consecutive clip frames, contact among them
        "coordinateSystem": COORDINATE_SYSTEM,
        "coordinates": "metres, hip-centred, y up (MediaPipe's world turned a half-turn about z); "
                       "a joint that wasn't found is [0, 0, 0]",
    }
    for key, value in (metadata or {}).items():
        if key not in meta:
            meta[key] = value
    return {"id": hid, "fps": round(rate, 4), "contactFrame": contact, "frames": frames, "metadata": meta}


def swing_path(session: str, hit_id: str, sessions_dir: Path = PROCESSED_SESSIONS) -> Path:
    return sessions_dir / session / "swings" / f"{_file_name(hit_id)}.json"


def write_swing(session: str, record: dict[str, Any], sessions_dir: Path = PROCESSED_SESSIONS) -> Path:
    """Write swings/<hit_id>.json. Returns its path."""
    path = swing_path(session, record["id"], sessions_dir)
    return _write_atomic(path, (json.dumps(record, allow_nan=False) + "\n").encode("utf-8"))


def write_swings(session: str, records: dict[str, dict[str, Any]], folder: Path) -> list[Path]:
    """measure.build's skeleton files: each record (hit_id -> swing_record) as folder/<hit_id>.json. Then the
    files an earlier build of this session wrote and this one didn't are removed: names exactly
    <session>-<number>.json, measure.build's hit ids, because hits are numbered again on every build and a
    stale skeleton must never be read as another hit's. Any other file in the folder is left alone.
    Returns the paths written."""
    written = []
    for hid, record in records.items():
        if record.get("id") != hid:
            raise HitFileError(f"record for {hid!r} has id {record.get('id')!r}")
        data = (json.dumps(record, allow_nan=False) + "\n").encode("utf-8")
        written.append(_write_atomic(Path(folder) / f"{_file_name(hid)}.json", data))
    ours = re.compile(re.escape(session) + r"-\d+\.json")
    keep = {p.name for p in written}
    if Path(folder).is_dir():
        for old in Path(folder).glob("*.json"):
            if old.name not in keep and ours.fullmatch(old.name):
                old.unlink()
    return written


# ---- reading them back ------------------------------------------------------------------------------

def _hit_table_rows(session: str, sessions_dir: Path) -> tuple[dict[str, dict[str, Any]] | None, Any, str | None]:
    """Every hit in the session's hit table by hit id (a reference player's too), a HitTable holding all of
    them for vision_check, and why there are none."""
    from dataclasses import replace

    from coach.hits import HitTableError, load_table, read_parquet

    path = sessions_dir / session / "hits.parquet"
    if not path.is_file():
        return None, None, "no hits.parquet yet, so the files were checked on their own"
    try:
        table = load_table(session, sessions_dir)  # checks the contract
        rows = read_parquet(path)  # every player's rows: the measuring step writes files for all of them
    except (HitTableError, OSError, ValueError) as exc:
        return None, None, f"hits.parquet can't be read ({exc}), so the files were checked on their own"
    return {str(r["hit_id"]): r for r in rows}, replace(table, rows=rows), None


def _check_overlay(path: Path, raw_dir: Path, session: str) -> list[str]:
    problems: list[str] = []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return [f"not readable JSON ({exc})"]
    if not isinstance(data, dict):
        return ["not a JSON object"]
    if str(data.get("hit_id")) != path.stem:
        problems.append(f"hit_id {data.get('hit_id')!r} doesn't match the file name")
    if data.get("auto") is not True:
        problems.append('"auto" is not true: overlays must come from the automatic values')
    contact, wall = data.get("contact"), data.get("wall")
    if not isinstance(contact, dict) or not isinstance(wall, dict):
        return problems + ['needs "contact" and "wall" objects']
    skel = contact.get("skeleton_px")
    if not isinstance(skel, list) or len(skel) != N_JOINTS:
        problems.append(f"contact.skeleton_px must list {N_JOINTS} joints")
    clip = raw_dir / session / "phone" / str(data.get("clip"))
    for name, part in (("contact", contact), ("wall", wall)):
        image = part.get("image")
        if isinstance(image, str) and image:
            target = (path.parent / image).resolve()
            if not target.is_relative_to(path.parent.resolve()):
                problems.append(f"{name}.image is outside the overlays folder")
            elif not target.is_file():
                problems.append(f"{name}.image {image} is missing")
        elif not isinstance(part.get("frame"), int):
            problems.append(f"{name} has neither an image nor a frame number")
        elif not clip.is_file():
            problems.append(f"{name} has no image and the clip {clip.name} isn't in {clip.parent}")
    return problems


def _check_swing(path: Path, row: dict[str, Any] | None) -> tuple[list[str], dict[str, Any] | None]:
    from coach.own_swing import OwnSwingError, align
    from physics.skeleton import to_array

    try:
        swing = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return [f"not readable JSON ({exc})"], None
    if not isinstance(swing, dict) or not isinstance(swing.get("frames"), list) or not swing["frames"]:
        return ["not a Swing (no frames)"], None
    problems: list[str] = []
    if str(swing.get("id")) != path.stem:
        problems.append(f"id {swing.get('id')!r} doesn't match the file name")
    try:
        P = to_array(swing)
    except (KeyError, TypeError, ValueError) as exc:
        return problems + [f"joints can't be read ({exc})"], None
    times = np.array([float(f.get("t", np.nan)) for f in swing["frames"]])
    if not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        problems.append("frame times are not increasing")
    cf = swing.get("contactFrame")
    if not isinstance(cf, int) or not 0 <= cf < len(times):
        problems.append(f"contactFrame {cf!r} is not a frame of this swing")
        cf = None
    tc = None if row is None else row.get("t_contact_s")
    tc = float(tc) if isinstance(tc, (int, float)) and math.isfinite(float(tc)) else None
    hit = None if tc is None else moment_of_contact(tc, swing)
    info: dict[str, Any] = {"frames": len(times)}
    if cf is not None:
        info["joints_found_at_contact"] = int(np.isfinite(P[cf, :N_JOINTS]).all(axis=1).sum())
        if hit is not None and len(times) > 1 and times[0] <= hit <= times[-1]:
            period = float(np.median(np.diff(times)))
            if abs(times[cf] - hit) > period:
                problems.append(f"contactFrame is {1000 * (times[cf] - hit):+.1f} ms from the moment of contact "
                                "(the hit table's t_contact_s less the racket sound's travel)")
    if not problems:
        try:
            _, how = align(swing, tc)
            info["contact_from"] = how
        except OwnSwingError as exc:
            problems.append(f"own_swing can't align it: {exc}")
    return problems, info


def check_session(session: str, sessions_dir: Path = PROCESSED_SESSIONS, raw_dir: Path = RAW_SESSIONS) -> dict[str, Any]:
    """Read every overlay and swing file of a session back the way the coach does, and list the problems.

    With a hits.parquet, overlays also go through coach.vision_check.load_overlay (pictures included),
    swings are checked against each hit's moment of contact (its t_contact_s less the racket sound's travel the
    file records), and hits with no file are counted.
    """
    base = sessions_dir / session
    rows, table, why = _hit_table_rows(session, sessions_dir)
    report: dict[str, Any] = {"session": session, "hit_table": why or "read", "overlays": {}, "swings": {}}

    files = sorted((base / "overlays").glob("*.json"))
    problems: dict[str, list[str]] = {}
    for path in files:
        found = _check_overlay(path, raw_dir, session)
        if not found and table is not None:
            from coach.vision_check import VisionCheckError, load_overlay

            if path.stem not in rows:
                found = ["no hit with this id in hits.parquet"]
            else:
                try:
                    load_overlay(table, path.stem, sessions_dir, raw_dir)
                except VisionCheckError as exc:
                    found = [f"vision_check can't load it: {exc}"]
        if found:
            problems[path.stem] = found
    report["overlays"] = {"files": len(files), "read_back": len(files) - len(problems), "problems": problems}

    files = sorted((base / "swings").glob("*.json"))
    problems, joints_at_contact = {}, []
    for path in files:
        row = None if rows is None else rows.get(path.stem)
        if rows is not None and row is None:
            problems[path.stem] = ["no hit with this id in hits.parquet"]
            continue
        found, info = _check_swing(path, row)
        if found:
            problems[path.stem] = found
        elif info and "joints_found_at_contact" in info:
            joints_at_contact.append(info["joints_found_at_contact"])
    report["swings"] = {"files": len(files), "read_back": len(files) - len(problems), "problems": problems,
                        "median_joints_found_at_contact": (int(np.median(joints_at_contact))
                                                           if joints_at_contact else None)}
    if rows is not None:
        have_o = {p.stem for p in (base / "overlays").glob("*.json")}
        have_s = {p.stem for p in (base / "swings").glob("*.json")}
        report["hits_without"] = {"overlay": sorted(set(rows) - have_o), "swing": sorted(set(rows) - have_s)}
    return report


def summary(report: dict[str, Any]) -> str:
    lines = [f"Session {report['session']}: hit table {report['hit_table']}."]
    for kind in ("overlays", "swings"):
        r = report[kind]
        lines.append(f"{kind}: {r['files']} files, {r['read_back']} read back")
        for hid, found in sorted(r["problems"].items()):
            lines.append(f"  {hid}: " + "; ".join(found))
    med = report["swings"].get("median_joints_found_at_contact")
    if med is not None:
        lines.append(f"swings: median {med} of {N_JOINTS} joints found at contact")
    for kind, ids in (report.get("hits_without") or {}).items():
        if ids:
            lines.append(f"hits with no {kind} file: {len(ids)} ({', '.join(ids[:5])}{', ...' if len(ids) > 5 else ''})")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m measure.hit_files", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check", help="read a session's overlay and swing files back the way the coach does")
    c.add_argument("session", help="folder name in data/processed/sessions, e.g. 2026-12-05-sat")
    c.add_argument("--sessions-dir", type=Path, default=PROCESSED_SESSIONS)
    c.add_argument("--raw-dir", type=Path, default=RAW_SESSIONS)
    c.add_argument("--json", action="store_true", help="print the report as JSON")
    args = ap.parse_args(argv)
    if not (args.sessions_dir / args.session).is_dir():
        print(f"no session folder {args.sessions_dir / args.session}", file=sys.stderr)
        return 2
    report = check_session(args.session, args.sessions_dir, args.raw_dir)
    print(json.dumps(report, indent=2) if args.json else summary(report))
    bad = report["overlays"]["problems"] or report["swings"]["problems"]
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
