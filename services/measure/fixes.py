"""Hand fixes from the click-to-fix page, /ghost/fix: a hit's ball on the front wall and its contact frame.
Owner: aryan.

Plan v3 Prompt 8, part 2. The page (app/ghost/fix/) shows one flagged hit at a time: a hit that isn't
clean, or whose src_contact, src_wall_time or src_wall_point is failed or empty. It shows the frame where
the ball meets the front wall, where aryan clicks the ball, then the contact frame, which he moves one
frame at a time. Enter saves. Each save is one line appended to

    data/processed/sessions/<name>/fixes.jsonl      (git-ignored; lines are only ever added)

holding the time, the hit, what changed and the old values. An undo is another line,
{"action": "undo", "undoes": <fix id>}; nothing is deleted. The fix in force for a hit is its latest
fix that no undo took back, and each fix holds the hit's whole hand state (ball click and contact
frame), so the latest one is all that counts.

measure.build applies the fix in force for every hit each time it runs (apply_fixes, one line in
build.measure_take), so a rebuild keeps the fixes. It sets that hit's source column to "hand": the
hit table contract's word for hand-clicked (SOURCE_VALUES in coach/hit_table.py, and the src_* row of
docs/showcase/SHOWCASE.md, which already allow auto, hand and failed, so the contract doesn't change).
flags also says "contact frame hand-clicked", "wall point hand-clicked" or "wall time hand-clicked". The
mark goes wherever the row goes: every reader of hits.parquet sees src_* and flags, and any number
worked out from a hand-clicked value (speed, flight time, miss distance, the body and watch numbers at a
hand contact) sits in a row that says so.

How a click becomes numbers (in measure.build, on every rebuild):

- Ball on the wall. The click is kept as pixels in the clip's own frame (x right, y down, as the
  video plays, autorotated) plus the frame number. With the session's wall mapping, the four clicked
  wall points in data/raw/sessions/<name>/pilot_eye.yaml (`wall_px`, one set per phone spot, the layout
  in measure/pilot.py) for the spot the clip was filmed from, it becomes wall_x_m, wall_y_m and miss_m,
  with src_wall_point "hand", and the hit's speed is solved again with that wall point instead of the
  target, with its launch angles beside it (measure/launch.py). With no mapping, the pixels stay in
  fixes.jsonl, the columns stay empty, and flags says "wall point clicked, not mapped: <why>". The next
  rebuild after the wall clicks are added maps them.
  The clip's spot is its pilot recording's spot (session.yaml pilot.recordings, measure.pilot.spot_of),
  else session.yaml phone.spot.
- Contact frame. contact_frame becomes the clicked frame, src_contact "hand", and t_contact_s becomes
  that frame's time plus the racket sound's travel to the phone (d2 / c), so t_contact_s keeps the
  heard-time meaning the flight-time sum in acoustic/flight.py uses. The watch and body numbers are then
  measured at it. Its timing uncertainty is half a frame.
- Wall time. When the hit had no wall sound, or the wall frame was moved away from where the wall sound
  puts it, t_wall_s becomes that frame's time plus the wall sound's travel (d3 / c), with
  src_wall_time "hand" and half a frame of uncertainty. The flight time is then exactly the frames'
  time difference.

Which frame the page opens on: the moment each sound was made, its heard time less its travel time
from the session's geometry (about 15 ms for the racket and 29 ms for the wall from spot A: 3 and 7
frames at 240 fps; measure/timing.py). measure.build's own contact_frame is now that same moment, so
the difference the page shows between the two is 0 frames, unless the table was built before 3 Dec 2026,
when contact_frame was the frame nearest the heard time. Accepting the opening frame saves nothing: a
contact is saved only when it was moved.

A hit is found again after a rebuild by its clip and its racket sound's time (within MATCH_S), not by
hit_id, because hit numbers can shift when a rebuild finds a different number of hits.

The page's API (pipeline/server.py; every route validates its session against the sessions that have a
hits.parquet and its hit against that table, and never takes a path):

    GET  /fix/sessions                          {"sessions": [names]}
    GET  /fix/{session}/hits                    the flagged hits, with their frames, windows and fixes
    GET  /fix/{session}/frame?hit=<id>&frame=N  one frame of the hit's clip as a JPEG
    POST /fix/{session}/save   {hit_id, contact_frame?, wall_frame?, ball_px?}
    POST /fix/{session}/undo   {hit_id}

Frames: each frame is cut from the local clip in data/raw/sessions/<name>/phone/ by ffmpeg, seeking by
the frame's own time stamp and checking every frame it returns against the clip's time stamps, so a
frame number never lands a frame off. Without ffmpeg (or if that check fails) OpenCV reads the clip
forward from its start, which is exact but slow on a long clip.

Run from services/:

    python -m measure.fixes 2026-12-03-pilot      the fixes in force, as the next rebuild will apply them
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
import threading
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np

from coach.hit_table import SOURCE_VALUES
from coach.hits import PROCESSED_SESSIONS, RAW_SESSIONS, read_parquet
from measure.launch import LAUNCH_COLUMNS, LAUNCH_REASONS, NO_LAUNCH_TIME
from measure.timing import travel_s  # (racket, wall) sound travel to the phone; tests import it from here

FIXES_FILE = "fixes.jsonl"
SCHEMA = 1
HAND = "hand"  # the contract's src_* value for a hand-clicked number
if HAND not in SOURCE_VALUES:  # pragma: no cover - a contract change would have to update this module
    raise ImportError("coach/hit_table.py SOURCE_VALUES no longer has 'hand'")
MATCH_S = 0.05  # a fix belongs to the racket sound within this many seconds of its own, in the same clip
CONTACT_REACH = 60  # frames either side of where the racket sound was made that a hand contact may sit
WALL_REACH = 60  # frames either side of the wall frame's opening frame
GUESS_FLIGHT_S = 0.15  # the wall frame's opening guess when a session has no flight time at all (a guess, said so)
WALL_MARGIN_M = 0.25  # a click mapped this far outside the front wall still counts as on it
WALL_TOP_M = 5.0  # higher than this above the floor is off the wall (the out line is 4.57 m)
SESSION_RE = re.compile(r"^\d{4}-\d{2}-\d{2}-[A-Za-z0-9_-]{1,60}$")
JPEG_CACHE = 400  # frames kept in memory by the page's service
WINDOW_BEFORE, WINDOW_AFTER = 4, 10  # frames cut around a requested one, so stepping is instant
JPEG_QUALITY_FFMPEG = "3"  # ffmpeg's -q:v (2 best .. 31 worst)
JPEG_QUALITY_CV2 = 90
OLD_COLUMNS = ("contact_frame", "t_contact_s", "src_contact", "t_wall_s", "src_wall_time", "wall_x_m", "wall_y_m",
               "src_wall_point", "clean")
BALL_REASONS = ("speed uses the taped hitting spot", "speed assumes the ball hit the target")
BALL_COLUMNS = ("flight_time_s", "speed_launch_mps", "speed_launch_unc_mps", "speed_wall_mps")


class FixError(ValueError):
    """A request or a file the fixes code can't use. status is the HTTP status the page gets."""

    def __init__(self, message: str, status: int = 422):
        super().__init__(message)
        self.status = status


# ---- fixes.jsonl ----------------------------------------------------------------------------------

def processed_dir_for(raw_folder: str | Path) -> Path | None:
    """data/processed/sessions/<name> for a session folder data/raw/sessions/<name>; None for a folder kept
    anywhere else (a test, a copy), whose build then reads no fixes."""
    f = Path(raw_folder).expanduser().resolve()
    if f.parent.name != "sessions" or f.parent.parent.name != "raw":
        return None
    return f.parent.parent.parent / "processed" / "sessions" / f.name


def _finite(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _frame_no(x: Any) -> bool:
    return isinstance(x, int) and not isinstance(x, bool) and x >= 0


def valid_record(rec: Any) -> bool:
    """A line fixes.jsonl may hold: a fix or an undo, with the hit's clip and racket sound time."""
    if not isinstance(rec, dict) or not isinstance(rec.get("id"), str) or not isinstance(rec.get("clip"), str):
        return False
    if not _finite(rec.get("sound_t_contact_s")):
        return False
    if rec.get("action") == "undo":
        return isinstance(rec.get("undoes"), str)
    if rec.get("action") != "fix":
        return False
    contact, wall = rec.get("contact"), rec.get("wall")
    if contact is None and wall is None:
        return False
    if contact is not None and not (isinstance(contact, dict) and _frame_no(contact.get("frame"))):
        return False
    if wall is not None:
        px = wall.get("ball_px") if isinstance(wall, dict) else None
        if not (isinstance(wall, dict) and _frame_no(wall.get("frame")) and wall.get("time") in ("sound", HAND)
                and isinstance(px, list) and len(px) == 2 and all(_finite(v) for v in px)):
            return False
    return True


def read_records(path: Path) -> tuple[list[dict[str, Any]], int]:
    """(the readable records in file order, how many lines couldn't be read). A missing file has none."""
    if not path.is_file():
        return [], 0
    good, bad = [], 0
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except ValueError:
            bad += 1
            continue
        if valid_record(rec):
            good.append(rec)
        else:
            bad += 1
    return good, bad


def append_record(path: Path, record: dict[str, Any]) -> None:
    if not valid_record(record):
        raise FixError("refusing to write a malformed fix", 500)
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, separators=(",", ":"), allow_nan=False)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(line + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def same_clip(a: Any, b: Any) -> bool:
    return str(a).lower() == str(b).lower()


def in_force(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The fix in force for each hit, in the order the hits were first fixed: the hit's latest fix that no
    undo took back. A hit is a clip plus a racket sound time (within MATCH_S)."""
    groups: list[dict[str, Any]] = []
    owner: dict[str, dict[str, Any]] = {}
    for rec in records:
        if rec["action"] == "undo":
            g = owner.get(rec["undoes"])
            if g is not None:
                g["stack"] = [r for r in g["stack"] if r["id"] != rec["undoes"]]
            continue
        g = next((g for g in groups if same_clip(g["clip"], rec["clip"])
                  and abs(g["t"] - rec["sound_t_contact_s"]) < MATCH_S), None)
        if g is None:
            g = {"clip": rec["clip"], "t": rec["sound_t_contact_s"], "stack": []}
            groups.append(g)
        g["stack"].append(rec)
        owner[rec["id"]] = g
    return [g["stack"][-1] for g in groups if g["stack"]]


def match_rows(rows: list[dict[str, Any]], fixes: list[dict[str, Any]]) -> tuple[list[tuple[dict, dict]], list[dict]]:
    """Pair each fix with the row of the same clip whose t_contact_s (the racket sound's, before any fix) is
    nearest its sound_t_contact_s, within MATCH_S. Returns (pairs, fixes no row matched)."""
    pairs, missed, taken = [], [], set()
    for fix in fixes:
        best, best_dt = None, MATCH_S
        for i, row in enumerate(rows):
            t = row.get("t_contact_s")
            if i in taken or not same_clip(row.get("clip"), fix["clip"]) or not _finite(t):
                continue
            dt = abs(float(t) - float(fix["sound_t_contact_s"]))
            if dt < best_dt:
                best, best_dt = i, dt
        if best is None:
            missed.append(fix)
        else:
            taken.add(best)
            pairs.append((rows[best], fix))
    return pairs, missed


# ---- the wall mapping --------------------------------------------------------------------------------

@dataclass(frozen=True)
class WallMap:
    spot: str
    h: np.ndarray  # pixels -> (metres from the left wall as the camera sees it, metres above the floor)
    basis: str


def spot_for(raw: dict[str, Any], clip: str, cam_spot: Any) -> str | None:
    """The phone spot a clip was filmed from: its pilot recording's spot when session.yaml lists
    pilot.recordings (measure.pilot.spot_of), else the session's phone.spot (the row's cam_spot)."""
    from measure.pilot import spot_of

    recs = (raw.get("pilot") or {}).get("recordings") if isinstance(raw.get("pilot"), dict) else None
    if isinstance(recs, dict):
        stem = Path(str(clip)).stem.lower()
        for n, name in recs.items():
            if Path(str(name)).stem.lower() == stem:
                try:
                    return spot_of(int(n), raw)
                except (TypeError, ValueError):
                    break
    return str(cam_spot).strip().upper() if cam_spot else None


def wall_map(eye: dict[str, Any], spot: str | None) -> tuple[WallMap | None, str]:
    """The front wall's pixel-to-metre map for one phone spot from pilot_eye.yaml's wall_px, or (None, why)."""
    from measure.pilot import wall_homography

    if spot is None:
        return None, "the clip's phone spot isn't known (session.yaml phone.spot or pilot.recordings)"
    clicks = eye.get("wall_px") if isinstance(eye.get("wall_px"), dict) else {}
    points = {str(k).strip().upper(): v for k, v in clicks.items()}.get(spot)
    if not isinstance(points, dict):
        return None, f"no wall clicks for spot {spot} in pilot_eye.yaml (wall_px)"
    try:
        h, names = wall_homography(points)
    except (KeyError, TypeError, ValueError) as exc:  # measure.pilot.PilotError is a ValueError
        return None, f"pilot_eye.yaml wall_px {spot} can't map the wall ({exc})"
    how = "four hand-clicked wall points" if len(names) == 4 and not any(n.startswith("out") for n in names) else \
        f"{len(names)} hand-clicked wall points ({', '.join(names)})"
    return WallMap(spot, h, f"pilot_eye.yaml wall_px {spot}: {how}"), ""


def map_ball(wm: WallMap, ball_px: Any, geo: Any) -> dict[str, Any]:
    """Where a clicked ball is on the front wall: from the forehand side wall and above the floor (metres),
    its court point and its miss from the session's target, and whether it is on the wall at all."""
    from measure.pilot import COURT_WIDTH_M, apply_h

    x_left, y = (float(v) for v in apply_h(wm.h, [list(ball_px)])[0])
    on = (math.isfinite(x_left) and math.isfinite(y) and -WALL_MARGIN_M <= x_left <= COURT_WIDTH_M + WALL_MARGIN_M
          and -WALL_MARGIN_M <= y <= WALL_TOP_M)
    point = np.array([x_left, y, 0.0])
    miss = math.hypot(point[0] - float(geo.target[0]), point[1] - float(geo.target[1])) if on else None
    return {"on_wall": bool(on), "point": point, "wall_x_m": round(float(geo.x_from_forehand(x_left)), 4),
            "wall_y_m": round(y, 4), "miss_m": None if miss is None else round(float(miss), 4)}


def _geometry(session_geo: Any, block: Any, clip: str) -> Any:
    """The geometry a hit is measured with: the session's, for the hand that hit its block (as measure.build)."""
    from reference.hands import geometry_for, hand_for

    return geometry_for(session_geo, hand_for(session_geo, block, clip))


# ---- measure.build's hook --------------------------------------------------------------------------------

def _drop(reasons: list[str], *prefixes: str) -> None:
    reasons[:] = [r for r in reasons if not any(r == p or r.startswith(p + ":") for p in prefixes)]


def apply_one(row: dict[str, Any], fix: dict[str, Any], frames: Any, geo: Any, wm: WallMap | None, wm_why: str,
              sound_hit: dict[str, Any] | None = None) -> list[str]:
    """Apply one fix to one row in place (see the module doc). Returns the columns it changed."""
    reasons: list[str] = row.setdefault("_reasons", [])
    n = 0 if frames is None else int(frames.t.size)
    half = 0.5 / float(frames.fps) if frames is not None and frames.fps else 0.0
    c_unc = float((sound_hit or {}).get("t_racket_unc_ms") or 0.0) / 1000.0
    w_unc = float((sound_hit or {}).get("t_wall_unc_ms") or 0.0) / 1000.0
    t2, _ = travel_s(geo)
    changed: list[str] = []

    contact = fix.get("contact")
    if contact is not None:
        f = int(contact["frame"])
        if not 0 <= f < n:
            reasons.append("hand contact not applied: frame outside the video")
        else:
            row["contact_frame"] = f
            row["t_contact_s"] = round(float(frames.t[f]) + t2, 6)
            row["src_contact"] = HAND
            c_unc = half
            _drop(reasons, "contact outside the video")
            reasons.append("contact frame hand-clicked")
            changed += ["contact_frame", "t_contact_s"]

    wall = fix.get("wall")
    point = None
    if wall is not None:
        if wm is None:
            reasons.append(f"wall point clicked, not mapped: {wm_why}")
        else:
            m = map_ball(wm, wall["ball_px"], geo)
            if not m["on_wall"]:
                reasons.append("wall point clicked, maps off the front wall")
            else:
                point = m["point"]
                row.update(wall_x_m=m["wall_x_m"], wall_y_m=m["wall_y_m"], miss_m=m["miss_m"], src_wall_point=HAND)
                reasons.append("wall point hand-clicked")
                changed += ["wall_x_m", "wall_y_m", "miss_m"]
        if wall["time"] == HAND or row.get("t_wall_s") is None:
            f = int(wall["frame"])
            if not 0 <= f < n:
                reasons.append("hand wall time not applied: frame outside the video")
            else:
                _, t3 = travel_s(geo, point)
                row["t_wall_s"] = round(float(frames.t[f]) + t3, 6)
                row["src_wall_time"] = HAND
                w_unc = half
                _drop(reasons, "no wall sound")
                reasons.append("wall time hand-clicked")
                changed.append("t_wall_s")

    if changed and _finite(row.get("t_wall_s")) and _finite(row.get("t_contact_s")):
        from measure.build import ball_numbers

        for col in BALL_COLUMNS + LAUNCH_COLUMNS:
            row[col] = None
        _drop(reasons, *BALL_REASONS, "no ball speed", *LAUNCH_REASONS)
        ball, why = ball_numbers(geo, float(row["t_contact_s"]), c_unc, float(row["t_wall_s"]), w_unc,
                                 wall_xyz=point)  # with a mapped point, also the launch angles (measure/launch.py)
        row.update(ball)
        reasons += why
        changed += [c for c in BALL_COLUMNS + LAUNCH_COLUMNS if c in ball]
    elif point is not None:
        reasons.append(NO_LAUNCH_TIME)
    return changed


def apply_fixes(rows: list[dict[str, Any]], session: Any, take: Any, frames: Any, geo: Any,
                sound: dict[str, Any] | None = None, *, path: Path | None = None) -> dict[str, Any] | None:
    """measure.build's hook: apply the fix in force for each of one clip's rows, in place, before the watch and
    body numbers are measured. rows: build.sound_rows' rows (t_contact_s still the racket sound's).

    Returns the clip's report entry for summary.json, or None when the session has no fixes file or none of
    its fixes is for this clip."""
    if path is None:
        folder = processed_dir_for(session.folder)
        if folder is None:
            return None
        path = folder / FIXES_FILE
    if not path.is_file():
        return None
    records, bad = read_records(path)
    mine = [f for f in in_force(records) if same_clip(f["clip"], take.clip.name)]
    if not mine:
        return None
    from measure.pilot import load_eye

    try:
        eye = load_eye(session.folder)
    except Exception as exc:  # noqa: BLE001 - a broken pilot_eye.yaml means no mapping, never a failed build
        eye, eye_why = {}, f"pilot_eye.yaml unreadable ({type(exc).__name__})"
    else:
        eye_why = ""
    spot = spot_for(session.raw, take.clip.name, session.cam_spot)
    wm, wm_why = wall_map(eye, spot)
    wm_why = eye_why or wm_why
    hits = (sound or {}).get("hits") or []
    pairs, missed = match_rows(rows, mine)
    applied = 0
    for row, fix in pairs:
        sound_hit = min(hits, key=lambda h: abs(float(h.get("t_racket_s", math.inf)) - float(row["t_contact_s"])),
                        default=None)
        if apply_one(row, fix, frames, geo, wm, wm_why, sound_hit):
            applied += 1
    return {"file": str(path), "in_force": len(mine), "applied": applied, "unreadable_lines": bad,
            "wall_mapping": wm.basis if wm is not None else f"none: {wm_why}",
            "not_matched": [{"fix": f["id"], "hit_id": f.get("hit_id"), "sound_t_contact_s": f["sound_t_contact_s"]}
                            for f in missed]}


# ---- frames from the clip ----------------------------------------------------------------------------

def _split_jpegs(data: bytes) -> list[bytes]:
    out, i = [], 0
    while True:
        s = data.find(b"\xff\xd8", i)
        if s < 0:
            return out
        e = data.find(b"\xff\xd9", s + 2)
        if e < 0:
            return out
        out.append(data[s:e + 2])
        i = e + 2


def decode_ffmpeg(clip: Path, pts: np.ndarray, a: int, b: int) -> dict[int, bytes]:
    """Frames a..b (container order) as JPEGs, cut by ffmpeg after a seek to just before frame a's time stamp.
    Every frame ffmpeg returns is named by its own time stamp, so a seek that lands elsewhere can't shift
    them; a frame of a..b that doesn't come back raises FixError."""
    if pts.size < 2:
        raise FixError(f"{clip.name}: fewer than 2 frame time stamps", 503)
    step = float(np.median(np.diff(pts)))
    ss = float(pts[a]) - 0.5 * (float(pts[a] - pts[a - 1]) if a > 0 else step)
    cmd = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "info", "-copyts", "-seek_timestamp", "1",
           "-ss", f"{ss:.6f}", "-i", str(clip), "-frames:v", str(b - a + 3), "-vf", "showinfo",
           "-f", "image2pipe", "-c:v", "mjpeg", "-q:v", JPEG_QUALITY_FFMPEG, "-"]
    try:
        p = subprocess.run(cmd, capture_output=True, timeout=60, check=True)
    except (OSError, subprocess.SubprocessError) as exc:
        raise FixError(f"ffmpeg could not cut frames {a}-{b} of {clip.name}: {type(exc).__name__}", 503) from exc
    times = [float(m) for line in p.stderr.splitlines() if b"Parsed_showinfo" in line and b" n:" in line
             for m in re.findall(rb"pts_time:\s*(-?[0-9.]+(?:e-?[0-9]+)?)", line)[:1]]
    jpegs = _split_jpegs(p.stdout)
    if not jpegs or len(times) < len(jpegs):
        raise FixError(f"ffmpeg returned frames of {clip.name} without their time stamps", 503)
    out: dict[int, bytes] = {}
    tol = 0.25 * step
    for t, jpg in zip(times, jpegs):
        i = int(np.argmin(np.abs(pts - t)))
        if abs(float(pts[i]) - t) <= tol and a <= i <= b:
            out[i] = jpg
    missing = [i for i in range(a, b + 1) if i not in out]
    if missing:
        raise FixError(f"ffmpeg's frames of {clip.name} don't line up with its time stamps (missing {missing[:3]})", 503)
    return out


def decode_cv2(clip: Path, a: int, b: int) -> dict[int, bytes]:
    """Frames a..b as JPEGs, read forward from the clip's first frame (no seeking: exact, slow on long clips)."""
    import cv2

    cap = cv2.VideoCapture(str(clip))
    out: dict[int, bytes] = {}
    try:
        if not cap.isOpened():
            raise FixError(f"can't open {clip.name}", 503)
        for i in range(b + 1):
            if i < a:
                if not cap.grab():
                    break
                continue
            ok, img = cap.read()
            if not ok or img is None:
                break
            ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY_CV2])
            if ok:
                out[i] = buf.tobytes()
    finally:
        cap.release()
    if a not in out:
        raise FixError(f"frame {a} is past the end of {clip.name}", 422)
    return out


def jpeg_size(data: bytes) -> tuple[int, int]:
    """(width, height) of a JPEG."""
    import cv2

    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FixError("a frame couldn't be decoded", 503)
    return int(img.shape[1]), int(img.shape[0])


@dataclass
class ClipFrames:
    """One clip's frame clock, its container time stamps (for seeking) and its frame size."""

    path: Path
    frames: Any  # measure.frames.FrameClock
    mtime: float
    lock: threading.Lock = field(default_factory=threading.Lock)
    _pts: np.ndarray | None = None
    size: tuple[int, int] | None = None

    @property
    def count(self) -> int:
        return int(self.frames.t.size)

    def pts(self) -> np.ndarray:
        from measure.frames import FrameError, _container_times

        if self._pts is None:
            try:
                self._pts = _container_times(self.path)
            except FrameError as exc:
                raise FixError(str(exc), 503) from exc
        return self._pts


Decoder = Callable[[ClipFrames, int, int], dict[int, bytes]]


def default_decoder(clip: ClipFrames, a: int, b: int) -> dict[int, bytes]:
    if shutil.which("ffmpeg") and shutil.which("ffprobe"):
        try:
            pts = clip.pts()
            if pts.size >= b + 1:
                return decode_ffmpeg(clip.path, pts, a, b)
        except FixError:
            pass
    return decode_cv2(clip.path, a, b)


class JpegCache:
    def __init__(self, size: int = JPEG_CACHE):
        self.size = size
        self.items: OrderedDict[tuple[str, float, int], bytes] = OrderedDict()
        self.lock = threading.Lock()

    def get(self, key: tuple[str, float, int]) -> bytes | None:
        with self.lock:
            v = self.items.get(key)
            if v is not None:
                self.items.move_to_end(key)
            return v

    def put(self, key: tuple[str, float, int], value: bytes) -> None:
        with self.lock:
            self.items[key] = value
            self.items.move_to_end(key)
            while len(self.items) > self.size:
                self.items.popitem(last=False)


CACHE = JpegCache()


# ---- one session as the page sees it -------------------------------------------------------------------

def needs_look(row: dict[str, Any]) -> list[str]:
    """Why a hit is on the page's list (empty: it isn't): a source that failed or is empty, or not clean."""
    why = []
    for col, name in (("src_contact", "contact"), ("src_wall_time", "wall time"), ("src_wall_point", "wall point")):
        if row.get(col) in (None, "failed"):
            why.append(f"{name} {'failed' if row.get(col) == 'failed' else 'missing'}")
    if row.get("clean") is not True:
        why.append("not clean")
    return why


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _r(x: Any, nd: int = 6) -> float | None:
    return round(float(x), nd) if _finite(x) else None


class FixSession:
    """One session for the page: its hit table, clips, frame clocks, wall mapping and fixes."""

    def __init__(self, name: str, processed_root: Path, raw_root: Path, decoder: Decoder | None = None):
        self.name = name
        self.processed = processed_root / name
        self.raw = raw_root / name
        self.path = self.processed / FIXES_FILE
        self.decoder = decoder or default_decoder
        self.lock = threading.RLock()
        self._key: tuple | None = None
        self.rows: list[dict[str, Any]] = []
        self.by_id: dict[str, dict[str, Any]] = {}
        self.label = "MEASURED"
        self.geo: Any = None
        self.eye: dict[str, Any] = {}
        self.eye_why = ""
        self.clips: dict[str, ClipFrames] = {}

    # -- loading --
    def _mtime(self, p: Path) -> float | None:
        try:
            return p.stat().st_mtime
        except OSError:
            return None

    def load(self) -> None:
        """(Re)read the table, summary, session.yaml and pilot_eye.yaml when any of them changed."""
        from measure.pilot import EYE_FILE

        table = self.processed / "hits.parquet"
        key = tuple(self._mtime(p) for p in (table, self.processed / "summary.json", self.raw / "session.yaml",
                                              self.raw / EYE_FILE))
        if key == self._key:
            return
        if key[0] is None:
            raise FixError(f"no hits.parquet for session {self.name}: run measure.build first", 404)
        if key[2] is None:
            raise FixError(f"data/raw/sessions/{self.name}/session.yaml isn't on this computer: the frames come "
                           "from that session's clips", 404)
        from acoustic.geometry import load_geometry
        from coach.hits import HitTableError
        from measure.pilot import load_eye

        try:
            rows = read_parquet(table)
        except (HitTableError, OSError, ValueError) as exc:
            raise FixError(f"hits.parquet for {self.name} can't be read: {exc}", 503) from exc
        try:
            self.geo = load_geometry(self.raw / "session.yaml")
        except (OSError, ValueError) as exc:
            raise FixError(f"session.yaml for {self.name} can't be read: {exc}", 503) from exc
        try:
            self.eye, self.eye_why = load_eye(self.raw), ""
        except Exception as exc:  # noqa: BLE001 - a broken pilot_eye.yaml only means no mapping
            self.eye, self.eye_why = {}, f"pilot_eye.yaml unreadable ({type(exc).__name__})"
        try:
            summary = json.loads((self.processed / "summary.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            summary = {}
        self.label = "MOCK" if str(summary.get("label", "")).upper() == "MOCK" or self.geo.raw.get("mock") else "MEASURED"
        rows.sort(key=lambda r: (r.get("hit_no") if isinstance(r.get("hit_no"), int) else math.inf, str(r.get("hit_id"))))
        self.rows = rows
        self.by_id = {str(r["hit_id"]): r for r in rows if r.get("hit_id") is not None}
        self._key = key

    def row(self, hit_id: str) -> dict[str, Any]:
        row = self.by_id.get(hit_id)
        if row is None:
            raise FixError(f"no hit {hit_id!r} in {self.name}'s hits.parquet", 404)
        return row

    def clip(self, name: Any) -> ClipFrames:
        from capture.sidecar import SCHEMA as SIDECAR_SCHEMA
        from measure.frames import FrameError, frame_clock
        from sync.run import media_info

        name = str(name or "")
        if not name or Path(name).name != name:
            raise FixError("the hit has no clip name", 422)
        phone = self.raw / "phone" if (self.raw / "phone").is_dir() else self.raw
        path = phone / name
        if not path.is_file():
            match = [p for p in phone.iterdir() if p.is_file() and p.name.lower() == name.lower()] if phone.is_dir() else []
            if not match:
                raise FixError(f"{name} isn't in data/raw/sessions/{self.name}/phone", 404)
            path = match[0]
        if path.suffix.lower() == ".wav":
            raise FixError("sound only: no video to click", 422)
        mtime = path.stat().st_mtime
        cached = self.clips.get(path.name)
        if cached is not None and cached.mtime == mtime:
            return cached
        sidecar = None
        side = path.with_suffix(".json")
        if side.is_file():
            try:
                data = json.loads(side.read_text(encoding="utf-8"))
                sidecar = data if isinstance(data, dict) and data.get("schema") == SIDECAR_SCHEMA else None
            except (OSError, ValueError):
                sidecar = None
        try:
            frames = frame_clock(path, sidecar, media_info(path))
        except FrameError as exc:
            raise FixError(f"frame times of {path.name}: {exc}", 503) from exc
        if frames is None:
            raise FixError("sound only: no video to click", 422)
        cf = ClipFrames(path=path, frames=frames, mtime=mtime)
        self.clips[path.name] = cf
        return cf

    # -- frames --
    def frame(self, hit_id: str, n: int) -> bytes:
        with self.lock:
            self.load()
            clip = self.clip(self.row(hit_id).get("clip"))
        if not 0 <= n < clip.count:
            raise FixError(f"frame {n} is outside {clip.path.name} (0 to {clip.count - 1})", 422)
        key = (str(clip.path), clip.mtime, n)
        hit = CACHE.get(key)
        if hit is not None:
            return hit
        with clip.lock:
            hit = CACHE.get(key)
            if hit is not None:
                return hit
            a, b = max(0, n - WINDOW_BEFORE), min(clip.count - 1, n + WINDOW_AFTER)
            got = self.decoder(clip, a, b)
            for i, jpg in got.items():
                CACHE.put((str(clip.path), clip.mtime, i), jpg)
                if clip.size is None:
                    clip.size = jpeg_size(jpg)
        if n not in got:
            raise FixError(f"frame {n} of {clip.path.name} couldn't be read", 503)
        return got[n]

    def frame_size(self, hit_id: str, clip: ClipFrames, n: int) -> tuple[int, int]:
        if clip.size is None:
            clip.size = jpeg_size(self.frame(hit_id, n))
        return clip.size

    # -- fixes --
    def records(self) -> tuple[list[dict[str, Any]], int]:
        return read_records(self.path)

    def fix_for(self, row: dict[str, Any], records: list[dict[str, Any]]) -> dict[str, Any] | None:
        """The fix in force for a row: by hit id when the table already holds a hand contact (its t_contact_s is
        then no longer the sound's), else by clip and racket sound time."""
        force = in_force(records)
        if row.get("src_contact") == HAND:
            same = [f for f in force if same_clip(f["clip"], row.get("clip")) and f.get("hit_id") == row.get("hit_id")]
            if same:
                return same[-1]
        pairs, _ = match_rows([row], force)
        return pairs[0][1] if pairs else None

    def sound_t(self, row: dict[str, Any], records: list[dict[str, Any]]) -> float:
        """The racket sound's time for a row: its t_contact_s unless the table already holds a hand contact,
        when the latest record for the hit has it."""
        if row.get("src_contact") != HAND:
            return float(row["t_contact_s"])
        for rec in reversed(records):
            if same_clip(rec["clip"], row.get("clip")) and rec.get("hit_id") == row.get("hit_id"):
                return float(rec["sound_t_contact_s"])
        return float(row["t_contact_s"])

    def _median_flight_s(self) -> float | None:
        vals = [float(r["flight_time_s"]) for r in self.rows if _finite(r.get("flight_time_s")) and r["flight_time_s"] > 0]
        return float(np.median(vals)) if vals else None

    def hit_view(self, row: dict[str, Any], records: list[dict[str, Any]]) -> dict[str, Any]:
        """Everything the page needs to show one hit (the frames to open on, the frames it may step to with their
        times, the fix in force), each number with what it is."""
        if not _finite(row.get("t_contact_s")):
            raise FixError("no contact time", 422)
        clip = self.clip(row.get("clip"))
        ft = clip.frames.t
        g = _geometry(self.geo, row.get("block"), clip.path.name)
        t2, _ = travel_s(g)
        tc = float(row["t_contact_s"])
        contact_sound = clip.frames.index_of(tc - t2)
        if contact_sound is None:
            raise FixError("contact outside the video", 422)
        spot = spot_for(self.geo.raw, clip.path.name, row.get("cam_spot"))
        wm, why = wall_map(self.eye, spot)
        why = self.eye_why or why
        table_point = None
        if _finite(row.get("wall_x_m")) and _finite(row.get("wall_y_m")):
            table_point = np.array([g.x_from_forehand(float(row["wall_x_m"])), float(row["wall_y_m"]), 0.0])
        _, t3 = travel_s(g, table_point)
        wall_sound = None
        if _finite(row.get("t_wall_s")):
            wall_sound = clip.frames.index_of(float(row["t_wall_s"]) - t3)
            src = "hand-clicked wall time" if row.get("src_wall_time") == HAND else "the wall sound"
            wall_basis = f"when {src} was made (heard {1000 * t3:.1f} ms later)"
            wall_start = wall_sound
        else:
            flight = self._median_flight_s()
            if flight is None:
                flight = GUESS_FLIGHT_S
                wall_basis = (f"a guess: no wall sound, and no flight times in this session, so {1000 * flight:.0f} ms "
                              "after contact")
            else:
                wall_basis = f"an estimate: no wall sound, so the session's median flight time ({1000 * flight:.0f} ms) after contact"
            wall_start = clip.frames.index_of(float(ft[contact_sound]) + flight)
        if wall_start is None:
            raise FixError("the wall frame is outside the video", 422)
        wall_start = max(int(wall_start), contact_sound + 1)
        fix = self.fix_for(row, records)
        hand = None
        if fix is not None:
            hw = fix.get("wall") or {}
            hand = {"fix_id": fix["id"], "at": fix.get("at"),
                    "contact_frame": (fix.get("contact") or {}).get("frame"),
                    "wall_frame": hw.get("frame"), "ball_px": hw.get("ball_px"), "wall_time": hw.get("time"),
                    "mapped": fix.get("mapped")}

        def window(centre: int, reach: int, lo: int = 0) -> dict[str, Any]:
            a, b = max(lo, centre - reach), min(clip.count - 1, centre + reach)
            return {"first": a, "last": b, "t_s": [round(float(x), 5) for x in ft[a:b + 1]]}

        flags = [f for f in str(row.get("flags") or "").split("; ") if f]
        return {
            "hit_id": str(row["hit_id"]), "hit_no": row.get("hit_no"), "block": row.get("block"),
            "player_id": row.get("player_id"), "clip": clip.path.name, "event": row.get("event"),
            "why": needs_look(row), "flags": flags, "clean": row.get("clean") is True,
            "src": {"contact": row.get("src_contact"), "wall_time": row.get("src_wall_time"),
                    "wall_point": row.get("src_wall_point")},
            "fps": round(float(clip.frames.fps), 3), "frame_count": clip.count, "frame_times": clip.frames.source,
            "frame_size": None if clip.size is None else list(clip.size),
            "contact": {"start": contact_sound, "table_frame": row.get("contact_frame"),
                        "basis": (f"when the racket sound was made (heard {1000 * t2:.1f} ms later)"
                                  if row.get("src_contact") != HAND else "the hand-clicked contact"),
                        "travel_ms": round(1000 * t2, 2), "t_heard_s": _r(tc, 5),
                        "window": window(contact_sound, CONTACT_REACH)},
            "wall": {"start": wall_start, "sound_frame": wall_sound if row.get("src_wall_time") == "auto" else None,
                     "has_sound": _finite(row.get("t_wall_s")) and row.get("src_wall_time") == "auto",
                     "basis": wall_basis, "travel_ms": round(1000 * t3, 2), "t_heard_s": _r(row.get("t_wall_s"), 5),
                     "window": window(wall_start, WALL_REACH, lo=contact_sound + 1)},
            "table": {"wall_x_m": _r(row.get("wall_x_m"), 4), "wall_y_m": _r(row.get("wall_y_m"), 4),
                      "speed_launch_mps": _r(row.get("speed_launch_mps"), 2), "flight_time_s": _r(row.get("flight_time_s"), 5)},
            "mapping": ({"spot": spot, "ok": True, "basis": wm.basis} if wm is not None
                        else {"spot": spot, "ok": False, "why": why}),
            "hand": hand,
        }

    def hits_view(self) -> dict[str, Any]:
        with self.lock:
            self.load()
            records, bad = self.records()
            flagged, not_listed = [], []
            for row in self.rows:
                if not needs_look(row):
                    continue
                try:
                    flagged.append(self.hit_view(row, records))
                except FixError as exc:
                    not_listed.append({"hit_id": row.get("hit_id"), "why": str(exc)})
            return {"session": self.name, "label": self.label, "hits": len(self.rows), "flagged": flagged,
                    "not_listed": not_listed, "fixed": sum(1 for h in flagged if h["hand"]),
                    "fixes_file": f"data/processed/sessions/{self.name}/{FIXES_FILE}", "unreadable_lines": bad}

    def save(self, hit_id: str, contact_frame: int | None, wall_frame: int | None,
             ball_px: tuple[float, float] | list[float] | None) -> dict[str, Any]:
        """Append one fix for a hit (its whole hand state) and return the hit as the page now sees it."""
        with self.lock:
            self.load()
            row = self.row(hit_id)
            records, _ = self.records()
            view = self.hit_view(row, records)
            if contact_frame is None and wall_frame is None:
                raise FixError("nothing to save: move the contact frame or click the ball", 422)
            if (wall_frame is None) != (ball_px is None):
                raise FixError("a wall fix needs both the wall frame and the ball's pixel", 422)
            cw, ww = view["contact"]["window"], view["wall"]["window"]
            if contact_frame is not None and not cw["first"] <= contact_frame <= cw["last"]:
                raise FixError(f"contact frame {contact_frame} is outside {cw['first']}-{cw['last']}, the frames within "
                               f"{CONTACT_REACH} of where the racket sound was made", 422)
            contact_now = contact_frame if contact_frame is not None else view["contact"]["start"]
            mapped: dict[str, Any] | None = None
            wall_rec = None
            if wall_frame is not None and ball_px is not None:
                if not ww["first"] <= wall_frame <= ww["last"]:
                    raise FixError(f"wall frame {wall_frame} is outside {ww['first']}-{ww['last']}", 422)
                if wall_frame <= contact_now:
                    raise FixError("the wall frame must come after the contact frame", 422)
                clip = self.clip(row.get("clip"))
                w, h = self.frame_size(hit_id, clip, wall_frame)
                x, y = (float(v) for v in ball_px)
                if not (math.isfinite(x) and math.isfinite(y) and 0 <= x < w and 0 <= y < h):
                    raise FixError(f"the ball's pixel ({x}, {y}) is outside the {w} x {h} frame", 422)
                sound_frame = view["wall"]["sound_frame"]
                time = "sound" if sound_frame is not None and wall_frame == sound_frame else HAND
                wall_rec = {"frame": int(wall_frame), "ball_px": [round(x, 1), round(y, 1)], "frame_size": [w, h],
                            "time": time, "spot": view["mapping"]["spot"]}
                g = _geometry(self.geo, row.get("block"), clip.path.name)
                spot = view["mapping"]["spot"]
                wm, why = wall_map(self.eye, spot)
                if wm is None:
                    mapped = {"ok": False, "why": self.eye_why or why}
                else:
                    m = map_ball(wm, wall_rec["ball_px"], g)
                    mapped = ({"ok": True, "wall_x_m": m["wall_x_m"], "wall_y_m": m["wall_y_m"], "miss_m": m["miss_m"],
                               "basis": wm.basis} if m["on_wall"] else
                              {"ok": False, "why": "the click maps off the front wall", "wall_x_m": m["wall_x_m"],
                               "wall_y_m": m["wall_y_m"]})
            prior = view["hand"]["contact_frame"] if view["hand"] is not None else None
            opened_on = prior if prior is not None else view["contact"]["start"]
            changed = []
            if contact_frame is not None and contact_frame != row.get("contact_frame"):
                changed.append("contact_frame")
            if wall_rec is not None:
                changed.append("wall_point")
                if wall_rec["time"] == HAND:
                    changed.append("wall_time")
            rec = {
                "v": SCHEMA, "id": f"fix-{uuid.uuid4().hex[:12]}", "at": _now(), "action": "fix", "session": self.name,
                "hit_id": hit_id, "clip": view["clip"], "sound_t_contact_s": round(self.sound_t(row, records), 6),
                "contact": None if contact_frame is None else {
                    "frame": int(contact_frame), "opened_on": int(opened_on),
                    "moved_frames": int(contact_frame) - int(opened_on)},
                "wall": wall_rec, "changed": changed, "old": {c: row.get(c) for c in OLD_COLUMNS},
                "mapped": mapped,
            }
            append_record(self.path, rec)
            records.append(rec)
            return {"saved": {"id": rec["id"], "at": rec["at"], "changed": changed, "mapped": mapped},
                    "hit": self.hit_view(row, records)}

    def undo(self, hit_id: str) -> dict[str, Any]:
        """Take back the fix in force for a hit (an undo line; nothing is deleted)."""
        with self.lock:
            self.load()
            row = self.row(hit_id)
            records, _ = self.records()
            fix = self.fix_for(row, records)
            if fix is None:
                raise FixError(f"hit {hit_id} has no fix to undo", 409)
            rec = {"v": SCHEMA, "id": f"undo-{uuid.uuid4().hex[:12]}", "at": _now(), "action": "undo",
                   "undoes": fix["id"], "session": self.name, "hit_id": hit_id, "clip": fix["clip"],
                   "sound_t_contact_s": fix["sound_t_contact_s"]}
            append_record(self.path, rec)
            records.append(rec)
            return {"undone": fix["id"], "hit": self.hit_view(row, records)}


# ---- the registry the service uses ------------------------------------------------------------------------

_SESSIONS: dict[tuple[str, str, str], FixSession] = {}
_REGISTRY_LOCK = threading.Lock()


def list_sessions(processed_root: Path | None = None) -> list[str]:
    """Sessions with a hits.parquet: the only names the page's routes accept."""
    root = PROCESSED_SESSIONS if processed_root is None else processed_root
    if not root.is_dir():
        return []
    return sorted(p.name for p in root.iterdir() if SESSION_RE.match(p.name) and (p / "hits.parquet").is_file())


def get_session(name: str) -> FixSession:
    """The page's view of one session, by a name from list_sessions (never a path)."""
    processed, raw = PROCESSED_SESSIONS, RAW_SESSIONS  # read at call time, so tests can point them elsewhere
    if not isinstance(name, str) or not SESSION_RE.match(name):
        raise FixError("a session is named YYYY-MM-DD-<name>", 422)
    if name not in list_sessions(processed):
        raise FixError(f"no processed session {name!r} (data/processed/sessions/<name>/hits.parquet)", 404)
    key = (name, str(processed), str(raw))
    with _REGISTRY_LOCK:
        s = _SESSIONS.get(key)
        if s is None:
            s = _SESSIONS[key] = FixSession(name, processed, raw)
        return s


# ---- the screen ---------------------------------------------------------------------------------------------

def describe(session: str, processed_root: Path | None = None) -> str:
    root = PROCESSED_SESSIONS if processed_root is None else processed_root
    path = root / session / FIXES_FILE
    records, bad = read_records(path)
    force = in_force(records)
    lines = [f"{path}: {len(records)} line(s), {len(force)} fix(es) in force"
             + (f", {bad} unreadable line(s) skipped" if bad else "")]
    for f in force:
        parts = []
        if f.get("contact"):
            parts.append(f"contact frame {f['contact']['frame']}")
        if f.get("wall"):
            w = f["wall"]
            parts.append(f"ball at ({w['ball_px'][0]:.1f}, {w['ball_px'][1]:.1f}) px in frame {w['frame']}"
                         + (" (wall time from that frame)" if w["time"] == HAND else ""))
        lines.append(f"  {f.get('hit_id')}  {f['clip']} @ {f['sound_t_contact_s']:.4f} s: {', '.join(parts)}  [{f.get('at')}]")
    lines.append("python -m measure.build <session folder> applies them (src_* = hand).")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m measure.fixes", description=__doc__.split("\n\n")[0])
    ap.add_argument("session", help="a processed session name, e.g. 2026-12-03-pilot")
    args = ap.parse_args(argv)
    if not SESSION_RE.match(args.session):
        print("measure.fixes: a session is named YYYY-MM-DD-<name>", file=sys.stderr)
        return 2
    print(describe(args.session))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
