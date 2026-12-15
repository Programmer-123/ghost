"""The body numbers at contact for the hit table, from pose on a few frames around each contact. Owner: aryan.

Plan v3 Prompt 8, part 1: pose runs only from 150 ms before contact to 100 ms after at the full frame rate,
and on every 4th frame for the second before that. A 240 fps hit then costs about 120 posed frames instead
of a whole clip, and the backswing (for the shoulder turn) is still in the posed stretch. When measure.build
writes the hit's skeleton file (measure/hit_files.py), every 4th frame on to 400 ms after contact is posed
too, about 18 more frames at 240 fps, for the follow-through; the body numbers never read those frames.

Frames up to 1920 px wide (every 1080p clip) are posed whole, shrunk to 1280 px wide, as they always were. On
wider frames (the 4K 0.5x court view) a player 4 to 5 m from the lens would shrink to about 30 px at the pose
detector's input and be missed, so each hit poses a square crop around him at native resolution instead,
found once per hit and moved when he nears its edge or is lost (pipeline/pose.py, "Large frames"). The hit's
Pose.note says so, and its skeleton file's metadata.pose_input; the hit table is the same either way.

    pose_plan(t, t_contact_s, follow_s=0)        the frame numbers to pose for one hit
    pose_clip(clip, plans, frame_times)          MediaPipe on those frames only (pipeline.pose's landmarker)
    body_numbers(pose, t_contact_s, hand, ...)   the hit table's body columns, and why any is empty
    add_body(rows, clip, frames, hand, height_m) measure.build's step: fills the rows in place, and with
                                                 follow_s leaves each hit's pose on its row for the skeleton file
    python -m measure.body check <swing.json ...>   the plan's frames against every frame, on stored swings

The columns (docs/showcase/SHOWCASE.md, "body at contact"), all at the pose frame nearest the sound's
contact time, from MediaPipe's world landmarks (metres, hip-centred; +z is away from the camera, which is
towards the front wall with the phone behind the player, physics.metrics.FRONT_AXIS):

- elbow_deg: physics.metrics.elbow_angle, the inside angle of the hitting elbow (180 = straight).
- shoulder_turn_deg: physics.metrics.shoulder_coil, the shoulders' turn from the top of the backswing to
  contact (its size). Empty when the top is the first posed frame: it may lie before the posed second.
- stance_deg: physics.metrics.stance_angle, the feet line against the hitting direction, folded to 0..90
  (0 = side-on, 90 = square), its size: the number physics.metrics.measure calls stance_open_deg.
- hand_vs_front_foot_m: physics.metrics.hand_vs_front_foot, hitting wrist minus front ankle along the
  floor towards the front wall, + = in front.
- hand_speed_mps: the hitting wrist's speed at contact relative to the hips (the world landmarks are
  hip-centred), from a straight line fitted to its position over the frames within 12.5 ms of contact
  (6 or 7 frames at 240 fps, 3 at 120), using the frames' own times, and at least 3 frames. Below about
  81 fps (a frame longer than 12.5 ms / 1.01: every 4K60 clip) it is left out: empty, with the reason
  hit_table.LEFT_OUT gives ("hand speed not measured below 81 fps (60 fps is too coarse for it)"), and
  the clip's summary entry says "hand_speed_left_out": true. 12.5 ms can't hold 3 frames at 60 fps, and a
  wider fit is not a measurement of the same thing: on aryan's own 240 fps swings cut to 60 fps
  (python -m measure.check_speed60, run on his Mac, MEASURED), a fit over +-1.75 frames was off by a
  median 23.3% (90th percentile 85.2%, mean +12.9%, 128 pairs) on 2026-12-03-pilot-test and 21.7%
  (68.2%, -2.5%, 70 pairs) on 2026-12-04-pilot, with no steady bias to correct. At 60 fps the watch's
  turn rate at contact (roll_rate_dps) is the swing-speed number. hand_speed_half_s and
  LOW_RATE_HALF_FRAMES stay only for check_speed60, which shows what such a 60 fps fit would give.
- contact_height_m: the hitting wrist's height above the floor at contact (the floor is the lowest foot
  point in that frame). The racket isn't tracked, so this is the hand's height, not the ball's.
- scale_source: "height" when session.yaml gives player_height_m (the skeleton is scaled so its
  ankle-knee-hip-shoulder-nose chain is CHAIN_PER_HEIGHT of that height), else "assumed" (scaled so the
  hip-centre to shoulder-centre torso is ASSUMED_TORSO_M, the contract's old guess).

A joint seen at visibility under 0.5 counts as missing (coach/faults.py's rule), and a number that reads a
missing joint stays empty with a reason, the same words every time so a session's summary can count them.
contact_x_m and contact_z_m need the floor mapped from the video and stay empty here.
"""

from __future__ import annotations

import math
import os
import sys
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator, Protocol

import numpy as np

from coach.hit_table import LEFT_OUT
from physics.metrics import (elbow_angle, hand_vs_front_foot, shoulder_coil, shoulder_yaw, stance_angle)
from physics.skeleton import (ARM, FEET, L_ANKLE, L_HIP, L_KNEE, L_SH, NOSE, N_POINTS, R_ANKLE, R_HIP, R_KNEE,
                              R_SH, up_vector)

DENSE_BEFORE_S, DENSE_AFTER_S = 0.150, 0.100  # full frame rate around contact
SPARSE_S, SPARSE_STEP = 1.000, 4  # every 4th frame for the second before that
VIS_MIN = 0.5  # coach/faults.py: a joint seen below this at contact is a guess, not a measurement
HAND_SPEED_HALF_S = 0.0125  # the wrist's speed is fitted over contact +- this
MIN_SPEED_FRAMES = 3
# Below about 81 fps (a frame longer than HAND_SPEED_HALF_S / 1.01) hand speed is left out (the module doc).
# check_speed60 only: the window such a fit would use, contact +- this many frame periods (hand_speed_half_s).
LOW_RATE_HALF_FRAMES = 1.75
# ESTIMATE: ankle to nose along the body (shin + thigh + hip-centre to shoulder-centre + shoulder-centre to nose)
# as a share of standing height, from Drillis and Contini's segment proportions (ankle 0.039, knee 0.285,
# hip 0.530, shoulder 0.818 of height; the nose about 0.90).
CHAIN_PER_HEIGHT = 0.86
ASSUMED_TORSO_M = 0.5  # scale_source "assumed": the contract's old guessed torso (pipeline/process.py torso_m)
BODY_COLUMNS = ("elbow_deg", "shoulder_turn_deg", "stance_deg", "hand_vs_front_foot_m", "hand_speed_mps",
                "contact_height_m")
NOT_MEASURED = {  # the reason each column is empty when its joints are missing
    "elbow_deg": "elbow not seen at contact",
    "shoulder_turn_deg": "shoulder turn not measured",
    "stance_deg": "stance not measured",
    "hand_vs_front_foot_m": "hand or front foot not seen at contact",
    "hand_speed_mps": "hand speed not measured",
    "contact_height_m": "contact height not measured",
}
HAND_SPEED_LEFT_OUT = LEFT_OUT["hand_speed_mps"]  # the reason below about 81 fps, in place of "hand speed not measured"


class PoseError(RuntimeError):
    """Pose can't run on this clip: no model file, an unreadable video, frames that don't match their times."""


@dataclass
class Pose:
    """Pose on some frames of one clip, in frame order."""

    index: np.ndarray  # (n,) frame numbers in the clip
    t: np.ndarray  # (n,) their times on the phone's audio clock, seconds
    world: np.ndarray  # (n, 33, 3) MediaPipe world landmarks, metres, hip-centred, y down; NaN where not found
    vis: np.ndarray  # (n, 33) visibility
    img: np.ndarray | None = None  # (n, 33, 3) pixels, when the pose model gave them
    # On frames wider than pipeline.pose.LARGE_FRAME_WIDTH: the hit's crop track's note (input "crop", its
    # searches, restarts and crops). None: the whole frame, as always.
    note: dict[str, Any] | None = None

    def take(self, keep: np.ndarray) -> "Pose":
        return Pose(self.index[keep], self.t[keep], self.world[keep], self.vis[keep],
                    None if self.img is None else self.img[keep], self.note)


# ---- which frames ------------------------------------------------------------------------------------

def pose_plan(t: np.ndarray, t_contact_s: float, follow_s: float = 0.0) -> np.ndarray:
    """Frame numbers to pose for one hit: every frame from DENSE_BEFORE_S before contact to DENSE_AFTER_S after,
    and every SPARSE_STEP-th frame for SPARSE_S before that, counted back from the first full-rate frame so the
    spacing stays even. follow_s: also every SPARSE_STEP-th frame after the full-rate stretch, counted on from its
    last frame, until follow_s after contact (the skeleton file's follow-through); 0 = none. Empty when contact
    is outside the frames."""
    t = np.asarray(t, float)
    tc = float(t_contact_s)
    if t.size == 0 or not math.isfinite(tc) or tc < t[0] - 0.5 or tc > t[-1] + 0.5:
        return np.array([], dtype=int)
    dense = np.flatnonzero((t >= tc - DENSE_BEFORE_S - 1e-9) & (t <= tc + DENSE_AFTER_S + 1e-9))
    if dense.size == 0:
        return np.array([], dtype=int)
    first = int(dense[0])
    back = np.arange(first - SPARSE_STEP, -1, -SPARSE_STEP)
    back = back[t[back] >= tc - DENSE_BEFORE_S - SPARSE_S - 1e-9]
    ahead = np.arange(int(dense[-1]) + SPARSE_STEP, t.size, SPARSE_STEP)
    ahead = ahead[t[ahead] <= tc + float(follow_s) + 1e-9]
    return np.unique(np.concatenate([back, dense, ahead])).astype(int)


# ---- running the pose model ------------------------------------------------------------------------

class Detector(Protocol):
    """One swing's pose tracker: detect(rgb image, time in ms, strictly increasing) -> (world (33, 3) or None,
    visibility (33,), pixels (33, 3) or None)."""

    def detect(self, rgb: np.ndarray, ms: int) -> tuple[np.ndarray | None, np.ndarray, np.ndarray | None]: ...

    def close(self) -> None: ...


@contextmanager
def quiet_native_logs() -> Iterator[None]:
    """Send the pose model's own C++ log lines to /dev/null while it runs.

    MediaPipe writes about 48 INFO and WARNING lines to the terminal for every tracker it makes ("Sparsity
    tensors may not yet be fully supported" and the like), and measure.build makes one tracker per hit. On
    the 14 Nov morning clips IMG_2108 and IMG_2110 (134 hits) that was 6,434 lines, which buried the session
    summary. They come from compiled code, so only the stderr file descriptor itself can be quietened. It is
    put back before anything is raised, so Python's own errors still show. When stderr has no file
    descriptor, nothing changes.
    """
    try:
        fd = sys.stderr.fileno()
    except (AttributeError, OSError, ValueError):
        yield
        return
    sys.stderr.flush()
    saved = os.dup(fd)
    null = os.open(os.devnull, os.O_WRONLY)
    try:
        os.dup2(null, fd)
        yield
    finally:
        os.dup2(saved, fd)
        os.close(saved)
        os.close(null)


class _MediaPipeDetector:
    """pipeline.pose's pose landmarker (LandmarkerDetector), with its native log lines quietened. video=False:
    IMAGE mode, the finder that looks for the player on large frames."""

    def __init__(self, model: str, video: bool = True):
        from pipeline.pose import LandmarkerDetector

        with quiet_native_logs():
            self._mark = LandmarkerDetector(model, video=video)

    def detect(self, rgb: np.ndarray, ms: int) -> tuple[np.ndarray | None, np.ndarray, np.ndarray | None]:
        with quiet_native_logs():
            return self._mark.detect(rgb, ms)

    def close(self) -> None:
        with quiet_native_logs():
            self._mark.close()


def _image_finder(model: str) -> Detector:
    return _MediaPipeDetector(model, video=False)


def pose_clip(clip: str | Path, plans: list[np.ndarray], frame_times: np.ndarray, *, model_path: str | None = None,
              max_width: int = 1280, detector_fn: Callable[[str], Detector] | None = None,
              finder_fn: Callable[[str], Detector] | None = None, crop_large_frames: bool = True) -> list[Pose]:
    """Pose on each plan's frames. Frames are decoded in order from the start of the clip (grab every frame,
    decode to an image only the planned ones), so a frame number is never a seek that can land a frame off.
    Each plan gets its own tracker, so tracking from one swing never carries into the next.
    detector_fn(model path) makes a tracker; default MediaPipe's pose landmarker (pipeline.pose).

    Frames up to pipeline.pose.LARGE_FRAME_WIDTH wide are posed whole, shrunk to max_width, as always. Wider
    ones: each plan poses a crop around the player (pipeline.pose.CropTrack, its module doc), its pixels put
    back in the full frame, and its Pose.note says so. finder_fn(model path) makes the detector that looks for
    him, one for the whole clip (it keeps nothing between images): default MediaPipe in IMAGE mode, or with
    a detector_fn and no finder_fn a fresh detector_fn tracker for every image. crop_large_frames=False poses
    wide frames the old way, for comparisons."""
    import cv2

    from pipeline.pose import DEFAULT_MODEL, LARGE_FRAME_WIDTH, CropTrack, FreshEach

    model = model_path or DEFAULT_MODEL
    if detector_fn is None:
        if not Path(model).is_file():
            raise PoseError(f"no pose model at {model} (set GHOST_POSE_MODEL)")
        detector_fn = _MediaPipeDetector
        finder_fn = finder_fn or _image_finder
    make = detector_fn
    find = finder_fn or (lambda m: FreshEach(lambda: make(m)))
    t = np.asarray(frame_times, float)
    cap = cv2.VideoCapture(str(clip))
    out = {k: {"i": [], "t": [], "w": [], "v": [], "p": []} for k in range(len(plans))}
    try:
        n_file = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        if not cap.isOpened() or w <= 0 or h <= 0:
            raise PoseError(f"can't read the video of {Path(clip).name}")
        if n_file and abs(n_file - t.size) > 1:
            raise PoseError(f"{Path(clip).name} has {n_file} video frames but {t.size} frame times")
        wanted: dict[int, list[int]] = {}
        for k, plan in enumerate(plans):
            for i in plan:
                wanted.setdefault(int(i), []).append(k)
        last = {k: int(plan[-1]) for k, plan in enumerate(plans) if len(plan)}
        trackers: dict[int, Detector] = {}
        prev_ms: dict[int, int] = {}
        scale = min(1.0, max_width / w)
        t0 = float(t[0]) if t.size else 0.0
        top = max(wanted) if wanted else -1
        large = crop_large_frames and w > LARGE_FRAME_WIDTH
        tracks: dict[int, CropTrack] = {}
        notes: dict[int, dict[str, Any]] = {}
        finder: Detector | None = None
        try:
            for i in range(top + 1):
                if not cap.grab():
                    break
                if i not in wanted:
                    continue
                ok, frame = cap.retrieve()
                if not ok:
                    continue
                if large:
                    ti = float(t[i]) if i < t.size else math.nan
                    for k in wanted[i]:
                        if k not in tracks:
                            if finder is None:
                                finder = find(model)
                            tracks[k] = CropTrack(lambda: make(model), finder, max_width)
                            notes[k] = tracks[k].note
                        ms = max(prev_ms.get(k, -1) + 1, int(round((ti - t0) * 1000)) if math.isfinite(ti) else 0)
                        prev_ms[k] = ms
                        world, vis, img = tracks[k].detect(frame, ms)  # img: the full frame's pixels already
                        o = out[k]
                        o["i"].append(i)
                        o["t"].append(ti)
                        o["w"].append(np.full((33, 3), np.nan) if world is None else np.asarray(world, float))
                        o["v"].append(np.asarray(vis, float))
                        o["p"].append(np.full((33, 3), np.nan) if img is None else np.asarray(img, float))
                        if i >= last[k]:
                            tracks.pop(k).close()
                    continue
                if scale < 1.0:
                    frame = cv2.resize(frame, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                ti = float(t[i]) if i < t.size else math.nan
                for k in wanted[i]:
                    if k not in trackers:
                        trackers[k] = detector_fn(model)
                    ms = max(prev_ms.get(k, -1) + 1, int(round((ti - t0) * 1000)) if math.isfinite(ti) else 0)
                    prev_ms[k] = ms
                    world, vis, img = trackers[k].detect(rgb, ms)
                    o = out[k]
                    o["i"].append(i)
                    o["t"].append(ti)
                    o["w"].append(np.full((33, 3), np.nan) if world is None else np.asarray(world, float))
                    o["v"].append(np.asarray(vis, float))
                    if img is not None:
                        img = np.asarray(img, float) / scale  # back to the full frame's pixels
                    o["p"].append(np.full((33, 3), np.nan) if img is None else img)
                    if i >= last[k]:
                        trackers.pop(k).close()
        finally:
            for tr in trackers.values():
                tr.close()
            for track in tracks.values():
                track.close()
            if finder is not None:
                finder.close()
    finally:
        cap.release()
    poses = []
    for k in range(len(plans)):
        o = out[k]
        n = len(o["i"])
        poses.append(Pose(np.asarray(o["i"], int), np.asarray(o["t"], float),
                          np.asarray(o["w"], float).reshape(n, 33, 3), np.asarray(o["v"], float).reshape(n, 33),
                          np.asarray(o["p"], float).reshape(n, 33, 3), notes.get(k)))
    return poses


# ---- the numbers -------------------------------------------------------------------------------------

def _points(pose: Pose) -> np.ndarray:
    """(n, 35, 3) in physics.skeleton's layout (no racket), joints under VIS_MIN set missing."""
    P = np.full((len(pose.t), N_POINTS, 3), np.nan)
    W = np.asarray(pose.world, float).copy()
    W[np.asarray(pose.vis) < VIS_MIN] = np.nan
    W[~np.isfinite(W).all(axis=2)] = np.nan
    P[:, :33] = W
    return P


def _ok(*points: np.ndarray) -> bool:
    return all(np.isfinite(p).all() for p in points)


def chain_length_m(P: np.ndarray) -> float | None:
    """Median over the frames of ankle-knee-hip-shoulder-nose along the body (each leg's mean), metres."""
    vals = []
    for f in P:
        legs = [np.linalg.norm(f[k] - f[a]) + np.linalg.norm(f[hp] - f[k])
                for a, k, hp in ((L_ANKLE, L_KNEE, L_HIP), (R_ANKLE, R_KNEE, R_HIP))
                if _ok(f[a], f[k], f[hp])]
        hip, sh = (f[L_HIP] + f[R_HIP]) / 2, (f[L_SH] + f[R_SH]) / 2
        if not legs or not _ok(hip, sh, f[NOSE]):
            continue
        vals.append(float(np.mean(legs)) + float(np.linalg.norm(sh - hip)) + float(np.linalg.norm(f[NOSE] - sh)))
    return float(np.median(vals)) if vals else None


def torso_length_m(P: np.ndarray) -> float | None:
    """Median over the frames of hip-centre to shoulder-centre, metres."""
    d = np.linalg.norm((P[:, L_SH] + P[:, R_SH]) / 2 - (P[:, L_HIP] + P[:, R_HIP]) / 2, axis=1)
    d = d[np.isfinite(d) & (d > 0)]
    return float(np.median(d)) if d.size else None


def body_scale(P: np.ndarray, height_m: float | None) -> tuple[float, str | None, float | None]:
    """(factor to multiply the pose's metres by, scale_source, the pose's own height estimate in metres).
    scale_source is None when neither the height chain nor the torso can be measured."""
    chain = chain_length_m(P)
    own = None if chain is None else chain / CHAIN_PER_HEIGHT
    if height_m is not None and own is not None and own > 0:
        return float(height_m) / own, "height", own
    torso = torso_length_m(P)
    if torso is None:
        return 1.0, None, own
    return ASSUMED_TORSO_M / torso, "assumed", own


def hand_speed_left_out(period: float) -> bool:
    """True when pose frames period seconds apart are too far apart for the hand speed (below about 81 fps): a frame
    longer than HAND_SPEED_HALF_S / 1.01, so 12.5 ms either side of contact can't hold 3 frames. body_numbers then
    leaves hand_speed_mps empty with HAND_SPEED_LEFT_OUT (the module doc)."""
    return 1.01 * period > HAND_SPEED_HALF_S


def hand_speed_half_s(period: float) -> float:
    """Half the hand-speed fit's window, seconds, for pose frames period seconds apart (see the module doc).

    HAND_SPEED_HALF_S whenever a frame is no longer than HAND_SPEED_HALF_S / 1.01 (from about 81 fps up: 120 and
    240 fps). For longer frames, +- LOW_RATE_HALF_FRAMES frames (3 or 4 frames whose middle is within a quarter
    frame of contact). body_numbers never fits at those rates (hand_speed_left_out); this window is kept only for
    python -m measure.check_speed60, which shows what a 60 fps fit would give against the full-rate one."""
    if hand_speed_left_out(period):
        return LOW_RATE_HALF_FRAMES * period
    return HAND_SPEED_HALF_S


def _fit_speed(points: np.ndarray, t: np.ndarray, tc: float, period: float) -> float | None:
    half = hand_speed_half_s(period)
    m = np.isfinite(points).all(axis=1) & (np.abs(t - tc) <= half + 1e-9)
    if m.sum() < MIN_SPEED_FRAMES:
        return None
    tt = t[m] - tc
    if np.ptp(tt) <= 0 or tt.min() > 0 or tt.max() < 0:
        return None  # contact must sit inside the fitted frames
    A = np.c_[tt, np.ones_like(tt)]
    v, *_ = np.linalg.lstsq(A, points[m], rcond=None)
    return float(np.linalg.norm(v[0]))


def contact_period_s(t: np.ndarray, tc: float, fps: float | None = None) -> float:
    """The pose frames' spacing around contact, seconds: the median gap between the full-rate frames (t sorted,
    at least 2), else 1 / fps, else the median gap of all of them."""
    dense = t[(t >= tc - DENSE_BEFORE_S) & (t <= tc + DENSE_AFTER_S)]
    return float(np.median(np.diff(dense))) if dense.size > 2 else (1.0 / fps if fps else float(np.median(np.diff(t))))


def body_numbers(pose: Pose, t_contact_s: float, hand: str, height_m: float | None = None,
                 fps: float | None = None) -> tuple[dict[str, Any], list[str]]:
    """The hit table's body columns for one hit (see the module doc), and the reasons any is empty.

    hand: "R" or "L". fps: the clip's real frame rate, for "contact between posed frames" (default from pose.t).
    """
    if hand not in ARM:
        raise ValueError(f"hand must be 'R' or 'L', not {hand!r}")
    out: dict[str, Any] = {c: None for c in BODY_COLUMNS}
    out["scale_source"] = None
    t = np.asarray(pose.t, float)
    if t.size < 2:
        return out, ["no pose frames at contact"]
    order = np.argsort(t)
    pose = pose.take(order)
    t = t[order]
    tc = float(t_contact_s)
    ci = int(np.argmin(np.abs(t - tc)))
    period = contact_period_s(t, tc, fps)
    if abs(t[ci] - tc) > 0.75 * period:
        return out, ["no pose frames at contact"]
    P = _points(pose)
    j = ARM[hand]
    at = P[ci]
    if not _ok(at[L_HIP], at[R_HIP], at[L_SH], at[R_SH]):
        return out, ["body not seen at contact"]
    try:
        up = up_vector(P)
    except ValueError:
        return out, ["body not seen at contact"]
    k, source, _ = body_scale(P, height_m)
    if source is None:
        return out, ["body not seen at contact"]
    reasons: list[str] = []

    if _ok(at[j["sh"]], at[j["el"]], at[j["wr"]]):
        out["elbow_deg"] = round(float(elbow_angle(P, hand)[ci]), 2)

    yaw = shoulder_yaw(P, up)
    top, turn = shoulder_coil(yaw, ci)
    if np.isfinite(yaw[ci]) and top != ci and top > 0 and abs(turn) <= 180.0:  # more is an unwrap across a gap
        out["shoulder_turn_deg"] = round(abs(float(turn)), 2)
    elif np.isfinite(yaw[ci]) and top == 0:
        reasons.append("backswing top not in the posed second")

    s = stance_angle(P, hand, ci, up)
    if math.isfinite(s):
        out["stance_deg"] = round(abs(float(s)), 2)

    if _ok(at[j["wr"]]) and (_ok(at[L_ANKLE]) or _ok(at[R_ANKLE])):
        v = hand_vs_front_foot(P, hand, ci, up)
        if math.isfinite(v):
            out["hand_vs_front_foot_m"] = round(k * v, 4)

    left_out = hand_speed_left_out(period)  # below about 81 fps: left out, never fitted (the module doc)
    sp = None if left_out else _fit_speed(P[:, j["wr"]], t, tc, period)
    if sp is not None:
        out["hand_speed_mps"] = round(k * sp, 3)

    feet = [f for f in FEET if _ok(at[f])]
    if _ok(at[j["wr"]]) and feet:
        lowest = min(float(at[f] @ up) for f in feet)
        out["contact_height_m"] = round(k * (float(at[j["wr"]] @ up) - lowest), 4)

    for c in BODY_COLUMNS:
        if out[c] is None and not (c == "shoulder_turn_deg" and "backswing top not in the posed second" in reasons):
            reasons.append(HAND_SPEED_LEFT_OUT if c == "hand_speed_mps" and left_out else NOT_MEASURED[c])
    if any(out[c] is not None for c in BODY_COLUMNS):
        out["scale_source"] = source
    return out, reasons


# ---- measure.build's step ----------------------------------------------------------------------------

PoseFn = Callable[[Path, list[np.ndarray], np.ndarray], list[Pose]]


def add_body(rows: list[dict[str, Any]], clip: Path, frames: Any, hand: str, height_m: float | None, *,
             pose_fn: PoseFn | None = None, sound_delay_s: float = 0.0, follow_s: float = 0.0) -> dict[str, Any]:
    """Fill each row's body columns in place, and add the reasons to row["_reasons"]. Returns a report for the
    clip's summary entry. rows: one clip's rows (t_contact_s on the audio clock, when the racket's sound reached
    the phone); frames: its measure.frames.FrameClock. hand: "right" or "left" (session.yaml words).
    sound_delay_s: the racket sound's travel time to the phone (measure/timing.py). The body is posed around,
    and read at, the moment of contact, t_contact_s - sound_delay_s.
    follow_s: pose the follow-through too (pose_plan) and leave each posed hit's pose on its row as
    row["_skeleton"] for measure.build's skeleton file, with the scale its body numbers used. The body numbers
    are read from the frames they always were, so they are the same with or without it.
    The report says the hand speed's window, hand_speed_window_ms (12.5 at 120 and 240 fps), or, for hits whose
    frames are too far apart for it (below about 81 fps), hand_speed_left_out with how many hits."""
    side = {"right": "R", "left": "L"}.get(str(hand).lower(), "R")
    report: dict[str, Any] = {"hits": len(rows), "posed_frames": 0, "measured": 0, "problem": None}
    for r in rows:
        r["_body"] = True
    if frames is None:
        for r in rows:
            r["_reasons"].append("body not measured: no video")
        report["problem"] = "no video"
        return report
    t_hit = [float(r["t_contact_s"]) - sound_delay_s if r.get("t_contact_s") is not None else math.nan for r in rows]
    plans = [pose_plan(frames.t, t, follow_s) for t in t_hit]
    todo = [i for i, p in enumerate(plans) if p.size]
    for i, r in enumerate(rows):
        if not plans[i].size:
            r["_reasons"].append("no pose frames at contact")
    if not todo:
        return report
    fn = pose_fn or (lambda c, p, t: pose_clip(c, p, t))
    try:
        poses = fn(clip, [plans[i] for i in todo], frames.t)
    except (PoseError, ImportError, OSError, RuntimeError, ValueError) as exc:  # one clip's failure never stops the build
        why = f"pose not run: {exc}"
        for i in todo:
            rows[i]["_reasons"].append(why)
        report["problem"] = str(exc)
        return report
    heights, sources, windows, left_out = [], [], [], 0
    for i, pose in zip(todo, poses):
        core = pose if follow_s <= 0 else pose.take(np.isin(pose.index, pose_plan(frames.t, t_hit[i])))
        nums, why = body_numbers(core, t_hit[i], side, height_m, frames.fps)
        rows[i].update(nums)
        rows[i]["_reasons"] += why
        if len(core.t) >= 2:  # this hit's frame spacing, worked out as body_numbers does
            period = contact_period_s(np.sort(np.asarray(core.t, float)), t_hit[i], frames.fps)
            if hand_speed_left_out(period):
                left_out += 1
            else:
                windows.append(round(1000.0 * HAND_SPEED_HALF_S, 2))
        report["posed_frames"] += int(len(pose.t))
        report["measured"] += int(any(nums[c] is not None for c in BODY_COLUMNS))
        sources.append(nums["scale_source"])
        _, _, own = body_scale(_points(core), None)
        if own is not None:
            heights.append(own)
        if follow_s > 0:
            k, source, _ = body_scale(_points(core), height_m)
            rows[i]["_skeleton"] = {"pose": pose, "t_hit_s": t_hit[i], "fps": float(frames.fps), "hand": side,
                                    "sound_travel_s": float(sound_delay_s), "scale": float(k), "scale_source": source}
    # The pose model's own idea of the player's height (its world landmarks assume an average body): a check
    # on CHAIN_PER_HEIGHT and on the model, beside session.yaml's tape-measured height.
    report["pose_height_m"] = None if not heights else round(float(np.median(heights)), 3)
    report["scale_source"] = sorted({s for s in sources if s})
    # The hand speed's window, contact +- 12.5 ms at 120 and 240 fps. Below about 81 fps hand speed is left out:
    # the report says so, with how many hits (a clip at one frame rate: all of them, and no window).
    if windows:
        report["hand_speed_window_ms"] = windows[0]
    if left_out:
        report["hand_speed_left_out"] = True
        report["hand_speed_left_out_hits"] = left_out
    return report


# ---- a check on stored swings ------------------------------------------------------------------------

def check_swings(paths: list[str]) -> str:
    """Body numbers from the plan's frames only, against physics.metrics.measure on every frame of the same
    stored swing files (pipeline swings, MediaPipe world landmarks): what posing fewer frames changes. The files
    carry no visibility, so every stored joint counts as seen."""
    import json

    from physics.metrics import contact_frame, measure, real_fps
    from physics.skeleton import swing_hand, to_array

    pairs = (("elbow_at_contact_deg", "elbow_deg"), ("stance_open_deg", "stance_deg"),
             ("shoulder_turn_deg", "shoulder_turn_deg"))
    diffs: dict[str, list[float]] = {new: [] for _, new in pairs}
    filled = {c: 0 for c in BODY_COLUMNS}
    values: dict[str, list[float]] = {c: [] for c in ("hand_vs_front_foot_m", "hand_speed_mps", "contact_height_m")}
    reasons: dict[str, int] = {}
    posed, total, fps_seen = [], [], set()
    for path in paths:
        swing = json.loads(Path(path).read_text())
        P = to_array(swing)
        fps = real_fps(swing)
        hand = swing_hand(swing, P)
        c = contact_frame(swing, P, hand)
        every = measure(swing)
        t = np.arange(len(P)) / fps
        plan = pose_plan(t, float(t[c]))
        nums, why = body_numbers(Pose(plan, t[plan], P[plan, :33], np.ones((plan.size, 33))), float(t[c]), hand)
        for old, new in pairs:
            if nums[new] is not None and math.isfinite(every[old]):
                diffs[new].append(abs(every[old] - nums[new]))
        for col in BODY_COLUMNS:
            filled[col] += nums[col] is not None
            if col in values and nums[col] is not None:
                values[col].append(nums[col])
        for r in why:
            reasons[r] = reasons.get(r, 0) + 1
        posed.append(plan.size)
        total.append(len(P))
        fps_seen.add(fps)
    lines = [f"{len(paths)} stored swings at {sorted(fps_seen)} fps: {int(np.median(posed)) if posed else 0} frames "
             f"posed per hit (median) of {int(np.median(total)) if total else 0} in a file"]
    for _, new in pairs:
        d = diffs[new]
        lines.append(f"{new}: {len(d)} compared, plan frames minus every frame: max {max(d):.3f} deg, "
                     f"median {float(np.median(d)):.3f} deg" if d else f"{new}: none compared")
    lines.append("filled: " + ", ".join(f"{c} {n}" for c, n in filled.items()))
    for col, vals in values.items():
        if vals:
            lines.append(f"{col}: median {float(np.median(vals)):.3f}, range {min(vals):.3f} to {max(vals):.3f}")
    lines.append("empty because: " + (", ".join(f"{r} {n}" for r, n in sorted(reasons.items())) or "nothing"))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(prog="python -m measure.body", description="Check the body numbers on stored swings.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    ck = sub.add_parser("check", help="plan frames against every frame, on pipeline swing files")
    ck.add_argument("swings", nargs="+", help="swing .json files")
    args = ap.parse_args(argv)
    print(check_swings(args.swings))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
