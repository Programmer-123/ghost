"""Body pose from a clip. Owner: Dev.

Runs the MediaPipe Pose Landmarker (tasks API) in VIDEO mode on one person and
keeps, per frame:
- `img`:   33 image landmarks (x, y in pixels, z relative), NaN when not detected
- `world`: 33 world landmarks (metres, centred on the hips), NaN when not detected
- `vis`:   33 visibility scores

Model file: set GHOST_POSE_MODEL or pass `model_path` (default
~/ghost-models/pose_landmarker_heavy.task). Download:
https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task

Large frames
------------
Frames up to LARGE_FRAME_WIDTH (1920 px) wide go through exactly the code they always did: the whole
frame shrunk to max_width (1280 px), one tracker. Wider frames (the 4K 0.5x court view) would shrink a
player 4 to 5 m from the lens to about 30 px at the pose detector's own input, and it misses him. So
there, each track (one extract_raw call, or one hit's plan in measure.body.pose_clip) poses a square
crop around the player at native resolution (CropTrack, shared by both):
- Find him: on the track's first frame an IMAGE-mode landmarker (no tracking state, so nothing carries
  from one hit to the next) first looks at today's input, the whole frame shrunk to max_width. If it sees
  nobody, it looks at square tiles of the native frame (TILE_PX a side, overlapping by half) and the
  tile whose pose is seen best (mean visibility, then the bigger box) wins. A frame where nobody is found
  gives no landmarks, and the next frame searches again.
- Track him: the track's own VIDEO-mode tracker sees only one fixed square crop (a still input is what
  its tracking expects), centred on his landmark box, side CROP_PER_BOX x the box's larger side (a drive
  moves him and the racket about one body height, and an arm out can make the box wider than tall), at
  least CROP_MIN_PX, at most the frame's shorter side, moved to stay inside the frame. A crop up to
  CROP_NATIVE_MAX_PX a side is fed at native resolution, a bigger one shrunk to max_width.
  His box holds all 33 landmarks, once at least BOX_MIN_POINTS are seen at BOX_VIS or better: seen small
  from behind, his legs come back faintly seen but in about the right place, and a box of the well-seen
  landmarks alone was his upper body (on the MOCK moving clip, a crop centred on his chest).
- Move with him: no landmarks on LOST_FRAMES posed frames running searches again on the next frame; his
  box within EDGE_FRAC of a crop edge that is not the frame's own edge re-centres the crop on it for the
  next frame (no search: his box is known). Either way the track's tracker starts again on the new crop,
  and the track's note counts it.
- Landmarks go back to full-frame pixels: x = x0 + x_fed * side / fed, y the same, z scaled like x (as
  ever, z in the full frame's pixels). World landmarks are the model's own, unchanged.
Each track's note (extract_raw's "pose_input"; measure.body.Pose.note) says the input was a crop, how
often it searched, what found him, how often it restarted, and its crops. Whole-frame tracks have none.

Bars this was built against, written before the first run of the real pose model on it:
- B1 identity: for <=1920 px frames, old and new code give identical detector inputs and identical
  outputs (exact equality) in measure.body.pose_clip and pipeline.pose.extract_raw, on fake-detector
  tests at 1280, 1920 and 1080x1920 portrait sizes.
- B2 real model, static grid: on the probe's 21 MOCK cases (3 positions x heights 360..660 px at 4K,
  person-free background), the new pose_clip path finds the player with ankle error <= 0.25 player
  heights in >= 20 of 21 (today's: 12 of 21; today's is measured in the same run and both reported).
  A case counts when the last of its 5 frames has landmarks whose ankle midpoint is within 0.25 player
  heights of the true feet point.
- B3 real model, moving player: a MOCK 4K clip where the composited player (~510 px tall) slides
  sideways by one body height and up/down by 0.2 heights over 70 frames, posed with a real measure.body
  plan shape (every 4th frame then every frame): landmarks found on >= 95% of planned frames, ankle
  error <= 0.25 heights on >= 95% of found frames; today's code reported on the same clip.
- B4 cost: the new path's run time per posed 4K frame is reported (no bar).
B2 to B4 are `python -m pipeline.check_crop` (needs the model; pytest never collects it).
"""

from __future__ import annotations

import os
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Iterator, Protocol

import cv2
import numpy as np

DEFAULT_MODEL = os.environ.get(
    "GHOST_POSE_MODEL", str(Path.home() / "ghost-models" / "pose_landmarker_heavy.task")
)

# Frames up to this wide are posed exactly as they always were: the whole frame shrunk to max_width.
# It covers every 1080p clip (GhostCapture's 240 fps, the 11 Dec 60 fps) and every 1280 px upload.
# Wider frames are posed on a crop around the player (module doc, "Large frames").
LARGE_FRAME_WIDTH = 1920
TILE_PX = 1440  # the search's square tiles of the native frame, each half a tile from the next
CROP_PER_BOX = 2.6  # crop side = this x the larger side of his landmark box
CROP_MIN_PX = 900
CROP_NATIVE_MAX_PX = 1600  # crops and tiles up to this side are fed at native resolution, bigger ones shrunk
LOST_FRAMES = 2  # no landmarks on this many posed frames running: search again
EDGE_FRAC = 0.05  # a seen landmark this close to an inner crop edge (a share of its side): re-centre
BOX_VIS, BOX_MIN_POINTS = 0.5, 5  # a pose counts as him with at least 5 landmarks seen this well (measure.body.VIS_MIN)


def _landmarker(model_path: str, video: bool = True):
    from mediapipe.tasks.python import BaseOptions
    from mediapipe.tasks.python import vision

    opts = vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=model_path),
        running_mode=vision.RunningMode.VIDEO if video else vision.RunningMode.IMAGE,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    return vision.PoseLandmarker.create_from_options(opts)


# ---- pose on large frames: a crop around the player -----------------------------------------------

Found = tuple[np.ndarray | None, np.ndarray, np.ndarray | None]  # world (33, 3), visibility (33,), pixels (33, 3)


class Detects(Protocol):
    """detect(rgb image, time in ms) -> (world (33, 3) or None, visibility (33,), pixels of that image
    (33, 3) or None); the same shape as measure.body's Detector. A tracker wants strictly increasing ms; an
    IMAGE-mode finder ignores them."""

    def detect(self, rgb: np.ndarray, ms: int) -> Found: ...

    def close(self) -> None: ...


class LandmarkerDetector:
    """The pose landmarker (_landmarker) behind Detects. video=False: IMAGE mode, every image on its own."""

    def __init__(self, model_path: str, video: bool = True):
        self._video = video
        self._mark = _landmarker(model_path, video=video)

    def detect(self, rgb: np.ndarray, ms: int) -> Found:
        import mediapipe as mp

        h, w = rgb.shape[:2]
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        res = self._mark.detect_for_video(image, ms) if self._video else self._mark.detect(image)
        if not res.pose_landmarks:
            return None, np.zeros(33), None
        p, q = res.pose_landmarks[0], res.pose_world_landmarks[0]
        return (np.array([[l.x, l.y, l.z] for l in q], float), np.array([l.visibility for l in p], float),
                np.array([[l.x * w, l.y * h, l.z * w] for l in p], float))

    def close(self) -> None:
        self._mark.close()


class FreshEach:
    """A finder made from a tracker maker: a new tracker for every image, so nothing is tracked between
    them (what an IMAGE-mode landmarker does). For tests that only have a tracker."""

    def __init__(self, make: Callable[[], Detects]):
        self._make = make

    def detect(self, rgb: np.ndarray, ms: int) -> Found:
        tracker = self._make()
        try:
            return tracker.detect(rgb, 0)
        finally:
            tracker.close()

    def close(self) -> None:
        pass


def landmark_box(px: np.ndarray | None, vis: np.ndarray) -> tuple[float, float, float, float] | None:
    """(x0, y0, x1, y1) around all the landmarks; None unless at least BOX_MIN_POINTS are seen at BOX_VIS or better."""
    if px is None:
        return None
    xy = np.asarray(px, float)[:, :2]
    ok = np.isfinite(xy).all(axis=1)
    if (ok & (np.asarray(vis, float) >= BOX_VIS)).sum() < BOX_MIN_POINTS:
        return None
    (x0, y0), (x1, y1) = xy[ok].min(axis=0), xy[ok].max(axis=0)
    return float(x0), float(y0), float(x1), float(y1)


def crop_around(box: tuple[float, float, float, float], w: int, h: int) -> tuple[int, int, int]:
    """(x0, y0, side) of the square crop for his box in a w x h frame (module doc, "Large frames")."""
    big = max(box[2] - box[0], box[3] - box[1])
    side = int(round(min(max(CROP_PER_BOX * big, CROP_MIN_PX), min(w, h))))
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    x0 = int(round(min(max(cx - side / 2, 0), w - side)))
    y0 = int(round(min(max(cy - side / 2, 0), h - side)))
    return x0, y0, side


def fed_side(side: int, max_width: int) -> int:
    """The side a square crop is fed to the model at: native up to CROP_NATIVE_MAX_PX, else max_width."""
    return side if side <= CROP_NATIVE_MAX_PX else max(1, min(side, max_width))


def tiles(w: int, h: int) -> list[tuple[int, int, int]]:
    """(x0, y0, side) of the search's square tiles: TILE_PX (or the frame's shorter side), half a tile apart,
    the last in each row and column against the frame's edge."""
    side = min(TILE_PX, w, h)
    step = max(1, side // 2)

    def starts(n: int) -> list[int]:
        out = list(range(0, n - side + 1, step))
        return out if out[-1] == n - side else out + [n - side]

    return [(x, y, side) for y in starts(h) for x in starts(w)]


def _square(frame_bgr: np.ndarray, x0: int, y0: int, side: int, fed: int) -> np.ndarray:
    sub = frame_bgr[y0:y0 + side, x0:x0 + side]
    if fed != side:
        sub = cv2.resize(sub, (fed, fed), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(sub, cv2.COLOR_BGR2RGB)


def _to_frame(px: np.ndarray, x0: int, y0: int, k: float) -> np.ndarray:
    out = np.asarray(px, float) * k
    out[:, 0] += x0
    out[:, 1] += y0
    return out


class CropTrack:
    """One track's pose on large frames (module doc, "Large frames"): detect(full BGR frame, ms) gives the
    player's landmarks with pixels in the full frame. make_tracker() makes the track's VIDEO-mode tracker
    (a new one each time the crop moves); finder is an IMAGE-mode detector, which may be shared between
    tracks since it keeps nothing between images."""

    def __init__(self, make_tracker: Callable[[], Detects], finder: Detects, max_width: int = 1280):
        self._make, self._finder, self._max_width = make_tracker, finder, max_width
        self._tracker: Detects | None = None
        self._crop: tuple[int, int, int, int] | None = None  # x0, y0, side, fed side
        self._lost = 0
        self._recentre: tuple[float, float, float, float] | None = None
        self.note: dict[str, Any] = {"input": "crop", "frame_px": None, "searches": 0, "found_in": [],
                                     "restarts_lost": 0, "restarts_edge": 0, "crops": []}

    def _search(self, frame: np.ndarray) -> tuple[float, float, float, float] | None:
        h, w = frame.shape[:2]
        self.note["searches"] += 1
        scale = min(1.0, self._max_width / w)  # today's input first: the whole frame shrunk to max_width
        small = cv2.resize(frame, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
        _, vis, px = self._finder.detect(cv2.cvtColor(small, cv2.COLOR_BGR2RGB), 0)
        box = landmark_box(None if px is None else np.asarray(px, float) / scale, vis)
        if box is not None:
            self.note["found_in"].append("whole frame")
            return box
        best: tuple[tuple[float, float], tuple[float, float, float, float]] | None = None
        for x0, y0, side in tiles(w, h):
            fed = fed_side(side, self._max_width)
            _, vis, px = self._finder.detect(_square(frame, x0, y0, side, fed), 0)
            box = landmark_box(None if px is None else _to_frame(px, x0, y0, side / fed), vis)
            if box is None:
                continue
            score = (float(np.mean(vis)), max(box[2] - box[0], box[3] - box[1]))
            if best is None or score > best[0]:
                best = (score, box)
        if best is None:
            return None
        self.note["found_in"].append("tile")
        return best[1]

    def _start(self, box: tuple[float, float, float, float], w: int, h: int, why: str | None) -> None:
        if self._tracker is not None:
            self._tracker.close()
            self._tracker = None
        if why:
            self.note[f"restarts_{why}"] += 1
        x0, y0, side = crop_around(box, w, h)
        fed = fed_side(side, self._max_width)
        self._crop = (x0, y0, side, fed)
        self.note["crops"].append([x0, y0, side, fed])
        self._tracker = self._make()
        self._lost = 0

    def _near_edge(self, box: tuple[float, float, float, float], w: int, h: int) -> bool:
        assert self._crop is not None
        x0, y0, side, _ = self._crop
        m = EDGE_FRAC * side
        return ((x0 > 0 and box[0] < x0 + m) or (x0 + side < w and box[2] > x0 + side - m)
                or (y0 > 0 and box[1] < y0 + m) or (y0 + side < h and box[3] > y0 + side - m))

    def detect(self, frame_bgr: np.ndarray, ms: int) -> Found:
        h, w = frame_bgr.shape[:2]
        self.note["frame_px"] = [int(w), int(h)]
        if self._tracker is None or self._lost >= LOST_FRAMES:
            box = self._search(frame_bgr)
            if box is None:
                return None, np.zeros(33), None
            self._start(box, w, h, None if self._tracker is None else "lost")
        elif self._recentre is not None:
            self._start(self._recentre, w, h, "edge")
        self._recentre = None
        assert self._tracker is not None and self._crop is not None
        x0, y0, side, fed = self._crop
        world, vis, px = self._tracker.detect(_square(frame_bgr, x0, y0, side, fed), ms)
        vis = np.asarray(vis, float)
        if world is None:
            self._lost += 1
            return None, vis, None
        self._lost = 0
        if px is None:
            return world, vis, None
        full = _to_frame(px, x0, y0, side / fed)
        box = landmark_box(full, vis)
        if box is not None and self._near_edge(box, w, h):
            self._recentre = box
        return world, vis, full

    def close(self) -> None:
        if self._tracker is not None:
            self._tracker.close()
            self._tracker = None


def extract_raw(
    video_path: str,
    start_s: float = 0.0,
    end_s: float | None = None,
    model_path: str = DEFAULT_MODEL,
    max_width: int = 1280,
    step: int = 1,
    crop_large_frames: bool = True,
) -> dict:
    """Run pose on [start_s, end_s) of a clip. Returns numpy arrays (see module doc).

    step > 1 runs pose on every step-th frame only (the others are still grabbed, so the
    frame numbers stay in step); `t` then holds the times of the frames that were posed.
    Frames wider than LARGE_FRAME_WIDTH are posed on a crop around the player (module doc), and
    the result then has "pose_input", the track's note; crop_large_frames=False poses them the
    old way (the whole frame shrunk), for comparisons.
    """
    if not np.isfinite(start_s) or start_s < 0 or max_width <= 0 or step < 1:
        raise ValueError("Invalid extraction start, max_width or step")
    if end_s is not None and (not np.isfinite(end_s) or end_s <= start_s):
        raise ValueError("Invalid extraction end")
    cap = cv2.VideoCapture(video_path)
    t, img, world, vis = [], [], [], []
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        n_total = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        w, h = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        if (not cap.isOpened() or not np.isfinite([fps, n_total, w, h]).all()
                or min(fps, n_total, w, h) <= 0):
            raise ValueError(f"Cannot read video: {video_path}")
        n_total, w, h = int(n_total), int(w), int(h)
        f0 = int(start_s * fps)
        f1 = n_total if end_s is None else min(n_total, int(end_s * fps))
        if f0 >= f1:
            raise ValueError("Extraction interval contains no video frames")
        import mediapipe as mp

        cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
        scale = min(1.0, max_width / w)
        large = crop_large_frames and w > LARGE_FRAME_WIDTH
        with (_crop_track(model_path, max_width) if large else _landmarker(model_path)) as lm:
            for i in range(f0, f1):
                if (i - f0) % step:
                    if not cap.grab():
                        break
                    continue
                ok, frame = cap.read()
                if not ok:
                    break
                if large:
                    world_i, vis_i, img_i = lm.detect(frame, int(i * 1000 / fps))  # img_i: full-frame pixels
                    t.append(i / fps)
                    found = world_i is not None and img_i is not None
                    img.append(img_i if found else np.full((33, 3), np.nan))
                    world.append(world_i if found else np.full((33, 3), np.nan))
                    vis.append(vis_i if found else np.zeros(33))
                    continue
                if scale < 1.0:
                    frame = cv2.resize(frame, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                res = lm.detect_for_video(
                    mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), int(i * 1000 / fps)
                )
                t.append(i / fps)
                if res.pose_landmarks:
                    p, q = res.pose_landmarks[0], res.pose_world_landmarks[0]
                    img.append([[l.x * w, l.y * h, l.z * w] for l in p])
                    world.append([[l.x, l.y, l.z] for l in q])
                    vis.append([l.visibility for l in p])
                else:
                    img.append(np.full((33, 3), np.nan))
                    world.append(np.full((33, 3), np.nan))
                    vis.append(np.zeros(33))
            note = lm.note if large else None
        if not t:
            raise ValueError("No video frames could be decoded in the extraction interval")
    finally:
        cap.release()

    out = {
        "fps": fps,
        "size": (w, h),
        "t": np.asarray(t),
        "img": np.asarray(img, dtype=float),
        "world": np.asarray(world, dtype=float),
        "vis": np.asarray(vis, dtype=float),
    }
    if note is not None:
        out["pose_input"] = note
    return out


@contextmanager
def _crop_track(model_path: str, max_width: int) -> Iterator[CropTrack]:
    """extract_raw's CropTrack on the pose landmarker, closed with its finder."""
    finder = LandmarkerDetector(model_path, video=False)
    track = CropTrack(lambda: LandmarkerDetector(model_path), finder, max_width)
    try:
        yield track
    finally:
        track.close()
        finder.close()


def smooth(x: np.ndarray, win: int = 5) -> np.ndarray:
    """Centred average within finite runs; never bridge a missing interval."""
    from pipeline.kinematics import runs

    win = min(win, len(x))
    if win <= 1:
        return x
    result = np.full_like(x, np.nan, dtype=float)
    source = x.reshape(len(x), -1)
    target = result.reshape(len(x), -1)
    for column in range(source.shape[1]):
        for start, end in runs(np.isfinite(source[:, column])):
            kernel = np.ones(min(win, end - start))
            target[start:end, column] = (np.convolve(source[start:end, column], kernel, 'same')
                                         / np.convolve(np.ones(end - start), kernel, 'same'))
    return result


def to_swing(raw: dict, f0: int = 0, f1: int | None = None, smooth_win: int = 3,
             *, swing_id: str = "swing", contact_frame: int | None = None) -> dict:
    """Serialize a complete Swing; reject missing poses rather than invent zeros.

    contact_frame is relative to the selected window. Without a measured contact,
    the fastest right-wrist frame is an explicitly approximate contact proxy.
    Each frame includes 33 boolean filled flags, preserving upstream provenance
    and marking missing input joints reconstructed by bounded angle filling.
    """
    original = np.asarray(raw["world"])
    if original.ndim != 3 or original.shape[1:] != (33, 3):
        raise ValueError("A swing needs at least two frames of 33 joints")
    filled = ~np.isfinite(original).all(axis=2)
    if "filled" in raw:
        provided = np.asarray(raw["filled"])
        if provided.shape != original.shape[:2] or provided.dtype != np.bool_:
            raise ValueError("filled must be a boolean array of shape (frames, 33)")
        filled |= provided
    visibility = np.asarray(raw.get('vis', np.where(filled, 0., 1.)), dtype=float)
    if 'vis' in raw:
        if visibility.shape != original.shape[:2] or not np.isfinite(visibility).all() or np.any((visibility < 0) | (visibility > 1)):
            raise ValueError('vis must contain 33 finite confidence values in [0, 1] per frame')
        original = original.copy()
        original[(visibility <= .1) & ~filled] = np.nan
        filled |= ~np.isfinite(original).all(axis=2) | (visibility < .5)
    visibility = visibility[f0:f1]
    filled = filled[f0:f1]
    from pipeline.kinematics import gap_limit, repair_pose
    if smooth_win > 1:
        world, filled = repair_pose(original[f0:f1], max_gap=gap_limit(float(raw['fps'])),
                                    win=smooth_win, filled=filled, provenance=True)
    else:
        world = original[f0:f1].copy()
    t = raw["t"][f0:f1]
    if len(t) < 2 or world.shape != (len(t), 33, 3):
        raise ValueError("A swing needs at least two frames of 33 joints")
    if not np.isfinite(world).all():
        raise ValueError("Swing contains missing joints; choose a fully tracked window")
    world = world - ((world[:, 23] + world[:, 24]) / 2)[:, None, :]
    if contact_frame is None:
        contact_frame = int(np.argmax(np.linalg.norm(np.diff(world[:, 16], axis=0), axis=1))) + 1
    if not 0 <= contact_frame < len(t):
        raise ValueError("Contact frame is outside the swing")
    frames = [
        {"t": float(ti - t[0]), "joints": wj.round(6).tolist(), "filled": mask.tolist(),
         "visibility": confidence.tolist()}
        for ti, wj, mask, confidence in zip(t, world, filled, visibility)
    ]
    return {"id": swing_id, "fps": float(raw["fps"]),
            "contactFrame": int(contact_frame), "frames": frames}


def extract_pose(video_path: str) -> dict:
    """Return {"fps": ..., "frames": [{"t": seconds, "joints": [[x, y, z], ...33]}]}."""
    return to_swing(extract_raw(video_path))
