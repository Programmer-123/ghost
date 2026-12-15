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
crop around the player at native resolution (CropTrack, shared by both).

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
from pathlib import Path

import cv2
import numpy as np

DEFAULT_MODEL = os.environ.get(
    "GHOST_POSE_MODEL", str(Path.home() / "ghost-models" / "pose_landmarker_heavy.task")
)


def _landmarker(model_path: str):
    from mediapipe.tasks.python import BaseOptions
    from mediapipe.tasks.python import vision

    opts = vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=model_path),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    return vision.PoseLandmarker.create_from_options(opts)


def extract_raw(
    video_path: str,
    start_s: float = 0.0,
    end_s: float | None = None,
    model_path: str = DEFAULT_MODEL,
    max_width: int = 1280,
    step: int = 1,
) -> dict:
    """Run pose on [start_s, end_s) of a clip. Returns numpy arrays (see module doc).

    step > 1 runs pose on every step-th frame only (the others are still grabbed, so the
    frame numbers stay in step); `t` then holds the times of the frames that were posed.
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
        with _landmarker(model_path) as lm:
            for i in range(f0, f1):
                if (i - f0) % step:
                    if not cap.grab():
                        break
                    continue
                ok, frame = cap.read()
                if not ok:
                    break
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
        if not t:
            raise ValueError("No video frames could be decoded in the extraction interval")
    finally:
        cap.release()

    return {
        "fps": fps,
        "size": (w, h),
        "t": np.asarray(t),
        "img": np.asarray(img, dtype=float),
        "world": np.asarray(world, dtype=float),
        "vis": np.asarray(vis, dtype=float),
    }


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
