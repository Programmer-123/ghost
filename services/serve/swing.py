"""The swing measures that come from the video: pose landmarks and the toss apex click, in court metres. Owner: aryan.

The camera behind the server is recovered from the ground homography (camera.from_homography). The server's ground
spot is the middle of the feet (MediaPipe heels and toes, else ankles) mapped through the homography. A point on
the body or the ball is placed where its ray crosses the vertical plane across the court through that spot
(y = the server's y). The ball and the racket hand are a little in front of that plane (ASSUMED in it): 0.4 m in
front changes a height by about 0.4 x (height - camera height) / distance, a few centimetres.

The six swing measures, named before any session (pre-registered in MEASURES):

- toss_side_m: the toss apex (your click, key a) sideways from the middle of the feet, + towards the hitting arm.
- toss_height_m: the toss apex's height above the court.
- contact_height_m: the hitting wrist's height above the court at the contact frame (the ball is about a racket
  length higher; the wrist is what the pose sees).
- peak_arm_speed_dps: from the watch (watchjoin.py).
- toss_to_impact_s: from the tossing hand's highest point (pose, within 2 s before contact) to the impact (the
  watch's knock on the video clock, else the clicked contact frame).
- shock_g: from the watch (watchjoin.py).

A measure that cannot be worked out stays empty with its reason; nothing is filled in or guessed.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from serve import camera as cm
from serve.homography import Calibration

MEASURES = ("toss_side_m", "toss_height_m", "contact_height_m", "peak_arm_speed_dps", "toss_to_impact_s", "shock_g")
POSE_MEASURES = ("toss_side_m", "toss_height_m", "contact_height_m", "toss_to_impact_s")
WATCH_MEASURES = ("peak_arm_speed_dps", "shock_g")
UNITS = {"toss_side_m": "m", "toss_height_m": "m", "contact_height_m": "m", "peak_arm_speed_dps": "deg/s",
         "toss_to_impact_s": "s", "shock_g": "g"}

WRIST = {"left": 15, "right": 16}
FEET = (29, 30, 31, 32)  # heels and toes (MediaPipe "foot index")
ANKLES = (27, 28)
MIN_VIS = 0.5
TOSS_SEARCH_S = 2.0
TOSS_MIN_FRAMES = 8
FRAME_MATCH_FRAMES = 0.6  # a pose frame further than this many frames from the asked-for time does not count


def ground_px(img: np.ndarray, vis: np.ndarray) -> np.ndarray | None:
    """The middle of the feet in one frame's pixels, or None when the feet are not seen."""
    for idx in (FEET, ANKLES):
        ok = [i for i in idx if vis[i] >= MIN_VIS and np.isfinite(img[i, :2]).all()]
        if len(ok) >= 2:
            return img[ok, :2].mean(axis=0)
    return None


def _nearest(t: np.ndarray, at: float, fps: float) -> int | None:
    if not len(t):
        return None
    k = int(np.argmin(np.abs(t - at)))
    return k if abs(t[k] - at) <= FRAME_MATCH_FRAMES / fps + 1e-9 else None


def _ground_xy(cal: Calibration, img: np.ndarray, vis: np.ndarray) -> np.ndarray | None:
    g = ground_px(img, vis)
    return None if g is None else cal.to_court(g)[0]


def pose_measures(pose: dict[str, Any] | None, cal: Calibration, cam: cm.Camera | None, fps: float, hand: str,
                  contact_s: float | None, impact_s: float | None,
                  apex: tuple[float, list[float]] | None) -> tuple[dict[str, Any], dict[str, str]]:
    """(values, reasons) for the four video measures of one serve. pose: {"t", "img" (n, 33, 2+), "vis" (n, 33)}
    on the clip's clock; apex: (time s, [x, y] pixel) of the clicked toss apex, or None."""
    vals: dict[str, Any] = {k: None for k in POSE_MEASURES}
    why: dict[str, str] = {}
    if cam is None:
        return vals, {k: "the camera could not be recovered from the calibration" for k in POSE_MEASURES}
    if pose is None or not len(pose.get("t", [])):
        return vals, {k: "no pose for this serve" for k in POSE_MEASURES}
    t = np.asarray(pose["t"], float)
    img = np.asarray(pose["img"], float)
    vis = np.asarray(pose["vis"], float)
    hit, toss = WRIST[hand], WRIST["left" if hand == "right" else "right"]
    side_sign = 1.0 if hand == "right" else -1.0

    # toss apex: side and height
    if apex is None:
        why["toss_side_m"] = why["toss_height_m"] = "no toss apex clicked (key a)"
    else:
        k = _nearest(t, apex[0], fps)
        g = None if k is None else _ground_xy(cal, img[k], vis[k])
        if g is None:
            why["toss_side_m"] = why["toss_height_m"] = "the server's feet are not seen at the toss apex frame"
        else:
            p = cm.on_plane_y(cam, np.array([apex[1]]), float(g[1]))[0]
            if np.isfinite(p).all():
                vals["toss_side_m"] = float(side_sign * (p[0] - g[0]))
                vals["toss_height_m"] = float(p[2])
            else:
                why["toss_side_m"] = why["toss_height_m"] = "the toss apex ray does not reach the server's plane"

    # contact: wrist height
    if contact_s is None:
        why["contact_height_m"] = "no contact frame (click it with key c, or sync the watch)"
    else:
        k = _nearest(t, contact_s, fps)
        g = None if k is None else _ground_xy(cal, img[k], vis[k])
        if k is None or g is None:
            why["contact_height_m"] = "no pose with the feet seen at the contact frame"
        elif vis[k, hit] < MIN_VIS or not np.isfinite(img[k, hit, :2]).all():
            why["contact_height_m"] = "the hitting wrist is not seen at the contact frame"
        else:
            vals["contact_height_m"] = float(cm.on_plane_y(cam, img[k:k + 1, hit, :2], float(g[1]))[0, 2])

    # toss to impact
    end = impact_s if impact_s is not None else contact_s
    if end is None:
        why["toss_to_impact_s"] = "no impact time (no watch knock and no contact frame)"
    else:
        sel = np.flatnonzero((t >= end - TOSS_SEARCH_S) & (t <= end))
        heights, times = [], []
        for k in sel:
            g = _ground_xy(cal, img[k], vis[k])
            if g is None or vis[k, toss] < MIN_VIS or not np.isfinite(img[k, toss, :2]).all():
                continue
            heights.append(float(cm.on_plane_y(cam, img[k:k + 1, toss, :2], float(g[1]))[0, 2]))
            times.append(float(t[k]))
        if len(heights) < TOSS_MIN_FRAMES:
            why["toss_to_impact_s"] = "the tossing hand is seen in too few frames before contact"
        else:
            j = int(np.argmax(heights))
            if j == 0:
                why["toss_to_impact_s"] = "the tossing hand is highest at the start of the pose window"
            else:
                vals["toss_to_impact_s"] = float(end - times[j])
    return vals, why


def server_ground(pose: dict[str, Any] | None, cal: Calibration, fps: float, at_s: float | None) -> np.ndarray | None:
    """The server's court (x, y) at time at_s (nearest pose frame), or None."""
    if pose is None or at_s is None or not len(pose.get("t", [])):
        return None
    t = np.asarray(pose["t"], float)
    k = _nearest(t, at_s, fps)
    if k is None:
        return None
    return _ground_xy(cal, np.asarray(pose["img"], float)[k], np.asarray(pose["vis"], float)[k])


WINDOW_S = (2.3, 0.35)  # pose is run from this long before the contact to this long after


def pose_windows(serves: list[dict[str, Any]], fps: float, flight_guess_s: float) -> dict[str, tuple[float, float]]:
    """(start, end) clip seconds of the pose window around each serve's contact (or a bounce-based guess)."""
    out = {}
    for s in serves:
        if s["contact_frame"] is not None:
            anchor = s["contact_frame"] / fps
        elif s["bounce"] is not None:
            anchor = s["bounce"]["frame"] / fps - flight_guess_s
        else:
            continue
        out[s["id"]] = (max(0.0, anchor - WINDOW_S[0]), anchor + WINDOW_S[1])
    return out


def run_pose(clip: str, windows: dict[str, tuple[float, float]], pose_fn: Any = None,
             progress: Any = None) -> dict[str, dict[str, Any]]:
    """Pose on each serve's window with the repo's own pose pipeline (pipeline.pose.extract_raw, MediaPipe), keeping
    the image landmarks (x, y in full-frame pixels) and their visibility."""
    if pose_fn is None:
        from pipeline.pose import extract_raw as pose_fn  # MediaPipe and OpenCV load only when the video is needed
    out = {}
    for k, (sid, (a, b)) in enumerate(windows.items()):
        raw = pose_fn(str(clip), start_s=a, end_s=b)
        img = np.asarray(raw["img"], float)[:, :, :2]
        out[sid] = {"t": np.asarray(raw["t"], float).round(5).tolist(), "img": img.round(2).tolist(),
                    "vis": np.asarray(raw["vis"], float).round(3).tolist()}
        if progress:
            progress(k + 1, len(windows), sid)
    return out
