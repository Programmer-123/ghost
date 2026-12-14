"""A drawn court seen by a known camera, for the tests: true click pixels and a tiny video. MOCK. Owner: aryan.

Nothing here is a real recording. The camera stands where spot A would be (back wall, near the middle, 1.4 m up)
and looks at the front wall; its pixels are the "true" clicks a careful person would make.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from mapclick import floormap as fm
from mapclick import points as pt


def camera(width: int = 1920, height: int = 1080, fov_deg: float = 66.0, position: Any = (3.4, 1.4, 9.5),
           target: Any = (3.2, 0.8, 3.0), roll_deg: float = 0.5) -> Any:
    """A pinhole camera (bounce.camera.Camera) in court coordinates."""
    c = np.asarray(position, float)
    r = fm.look_at(c, np.asarray(target, float), roll_deg)
    return fm.Camera(fm.focal_from_fov(width, height, fov_deg), (width - 1) / 2.0, (height - 1) / 2.0, r, c,
                     width, height)


def true_clicks(cam: Any, margin_px: float = 4.0) -> dict[str, list[float]]:
    """Every named court point in the frame, at its exact pixel."""
    out = {}
    for name in (*pt.WALL_ORDER, *pt.FLOOR_ORDER):
        X = np.asarray([fm.POINTS[name]], float)
        if bool(cam.in_frame(X, margin_px)[0]):
            out[name] = [float(v) for v in cam.project(X)[0]]
    return out


def cross_px(cam: Any, from_forehand_m: float, height_m: float, hand: str = "right") -> list[float]:
    x = 6.40 - from_forehand_m if hand == "right" else from_forehand_m
    return [float(v) for v in cam.project(np.asarray([[x, height_m, 0.0]], float))[0]]


def line_clicks(cam: Any, line: str, fractions: tuple[float, ...] = (0.3, 0.7)) -> list[list[float]]:
    a, b = (np.asarray(p, float) for p in fm.LINES[line])
    return [[float(v) for v in cam.project((a + f * (b - a))[None, :])[0]] for f in fractions]


def frame_image(cam: Any, shade: int = 90) -> np.ndarray:
    """A grey court with its painted lines in white and red, as the camera sees it (BGR)."""
    import cv2

    img = np.full((cam.height, cam.width, 3), shade, np.uint8)
    for poly in fm.overlay(cam):
        p = np.round(np.asarray(poly)).astype(np.int32)
        cv2.polylines(img, [p], False, (240, 240, 240), 2, cv2.LINE_AA)
    return img


def write_video(path: Path, cam: Any, n_frames: int = 8, fps: float = 30.0) -> Path:
    """A tiny MJPG clip of the drawn court; each frame a little brighter, so frames can be told apart."""
    import cv2

    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (cam.width, cam.height))
    try:
        for i in range(n_frames):
            w.write(frame_image(cam, 60 + 10 * i))
    finally:
        w.release()
    return path
