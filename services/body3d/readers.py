"""The trackers under test, each given one picture and nothing else: no picture before or after it, no truth.

MediaPipe Pose heavy (Apache 2.0) is what the live body check runs. InstantHMR medium-commercial (code Apache 2.0,
weights under the SAM License, the only size its authors clear for commercial use) fits a whole body model to a crop.
Neither set of weights is in this repository. mediapipe, onnxruntime and cv2 are imported only when a reader is made.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from .angles import MEDIAPIPE

#: InstantHMR's 70 points, in the order of angles.J.
MHR70 = [5, 6, 7, 8, 62, 41, 9, 10, 11, 12, 13, 14]


class MediaPipe:
    def __init__(self, model: Path):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        self._mp = mp
        self._pose = vision.PoseLandmarker.create_from_options(
            vision.PoseLandmarkerOptions(base_options=BaseOptions(model_asset_path=str(model)), running_mode=vision.RunningMode.IMAGE)
        )

    def __call__(self, rgb: np.ndarray) -> dict[str, np.ndarray] | None:
        """`uv` pixels (12, 2), `seen` (12,), `p` metres in camera axes (12, 3), `all_uv` every point for a box."""
        got = self._pose.detect(self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)))
        if not got.pose_landmarks:
            return None
        h, w = rgb.shape[:2]
        uv = np.array([[q.x * w, q.y * h] for q in got.pose_landmarks[0]])
        p = np.array([[q.x, q.y, q.z] for q in got.pose_world_landmarks[0]])
        seen = np.array([q.visibility for q in got.pose_landmarks[0]])
        return {"uv": uv[MEDIAPIPE], "seen": seen[MEDIAPIPE], "p": p[MEDIAPIPE], "all_uv": uv}


def box_of(all_uv: np.ndarray) -> np.ndarray:
    """A person box from MediaPipe's points: the head and the feet stick out past them a little."""
    lo, hi = all_uv.min(0), all_uv.max(0)
    pad = 0.05 * (hi - lo).max()
    return np.concatenate([lo - pad, hi + pad])


class InstantHMR:
    """Crop, network, body, as the authors' instanthmr/inference.py does it, on the CPU."""

    MEAN = np.array([0.485, 0.456, 0.406], np.float32)
    STD = np.array([0.229, 0.224, 0.225], np.float32)
    SIDE = 288

    def __init__(self, network: Path, body: Path, threads: int = 1):
        import onnxruntime as ort

        o = ort.SessionOptions()
        o.intra_op_num_threads = threads
        self._net = ort.InferenceSession(str(network), o, providers=["CPUExecutionProvider"])
        self._body = ort.InferenceSession(str(body), o, providers=["CPUExecutionProvider"])

    def __call__(self, rgb: np.ndarray, box: np.ndarray, focal: float | None = None) -> dict[str, np.ndarray]:
        import cv2

        h, w = rgb.shape[:2]
        f = focal or 1.05 * math.hypot(h, w)
        cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        size = max(box[2] - box[0], box[3] - box[1])
        x0, y0 = math.floor(cx - size * 0.6), math.floor(cy - size * 0.6)
        x1, y1 = math.ceil(cx + size * 0.6), math.ceil(cy + size * 0.6)
        sx, sy = (x1 - x0) / self.SIDE, (y1 - y0) / self.SIDE
        m = np.array([[sx, 0, x0 + 0.5 * sx - 0.5], [0, sy, y0 + 0.5 * sy - 0.5]])
        crop = cv2.warpAffine(rgb, m, (self.SIDE, self.SIDE), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
        x = ((crop.astype(np.float32) / 255 - self.MEAN) / self.STD).transpose(2, 0, 1)[None]
        cond = np.array([[math.atan((cx - w / 2) / f), math.atan((cy - h / 2) / f), size / f]], np.float32)
        mhr, shape, at, uv = self._net.run(["mhr_params", "shape_params", "cam_trans", "joints_2d"], {"image": np.ascontiguousarray(x), "cliff_cond": cond})
        p = self._body.run(["joints_3d"], {"mhr_params": mhr, "shape_params": shape})[0][0]
        uv = (uv[0] + 1) / 2 * [x1 - x0, y1 - y0] + [x0, y0]
        return {"uv": uv[MHR70], "p": p[MHR70], "at": at[0]}
