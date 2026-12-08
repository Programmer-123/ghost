"""A fake data session under a test's tmp_path: two tiny clips, their sidecars and hand clicks. Owner: aryan.

Everything here is MOCK and lives only inside tmp_path; the tiny clips are written there (lossless FFV1) and
nowhere else. The wall clicks in pilot_eye.yaml are a pinhole camera's projections of the tin and service line
ends, as in measure/tests/test_wall_point.py.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

W, H, FOCAL, FPS, N = 320, 240, 420.0, 240.0, 64
NAME = "2026-12-05-data1"
BALL_PX = 6.0
YAML = ("hand: right\n"
        "phone: {from_front_wall_m: 9.5, from_forehand_wall_m: 3.2, height_m: 1.3, spot: A}\n"
        "hitting_spot: {from_front_wall_m: 5.0, from_forehand_wall_m: 1.0}\n"
        "target: {from_forehand_wall_m: 0.8, height_m: 1.78}\n"
        "cross: {from_forehand_wall_m: 1.5, height_m: 1.0}\n"
        "feed: none\n")


def _project(X: np.ndarray) -> np.ndarray:
    pos, look = np.array([3.2, 1.3, 9.5]), np.array([3.2, 1.7, 0.0])
    fwd = (look - pos) / np.linalg.norm(look - pos)
    right = np.cross(fwd, [0.0, 1.0, 0.0])
    right /= np.linalg.norm(right)
    R = np.stack([right, np.cross(fwd, right), fwd])
    c = (np.atleast_2d(X) - pos) @ R.T
    return np.column_stack([FOCAL * c[:, 0] / c[:, 2] + W / 2, FOCAL * c[:, 1] / c[:, 2] + H / 2])


def wall_px() -> dict[str, list[float]]:
    pts = {"tin_left": (0.0, 0.48), "tin_right": (6.4, 0.48), "service_left": (0.0, 1.78),
           "service_right": (6.4, 1.78)}
    return {k: [round(float(v), 2) for v in _project(np.array([[x, y, 0.0]]))[0]] for k, (x, y) in pts.items()}


def ball_at(k: int, start: tuple[float, float]) -> np.ndarray:
    return np.array([start[0] + 3.5 * k, start[1] - 1.2 * k])


def write_clip(path: Path, start: tuple[float, float], seed: int) -> None:
    import cv2

    rng = np.random.default_rng(seed)
    tmp = path.with_suffix(".avi")
    out = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"FFV1"), FPS, (W, H), isColor=False)
    if not out.isOpened():
        import pytest

        pytest.skip("this OpenCV can't write FFV1")
    yy, xx = np.mgrid[0:H, 0:W]
    for k in range(N):
        img = np.full((H, W), 175.0)
        cx, cy = ball_at(k, start)
        img -= 95.0 * np.clip(BALL_PX / 2 + 0.5 - np.hypot(xx - cx, yy - cy), 0, 1)
        img += rng.normal(0, 2.0, img.shape)
        out.write(np.clip(np.round(img), 0, 255).astype(np.uint8))
    out.release()
    os.replace(tmp, path)


def make_session(root: Path, name: str = NAME, clicks_per_clip: int = 2) -> tuple[Path, Path, int]:
    """(raw sessions folder, processed sessions folder, clicks written)."""
    raw = root / "data" / "raw" / "sessions"
    proc = root / "data" / "processed" / "sessions"
    folder = raw / name
    (folder / "phone").mkdir(parents=True)
    (folder / "session.yaml").write_text(YAML)
    eye = "wall_px:\n  A:\n" + "".join(f"    {k}: {v}\n" for k, v in wall_px().items())
    (folder / "pilot_eye.yaml").write_text(eye + f"ball_px_across:\n  A: {BALL_PX}\n")
    (proc / name).mkdir(parents=True)
    lines = []
    for c, (clip, start) in enumerate((("GC_20261205-101500_A1.mov", (60.0, 150.0)),
                                       ("GC_20261205-102000_A1.mov", (40.0, 120.0)))):
        write_clip(folder / "phone" / clip, start, seed=c)
        t = np.arange(N) / FPS + 0.010
        us = np.round((t - t[0]) * 1e6).astype(int)
        side = {"schema": "ghostcapture-sidecar/1", "block": "A1",
                "clock": {"first_video_frame_utc_ms": 1_796_300_000_010.0 + 1e6 * c,
                          "first_audio_sample_utc_ms": 1_796_300_000_000.0 + 1e6 * c},
                "recording": {"duration_s": N / FPS}, "frames": {"count": N, "frame_times_us": us.tolist()},
                "video": {"fps": FPS}}
        (folder / "phone" / clip.replace(".mov", ".json")).write_text(json.dumps(side))
        for j in range(clicks_per_clip):
            f = 20 + 10 * j + 2 * c
            x, y = ball_at(f, start)
            lines.append({"v": 1, "id": f"fix-{c}{j:011d}", "at": "2026-12-05T10:00:00Z", "action": "fix",
                          "session": name, "hit_id": f"{name}-{c}{j:02d}", "clip": clip,
                          "sound_t_contact_s": 0.1 + 0.2 * j, "contact": None,
                          "wall": {"frame": f, "ball_px": [round(float(x), 1), round(float(y), 1)],
                                   "frame_size": [W, H], "time": "hand", "spot": "A"},
                          "changed": ["wall_point"], "old": {}, "mapped": None})
    (proc / name / "fixes.jsonl").write_text("".join(json.dumps(r) + "\n" for r in lines))
    return raw, proc, len(lines)


def media(clip: Path) -> dict[str, float]:
    return {"video_start_s": 0.010, "audio_start_s": 0.0}
