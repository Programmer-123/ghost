"""A fake data session under a test's tmp_path: two clips' sidecars, hand clicks and frames. Owner: aryan.

Everything here is MOCK and lives only inside tmp_path. No video file is written or read: each clip is an empty
placeholder file (so measure.session lists it), and its frames are rendered in memory and served by a stand-in for
measure.wall_point.read_windows that make_session installs with the test's monkeypatch. The stand-in keeps
read_windows' contract (window number, frame indices, grey frames; windows in order of their last frame). The wall
clicks in pilot_eye.yaml are a pinhole camera's projections of the tin and service line ends, as in
measure/tests/test_wall_point.py.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np
import pytest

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


def clip_frames(start: tuple[float, float], seed: int) -> np.ndarray:
    """The clip's N grey frames, rendered in memory."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:H, 0:W]
    out = np.empty((N, H, W), np.uint8)
    for k in range(N):
        img = np.full((H, W), 175.0)
        cx, cy = ball_at(k, start)
        img -= 95.0 * np.clip(BALL_PX / 2 + 0.5 - np.hypot(xx - cx, yy - cy), 0, 1)
        img += rng.normal(0, 2.0, img.shape)
        out[k] = np.clip(np.round(img), 0, 255).astype(np.uint8)
    return out


def memory_reader(frames: dict[str, np.ndarray]) -> Callable[..., Iterator[tuple[int, np.ndarray, np.ndarray]]]:
    """A stand-in for measure.wall_point.read_windows over frames held in memory, keyed by clip file name."""
    from measure.wall_point import WallPointError

    def read_windows(clip: Path, windows: list[tuple[int, int]], n_times: int):
        grey = frames.get(Path(clip).name)
        if grey is None:
            raise WallPointError(f"can't read the video of {Path(clip).name}")
        if abs(grey.shape[0] - n_times) > 1:
            raise WallPointError(f"{Path(clip).name} has {grey.shape[0]} video frames but {n_times} frame times")
        for k in sorted(range(len(windows)), key=lambda j: windows[j][1]):
            a, b = windows[k]
            idx = np.arange(max(0, a), min(b, grey.shape[0] - 1) + 1, dtype=int)
            yield k, idx, grey[idx].copy()

    return read_windows


def make_session(root: Path, monkeypatch: pytest.MonkeyPatch, name: str = NAME,
                 clicks_per_clip: int = 2) -> tuple[Path, Path, int]:
    """(raw sessions folder, processed sessions folder, clicks written); installs the in-memory frame reader."""
    raw = root / "data" / "raw" / "sessions"
    proc = root / "data" / "processed" / "sessions"
    folder = raw / name
    (folder / "phone").mkdir(parents=True)
    (folder / "session.yaml").write_text(YAML)
    eye = "wall_px:\n  A:\n" + "".join(f"    {k}: {v}\n" for k, v in wall_px().items())
    (folder / "pilot_eye.yaml").write_text(eye + f"ball_px_across:\n  A: {BALL_PX}\n")
    (proc / name).mkdir(parents=True)
    lines, frames = [], {}
    for c, (clip, start) in enumerate((("GC_20261205-101500_A1.mov", (60.0, 150.0)),
                                       ("GC_20261205-102000_A1.mov", (40.0, 120.0)))):
        (folder / "phone" / clip).write_bytes(b"")  # a placeholder, never decoded
        frames[clip] = clip_frames(start, seed=c)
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
    monkeypatch.setattr("measure.wall_point.read_windows", memory_reader(frames))
    return raw, proc, len(lines)


def media(clip: Path) -> dict[str, float]:
    return {"video_start_s": 0.010, "audio_start_s": 0.0}
