"""Who is hitting, in a match between a right-hander and a left-hander (clips.json hand R+L).

A tracker slot follows whoever it holds, so a slot is not a player, and the pose alone cannot tell a right-hander
from a left-hander at broadcast size (on matches between right-handers, the wrist cues pick the right hand in 55%
of swings). Shirts can: the two players wear different colours. So:
- colour_samples(): the torso colour of each slot twice a second over the clip, read from the clip on this computer.
  Only the numbers are kept (players/<clip>.npz, next to the swings, git-ignored), never a frame.
- two_players(): the samples split into two colours (k-means), with how clear each sample is.
- The label page shows a few pictures of each colour and asks you once which one is the left-hander, or that both
  play right-handed after all. Answers go to players.json, with the colours, so they survive reruns.
- hand_at(): each swing gets the hand of the shirt nearest in time on its own slot, within the same camera shot,
  or None when the colour is unclear (that swing is left out).
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import numpy as np

SAMPLE_S = 0.5      # one colour sample per slot this often
NEAR_S = 1.0        # a swing takes the colour of its slot's nearest sample within this, in the same camera shot
MIN_MARGIN = 0.2    # (far - near) / (far + near), distances to the two shirt colours; below it the colour is unclear


def colour_samples(video: Path, raw2: dict, every_s: float = SAMPLE_S) -> dict[str, np.ndarray]:
    """Torso colour (Lab) of each tracked slot every every_s seconds, main camera only."""
    import cv2

    from proshape.pose2 import SLOTS, torso_colour

    t = np.asarray(raw2["t"], dtype=float)
    fps_raw = float(raw2["fps"])
    main = np.asarray(raw2.get("main", np.ones(len(t), bool)), dtype=bool)
    step = max(1, int(round(every_s * fps_raw)))
    want = [i for i in range(0, len(t), step) if main[i]]
    cap = cv2.VideoCapture(str(video))
    out = {"t": [], "slot": [], "frame": [], "lab": []}
    try:
        fps_v = cap.get(cv2.CAP_PROP_FPS) or fps_raw
        frames = [int(round(t[i] * fps_v)) for i in want]
        if not frames:
            return {k: np.asarray(v) for k, v in out.items()}
        pos = frames[0]
        cap.set(cv2.CAP_PROP_POS_FRAMES, pos)
        for i, f in zip(want, frames):
            while pos < f:
                cap.grab()
                pos += 1
            ok, frame = cap.read()
            pos += 1
            if not ok:
                break
            for s in range(SLOTS):
                pts = np.asarray(raw2["img"][i, s])
                if not np.isfinite(pts[[11, 12, 23, 24], :2]).all():
                    continue
                lab = torso_colour(frame, pts)
                if np.isfinite(lab).all():
                    out["t"].append(t[i]), out["slot"].append(s), out["frame"].append(i), out["lab"].append(lab)
    finally:
        cap.release()
    return {k: np.asarray(v, dtype=float if k in ("t", "lab") else int) for k, v in out.items()}


def cached_samples(folder: Path, clip_id: str, video: Path, raw2: dict, raw_path: Path) -> dict[str, np.ndarray]:
    """colour_samples(), kept in folder/players/<clip>.npz until the pose file changes."""
    path = Path(folder) / "players" / f"{clip_id}.npz"
    if path.exists() and (not Path(raw_path).exists() or path.stat().st_mtime >= Path(raw_path).stat().st_mtime):
        with np.load(path, allow_pickle=False) as z:
            return {k: z[k] for k in z.files}
    samples = colour_samples(video, raw2)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **samples)
    return samples


def two_players(lab: np.ndarray, iters: int = 30) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split shirt colours in two: (centres (2, 3), cluster (n,), margin (n,)). margin is (far - near) / (far + near)."""
    X = np.asarray(lab, dtype=float)
    if len(X) < 2:
        raise ValueError("need at least two colour samples")
    a = X[int(np.argmax(np.linalg.norm(X - X.mean(axis=0), axis=1)))]
    b = X[int(np.argmax(np.linalg.norm(X - a, axis=1)))]
    centres = np.stack([a, b])
    for _ in range(iters):
        d = np.linalg.norm(X[:, None, :] - centres[None], axis=2)
        cl = np.argmin(d, axis=1)
        new = np.stack([X[cl == k].mean(axis=0) if (cl == k).any() else centres[k] for k in range(2)])
        if np.allclose(new, centres):
            break
        centres = new
    d = np.linalg.norm(X[:, None, :] - centres[None], axis=2)
    cl = np.argmin(d, axis=1)
    near, far = d.min(axis=1), d.max(axis=1)
    margin = np.where(near + far > 0, (far - near) / np.maximum(near + far, 1e-9), 0.0)
    return centres, cl, margin


def answers_path(folder: Path) -> Path:
    return Path(folder) / "players.json"


def read_answers(folder: Path) -> dict:
    path = answers_path(folder)
    return json.loads(path.read_text()) if path.exists() else {}


def save_answer(folder: Path, clip_id: str, centres: np.ndarray, left: int | None, hands: str | None = None) -> dict:
    """left: which of the two colours (0 or 1) is the left-hander; or hands "R"/"L" when both play with one hand."""
    all_ = read_answers(folder)
    entry = {"at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "from": "label page"}
    if hands in ("R", "L"):
        entry["hands"] = hands
    elif left in (0, 1):
        entry["left_colour"] = [float(v) for v in centres[left]]
        entry["right_colour"] = [float(v) for v in centres[1 - left]]
    else:
        raise ValueError("say which colour is the left-hander, or that both play with one hand")
    all_[clip_id] = entry
    answers_path(folder).write_text(json.dumps(all_, indent=1))
    return entry


def hand_at(samples: dict[str, np.ndarray], answer: dict, raw2: dict,
            near_s: float = NEAR_S, min_margin: float = MIN_MARGIN) -> Callable[[int, int], str | None]:
    """(slot, frame) -> "R", "L" or None, from the nearest clear shirt-colour sample of that slot in the same shot."""
    lab = np.asarray(samples["lab"], dtype=float)
    centres = np.array([answer["left_colour"], answer["right_colour"]], dtype=float)
    d = np.linalg.norm(lab[:, None, :] - centres[None], axis=2) if len(lab) else np.zeros((0, 2))
    is_left = d[:, 0] < d[:, 1] if len(lab) else np.zeros(0, bool)
    near, far = (d.min(axis=1), d.max(axis=1)) if len(lab) else (np.zeros(0), np.zeros(0))
    clear = (far - near) / np.maximum(near + far, 1e-9) >= min_margin
    t = np.asarray(raw2["t"], dtype=float)
    shot = np.cumsum(np.asarray(raw2.get("cut", np.zeros(len(t), bool)), dtype=bool))
    s_t, s_slot, s_frame = (np.asarray(samples[k]) for k in ("t", "slot", "frame"))

    def who(slot: int, frame: int) -> str | None:
        m = (s_slot == slot) & clear & (shot[np.clip(s_frame, 0, len(t) - 1)] == shot[frame]) \
            & (np.abs(s_t - t[frame]) <= near_s)
        if not m.any():
            return None
        k = np.flatnonzero(m)[int(np.argmin(np.abs(s_t[m] - t[frame])))]
        return "L" if is_left[k] else "R"

    return who
