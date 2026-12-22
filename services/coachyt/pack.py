"""Skeleton files to one compact array: same frame rate, same size, facing the same way. Owner: aryan.

For each clip: 15 frames a second for at most 10 seconds, 21 joints, in torso lengths, y up, x to the player's left,
z the way the hips face. YouTube clips cut between shots, so a clip is split into pieces wherever the body jumps or
goes missing, and each piece is turned to face forward by itself. Frames with no usable pose are masked, not filled.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from coachyt import files

JOINTS = (0, 7, 8, 11, 12, 13, 14, 15, 16, 19, 20, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32)
AT = {j: k for k, j in enumerate(JOINTS)}
MIRROR = np.array([AT[j if j == 0 else (j + 1 if j % 2 else j - 1)] for j in JOINTS])  # left joints are odd numbers
FPS, FRAMES = 15.0, 150
MAX_GAP_S, JUMP_TORSO, MIN_PIECE, MIN_FRAMES = 0.4, 0.25, 6, 24


def _pieces(p: np.ndarray, t: np.ndarray, torso: float) -> list[tuple[int, int]]:
    """Index ranges [a, b) of valid frames with no jump and no long gap inside.

    At a cut the whole body jumps, so the middle joint is what counts. In a fast swing only the arms move that far.
    """
    step = np.median(np.linalg.norm(np.diff(p, axis=0), axis=2), 1) / torso
    cut = np.flatnonzero((step > JUMP_TORSO) | (np.diff(t) > MAX_GAP_S)) + 1
    edges = [0, *cut.tolist(), len(p)]
    return [(a, b) for a, b in zip(edges, edges[1:]) if b - a >= MIN_PIECE]


def facing(p: np.ndarray) -> float:
    """Which way a piece faces before it is turned, in radians: 0 towards the camera, a quarter turn is side on."""
    d = np.median(p[:, AT[23]] - p[:, AT[24]], axis=0)
    return float(np.arctan2(d[2], d[0]))


def face_forward(p: np.ndarray) -> np.ndarray:
    """Turn a piece about the vertical so the typical right-to-left hip line points along +x."""
    d = np.median(p[:, AT[23]] - p[:, AT[24]], axis=0)
    n = float(np.hypot(d[0], d[2]))
    if n < 1e-6:
        return p
    c, s = d[0] / n, d[2] / n
    return p @ np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]])


def pack_clip(pose: dict, look: dict | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(FRAMES, 21, 3) positions and a (FRAMES,) mask. An all-false mask means the clip holds too little movement.

    look: a dict to be filled with how the camera saw it, on the same frames: `facing` (radians), `flat` (FRAMES, 21,
    2) places in the picture in picture heights, and `seen` (FRAMES, 21), how sure the pose model was of each joint.
    """
    out, mask = np.zeros((FRAMES, len(JOINTS), 3), np.float32), np.zeros(FRAMES, bool)
    w = pose["world"][:, JOINTS].astype(float) * np.array([1.0, -1.0, -1.0])  # y up, z towards the camera
    ok = np.isfinite(w).all((1, 2)) & np.isfinite(pose["t"])
    if ok.sum() < MIN_FRAMES // 2:
        return out, mask
    p, t = w[ok], np.asarray(pose["t"], float)[ok]
    order = np.argsort(t, kind="stable")
    p, t = p[order], t[order]
    if look is not None:
        side = pose["img"][:, JOINTS, :2].astype(float)[ok][order] * np.array([pose["size"][0] / pose["size"][1], 1.0])
        extra = np.nan_to_num(np.c_[side.reshape(len(t), -1), pose["vis"][:, JOINTS].astype(float)[ok][order]])
        n = len(JOINTS)
        look |= {"facing": np.zeros(FRAMES, np.float32), "flat": np.zeros((FRAMES, n, 2), np.float32),
                 "seen": np.zeros((FRAMES, n), np.float32)}
    up = p[:, [AT[11], AT[12]]].mean(1) - p[:, [AT[23], AT[24]]].mean(1)
    torso = float(np.median(np.linalg.norm(up, axis=1)))
    if not 0.1 < torso < 1.5:
        return out, mask
    grid = float(pose["t"][0]) + np.arange(FRAMES) / FPS
    for a, b in _pieces(p, t, torso):
        q = face_forward(p[a:b]) / torso
        inside = np.flatnonzero((grid >= t[a] - 1e-6) & (grid <= t[b - 1] + 1e-6) & ~mask)
        if len(inside) < 2:
            continue
        flat = q.reshape(b - a, -1)
        out[inside] = np.stack([np.interp(grid[inside], t[a:b], flat[:, k]) for k in range(flat.shape[1])],
                               1).reshape(len(inside), len(JOINTS), 3)
        mask[inside] = True
        if look is not None:
            on = np.stack([np.interp(grid[inside], t[a:b], extra[a:b, k]) for k in range(extra.shape[1])], 1)
            look["facing"][inside] = facing(p[a:b])
            look["flat"][inside] = on[:, :2 * n].reshape(-1, n, 2)
            look["seen"][inside] = on[:, 2 * n:]
    if mask.sum() < MIN_FRAMES:
        mask[:] = False
        out[:] = 0
    return np.clip(out, -4, 4), mask


def velocity(x: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Per-second change, zero wherever a frame or the one before it is masked or the body jumped (a cut)."""
    v = np.zeros_like(x)
    v[..., 1:, :, :] = (x[..., 1:, :, :] - x[..., :-1, :, :]) * FPS
    ok = np.zeros(mask.shape, bool)
    ok[..., 1:] = mask[..., 1:] & mask[..., :-1]
    ok &= np.median(np.linalg.norm(v, axis=-1), -1) <= JUMP_TORSO * FPS
    return v * ok[..., None, None]


def pack(root: Path, names: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Pack many clips. Positions are kept as half floats (about 19 KB a clip)."""
    x, m = np.zeros((len(names), FRAMES, len(JOINTS), 3), np.float16), np.zeros((len(names), FRAMES), bool)
    for i, name in enumerate(names):
        pose = files.load_pose(root / name)
        if pose is not None:
            x[i], m[i] = pack_clip(pose)
    return x, m
