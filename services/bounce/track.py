"""Ball candidates after the front wall, and tracks that survive the bounce's kink. Owner: aryan.

Candidates are measure.wall_point's own (imported, unchanged): the per-pixel median of the window's frames is the
empty court, each frame's brightness is matched to it row by row (mains flicker, rolling-shutter bands), and a
ball is a blob darker than the background of a ball's size, away from anything bigger (the player, the racket).
The detector gets the clip's own frame-rate settings (wall_point.rates(fps): at 60 and 120 fps a longer streak
still counts as a ball, the background stride shrinks, the long-streak rules apply). Before review it ran with
wall_point's 240 fps settings at every rate; the change is post hoc and validated on fresh seeds (BOUNCE.md).
Here the region is the court's lower box (floor, front and side walls up to ROI_TOP_M) as the floor map sees it,
and the ball's size is the floor map's at the middle of the floor in view. A lens in the front court that faces back
(the box count's spot, added for boxcount: every camera bounce saw before faces the front wall, and for those both
functions are unchanged) sees the part of the box from just past it to the back wall.

Tracks link candidates frame to frame by a constant-velocity guess, as wall_point does, but with a gate that grows
with the ball's speed (KINK_SLACK): at a bounce the vertical speed flips within one frame. Pieces that still
break at the kink are joined when one starts within MAX_MISS + 1 frames of where the other ends.

A glossy floor mirrors the ball: the reflection meets the ball at the bounce and then carries on the ball's old
image path, so a constant-velocity guess prefers it to the ball's new path. It is many times fainter than the
ball, so inside the gate a candidate at least DARK_KEEP as dark as the track's recent points wins over a fainter
one, however near (found on aryan's 11 Dec clip, where the tracks followed reflections; see BOUNCE.md).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from bounce.camera import Camera
from measure.wall_point import Cand, candidates, rates

BALL_M = 0.040
ROI_TOP_M = 2.6  # the ball after the front wall stays below this on a drive (it struck the wall below ~2.5 m)
GATE_BALLS = 2.0
KINK_SLACK = 0.8  # the gate grows by this share of the ball's image speed per frame
MAX_MISS = 2
IMAGE_SPEED_MPS = 30.0  # the first step: the ball's image moves at most this fast across the floor's scale
MIN_POINTS = 6
DARK_KEEP = 0.25  # a candidate under this share of the track's recent darkness is a reflection or a ghost
CHUNK = 96  # frames per background (0.4 s at 240 fps; a whole 60 fps window is one chunk)


def faces_back(cam: Camera) -> bool:
    """A lens in the front court turned to look back at the floor (the box count's spot, boxplace.py)."""
    return float(cam.R[2][2]) > 0.0


def court_mask(cam: Camera) -> tuple[tuple[int, int, int, int], np.ndarray]:
    """((x0, y0, x1, y1) crop, mask) of the court's lower box: x 0..6.4, y 0..ROI_TOP_M, z 0..just before the lens
    (for a lens that faces back: from just past the lens to the back wall)."""
    import cv2

    if faces_back(cam):
        zs = np.linspace(min(9.75, float(cam.C[2]) + 0.6), 9.75, 12)
    else:
        zs = np.linspace(0.0, min(9.75, float(cam.C[2]) - 0.6), 12)
    xs, ys = (0.0, 6.4), (0.0, ROI_TOP_M)
    pts = np.array([[x, y, z] for x in xs for y in ys for z in zs])
    ok = cam.depth(pts) > 0.3
    uv = cam.project(pts[ok])
    uv = np.clip(uv, -1e5, 1e5)
    if len(uv) < 3:
        raise ValueError("the court is not in front of the camera: check the floor map")
    hull = cv2.convexHull(np.round(uv).astype(np.int64).reshape(-1, 1, 2).astype(np.int32))
    full = np.zeros((cam.height, cam.width), np.uint8)
    cv2.fillPoly(full, [hull], 1)
    ys_, xs_ = np.nonzero(full)
    if xs_.size == 0:
        raise ValueError("the court's lower box is outside the frame: check the floor map")
    x0, x1, y0, y1 = int(xs_.min()), int(xs_.max()) + 1, int(ys_.min()), int(ys_.max()) + 1
    return (x0, y0, x1, y1), full[y0:y1, x0:x1].astype(bool)


def ball_px_for(cam: Camera) -> float:
    """The ball's diameter in pixels at the middle of the floor in view (bottom row to the front wall, or to the back
    wall for a lens that faces back)."""
    lo = cam.on_plane(np.array([[cam.cx, cam.height - 1.0]]), 0.0)[0]
    if faces_back(cam):  # bottom row to the back wall
        z_near = float(lo[2]) if np.all(np.isfinite(lo)) else float(cam.C[2]) + 2.0
        z = 0.5 * (max(z_near, float(cam.C[2]) + 1.0) + 9.75)
    else:
        z_near = float(lo[2]) if np.all(np.isfinite(lo)) else float(cam.C[2]) - 2.0
        z = 0.5 * (min(z_near, float(cam.C[2]) - 1.0) + 0.0)
    d = float(cam.depth(np.array([[3.2, 0.3, z]]))[0])
    return max(3.0, cam.f * BALL_M / max(d, 0.5))


def find_candidates(frames: np.ndarray, times: np.ndarray, cam: Camera,
                    fps: float | None = None) -> tuple[list[list[Cand]], dict[str, Any]]:
    """Candidates in each of the window's grey frames (n x h x w, full size). Long windows (240 fps) go through
    wall_point's detector in chunks of CHUNK frames, each with its own background, so memory stays small. fps: the
    clip's rate, for the detector's rate-aware settings (None: wall_point's 240 fps reference)."""
    from dataclasses import replace

    (x0, y0, x1, y1), mask = court_mask(cam)
    ball_px = ball_px_for(cam)
    rt = rates(fps)
    out: list[list[Cand]] = []
    noise: list[float] = []
    n = frames.shape[0]
    n_chunks = max(1, int(math.ceil(n / CHUNK)))
    edges = np.linspace(0, n, n_chunks + 1).round().astype(int)
    for a, b in zip(edges[:-1], edges[1:]):
        crop = frames[a:b, y0:y1, x0:x1]
        cands, info = candidates(crop, times[a:b], mask, ball_px, (x0, y0), rt=rt)
        out += [[replace(c, k=c.k + int(a)) for c in cs] for cs in cands]
        if info.get("noise_grey") is not None:
            noise.append(float(info["noise_grey"]))
    return out, {"ball_px": round(ball_px, 2), "noise_grey": round(float(np.median(noise)), 2) if noise else None}


def link(cands: list[list[Cand]], ball_px: float, max_step_px: float) -> list[list[Cand]]:
    """Tracks through the per-frame candidates (module doc)."""
    active: list[list[Cand]] = []
    done: list[list[Cand]] = []
    gate0 = GATE_BALLS * ball_px
    for k, cs in enumerate(cands):
        used: set[int] = set()
        for tr in sorted(active, key=len, reverse=True):
            last = tr[-1]
            gap = k - last.k
            if len(tr) >= 2:
                prev = tr[-2]
                vx, vy = (last.x - prev.x) / (last.k - prev.k), (last.y - prev.y) / (last.k - prev.k)
                px, py = last.x + vx * gap, last.y + vy * gap
                gate = gate0 + KINK_SLACK * math.hypot(vx, vy) * gap
            else:
                px, py, gate = last.x, last.y, max_step_px * gap + gate0
            ref = DARK_KEEP * _dark(tr)
            best, best_key = None, (True, gate)
            for j, c in enumerate(cs):
                d = math.hypot(c.x - px, c.y - py)
                key = (c.dark < ref, d)  # a ball-dark candidate first, then the nearest
                if j not in used and d <= gate and key <= best_key:
                    best, best_key = j, key
            if best is not None:
                used.add(best)
                tr.append(cs[best])
        for j, c in enumerate(cs):
            if j not in used:
                active.append([c])
        still = []
        for tr in active:
            (done if k - tr[-1].k > MAX_MISS else still).append(tr)
        active = still
    pieces = [t for t in done + active if len(t) >= 2]
    return [t for t in join(pieces, ball_px) if len(t) >= MIN_POINTS]


def join(pieces: list[list[Cand]], ball_px: float) -> list[list[Cand]]:
    """Join a piece to another that starts just after it ends, near where it was heading."""
    pieces = sorted(pieces, key=lambda p: p[0].k)
    out: list[list[Cand]] = []
    used = [False] * len(pieces)
    for i, p in enumerate(pieces):
        if used[i]:
            continue
        cur = list(p)
        used[i] = True
        while True:
            last = cur[-1]
            v = _vel(cur)
            ref = DARK_KEEP * _dark(cur)
            best, best_key = None, (True, math.inf)
            for j, q in enumerate(pieces):
                if used[j]:
                    continue
                gap = q[0].k - last.k
                if not 1 <= gap <= MAX_MISS + 1:
                    continue
                px, py = last.x + v[0] * gap, last.y + v[1] * gap
                d = math.hypot(q[0].x - px, q[0].y - py)
                key = (_dark(q) < ref, d)
                if d <= GATE_BALLS * ball_px + 1.2 * math.hypot(*v) * gap and key < best_key:
                    best, best_key = j, key
            if best is None:
                break
            used[best] = True
            cur += pieces[best]
        out.append(cur)
    return out


def _dark(tr: list[Cand]) -> float:
    """The track's recent darkness: the median over its last five points."""
    return float(np.median([c.dark for c in tr[-5:]]))


def _vel(tr: list[Cand]) -> tuple[float, float]:
    if len(tr) < 2:
        return 0.0, 0.0
    a, b = tr[-2], tr[-1]
    return (b.x - a.x) / (b.k - a.k), (b.y - a.y) / (b.k - a.k)
