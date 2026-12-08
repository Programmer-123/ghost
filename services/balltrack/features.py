"""Candidate ball spots in a window of grey frames, and the small features the learned detector sees. Owner: aryan.

Pure functions on arrays. For one window (the frames either side of the wall sound, as wall_point.py reads):

1. Background: each pixel's 90th percentile over the window, the wall as it looks when neither the ball nor the
   player is on that pixel. A median fails when the ball lingers: seen from behind, its image near the wall moves
   only a pixel or two a frame, so it can sit on a pixel for half the window. Each frame's brightness is matched
   to the background (its median ratio), then darkness D = background - frame. The percentile's small upward
   bias is the same everywhere, and the DoG below removes a constant.
2. Spots: the difference of Gaussians of D at the ball's size, G(s1) * D - G(s2) * D with s1 = d / 2.8 (d the
   ball's diameter in pixels) and s2 = 2 s1, which answers most to a dark blob the size of a ball and little
   inside a big dark region such as the player. Its local maxima above 3 noise sds (at least 2 grey levels) are
   the spots, at most MAX_SPOTS a frame, strongest first.
3. Features of a spot (one row each): how strong and how ball-like it is (the DoG and smoothed darkness, in grey
   levels and in noise sds; the darkness on a ring at 1.5 balls; the share of a 4-ball box that is dark too; the
   blob's area and elongation; how far it is from a dark region far bigger than a ball, the player or the
   racket), what the background is like there (brightness, edge strength), what the frames
   before and after show at the same place (frame differences, and the strongest spot nearby, also 2 and 4
   frames away, within reach of a moving ball), and a 7 x 7 patch
   of smoothed darkness divided by its peak (the blob's shape).
4. Position: the DoG-weighted centre of the pixels above half the spot's peak that are joined to it, within one
   ball of the spot. On a blurred ball that is where it was halfway through the exposure.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from balltrack.core import BalltrackError

MAX_SPOTS = 30
BG_PERCENTILE = 90.0  # the background is each pixel's 90th percentile over the window (see step 1)
SPOT_SIGMAS = 3.0
SPOT_MIN = 2.0
PATCH = 7  # the shape patch's side, pixels
REFINE_BALLS = 1.0  # the position is worked out within this many balls of the spot
SUPPORT = (-4, -2, 2, 4)  # frame offsets whose strongest nearby spot is a feature
N_SCALAR = 21 + len(SUPPORT)
BIG_DISCS, BIG_LEN = 12.0, 6.0  # as wall_point.py AREA_MAX and MAX_LEN_BALLS: bigger is the player or racket
N_FEATURES = N_SCALAR + PATCH * PATCH


@dataclass
class Window:
    """One window's maps, worked out once."""

    frames: np.ndarray  # n x h x w float32
    bg: np.ndarray
    dark: np.ndarray  # n x h x w: background minus frame, brightness matched
    smooth: np.ndarray  # dark smoothed to the ball's size
    dog: np.ndarray
    sd_smooth: np.ndarray  # n: robust noise sd of smooth
    sd_dog: np.ndarray
    bg_edge: np.ndarray
    big_dist: np.ndarray  # n x h x w: pixels to the nearest big dark region (player, racket), capped
    ball_px: float


@dataclass
class Spots:
    """Every spot of a window: frame index, integer position, refined position and features."""

    k: np.ndarray  # spot's frame
    ij: np.ndarray  # m x 2 integer (row, column)
    xy: np.ndarray  # m x 2 refined (x, y) in pixels
    X: np.ndarray  # m x N_FEATURES


def _mad_sd(a: np.ndarray) -> float:
    v = a.ravel()[::5]
    return float(1.4826 * np.median(np.abs(v - np.median(v)))) if v.size else 0.0


def prepare(frames: np.ndarray, ball_px: float) -> Window:
    """The window's background, darkness and DoG maps. frames: n x h x w grey (uint8 or float)."""
    import cv2

    if frames.ndim != 3 or frames.shape[0] < 3:
        raise BalltrackError("a window needs at least 3 grey frames (n x height x width)")
    if not (math.isfinite(ball_px) and 1.0 <= ball_px <= 80.0):
        raise BalltrackError(f"the ball's size must be 1 to 80 pixels across, not {ball_px}")
    f = frames.astype(np.float32)
    bg = np.percentile(f, BG_PERCENTILE, axis=0).astype(np.float32)
    safe = np.maximum(bg, 4.0)
    gain = np.median((f / safe).reshape(f.shape[0], -1)[:, ::3], axis=1)
    gain = np.where(np.isfinite(gain) & (gain > 0), gain, 1.0).astype(np.float32)
    dark = bg[None] - f / gain[:, None, None]
    s0 = max(0.8, ball_px / 4.0)
    s1 = max(0.8, ball_px / 2.8)
    smooth = np.stack([cv2.GaussianBlur(d, (0, 0), s0) for d in dark])
    dog = np.stack([cv2.GaussianBlur(d, (0, 0), s1) - cv2.GaussianBlur(d, (0, 0), 2 * s1) for d in dark])
    sd_s = np.array([max(0.3, _mad_sd(m)) for m in smooth], np.float32)
    sd_d = np.array([max(0.3, _mad_sd(m)) for m in dog], np.float32)
    gx = cv2.Sobel(bg, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(bg, cv2.CV_32F, 0, 1, ksize=3)
    edge = cv2.GaussianBlur(np.hypot(gx, gy), (0, 0), 1.0)
    return Window(f, bg, dark, smooth, dog, sd_s, sd_d, edge, big_regions(smooth, sd_s, ball_px), float(ball_px))


def big_regions(smooth: np.ndarray, sd: np.ndarray, ball_px: float) -> np.ndarray:
    """Per frame, each pixel's distance to the nearest dark region far bigger than a ball (more than BIG_DISCS
    balls' discs, or longer than BIG_LEN balls), capped at 10 balls: the player and the racket."""
    import cv2

    cap = 10.0 * ball_px
    a_big = BIG_DISCS * math.pi * ball_px ** 2 / 4
    out = np.full(smooth.shape, cap, np.float32)
    for k, m in enumerate(smooth):
        hot = (m > max(5.0 * float(sd[k]), 10.0)).astype(np.uint8)
        n, lab, stats, _ = cv2.connectedComponentsWithStats(hot, connectivity=8)
        big = np.zeros_like(hot)
        for c in range(1, n):
            if stats[c, cv2.CC_STAT_AREA] > a_big or max(stats[c, 2], stats[c, 3]) > BIG_LEN * ball_px:
                big[lab == c] = 1
        if big.any():
            out[k] = np.minimum(cv2.distanceTransform(1 - big, cv2.DIST_L2, 3), cap)
    return out


def _peaks(dog: np.ndarray, sd: float, ball_px: float) -> np.ndarray:
    import cv2

    r = max(1, int(round(ball_px / 2)))
    mx = cv2.dilate(dog, np.ones((2 * r + 1, 2 * r + 1), np.uint8))
    thr = max(SPOT_SIGMAS * sd, SPOT_MIN)
    hot = (dog >= mx) & (dog > thr)
    hot[:2, :] = hot[-2:, :] = False
    hot[:, :2] = hot[:, -2:] = False
    ii, jj = np.nonzero(hot)
    if ii.size == 0:
        return np.zeros((0, 2), int)
    order = np.argsort(-dog[ii, jj])[:MAX_SPOTS]
    return np.column_stack([ii[order], jj[order]])


def _box(a: np.ndarray, i: int, j: int, r: int) -> np.ndarray:
    return a[max(0, i - r):i + r + 1, max(0, j - r):j + r + 1]


def refine(m: np.ndarray, i: int, j: int, ball_px: float) -> tuple[float, float, float, float]:
    """(x, y, area, elongation) of the blob at (row i, column j) of a map m (the DoG): the weighted centre of the
    pixels above half the peak that are joined to the peak, within REFINE_BALLS balls of it. Joined pixels only, so
    a ball beside the player or a line is not pulled towards it."""
    import cv2

    r = max(2, int(math.ceil(REFINE_BALLS * ball_px)))
    y0, x0 = max(0, i - r), max(0, j - r)
    sub = m[y0:i + r + 1, x0:j + r + 1]
    peak = float(m[i, j])
    if peak <= 0:
        return float(j), float(i), 0.0, 1.0
    hot = (sub > 0.5 * peak).astype(np.uint8)
    _, lab = cv2.connectedComponents(hot, connectivity=8)
    w = np.where(lab == lab[i - y0, j - x0], sub - 0.5 * peak, 0.0)
    tot = float(w.sum())
    if tot <= 0:
        return float(j), float(i), 0.0, 1.0
    yy, xx = np.mgrid[y0:y0 + sub.shape[0], x0:x0 + sub.shape[1]]
    cx, cy = float((w * xx).sum() / tot), float((w * yy).sum() / tot)
    dx, dy = xx - cx, yy - cy
    cxx, cyy, cxy = float((w * dx * dx).sum() / tot), float((w * dy * dy).sum() / tot), float((w * dx * dy).sum() / tot)
    tr, det = cxx + cyy, cxx * cyy - cxy * cxy
    disc = math.sqrt(max(0.0, tr * tr / 4 - det))
    l1, l2 = tr / 2 + disc, max(1e-6, tr / 2 - disc)
    return cx, cy, float((w > 0).sum()), float(math.sqrt(l1 / l2))


_ANGLES = np.linspace(0, 2 * np.pi, 12, endpoint=False)  # the ring's 12 sample directions


def spot_features(win: Window, k: int, i: int, j: int,
                  pad: np.ndarray | None = None) -> tuple[np.ndarray, tuple[float, float]]:
    """One spot's feature row and refined (x, y). pad: frame k of the smoothed map, edge-padded by PATCH // 2
    (find_spots pads each frame once instead of once a spot; the values are the same)."""
    n, h, w = win.frames.shape
    b = win.ball_px
    sm, dg = win.smooth[k], win.dog[k]
    peak_s, peak_d = float(sm[i, j]), float(dg[i, j])
    x, y, area, elong = refine(dg, i, j, b)
    ring_r = 1.5 * b
    ri = np.clip(np.round(i + ring_r * np.sin(_ANGLES)).astype(int), 0, h - 1)
    rj = np.clip(np.round(j + ring_r * np.cos(_ANGLES)).astype(int), 0, w - 1)
    ring = float(sm[ri, rj].mean())
    big = _box(sm, i, j, int(math.ceil(2 * b)))
    extent = float((big > 0.5 * peak_s).mean()) if peak_s > 0 else 0.0
    reach = int(math.ceil(3 * b + 4))
    raw = float(_box(win.dark[k], i, j, 1).mean())
    feats = [peak_d, peak_d / win.sd_dog[k], peak_s, peak_s / win.sd_smooth[k], raw,
             ring / peak_s if peak_s > 0 else 0.0, extent, area / (math.pi * b * b / 4), elong,
             float(win.bg[i, j]), float(win.bg_edge[i, j]), b, float(win.big_dist[k][i, j]) / b]
    for kk in (k - 1, k + 1):
        if 0 <= kk < n:
            same = float(win.smooth[kk][i, j]) / peak_s if peak_s > 0 else 0.0
            near = float(_box(win.dog[kk], i, j, reach).max()) / peak_d if peak_d > 0 else 0.0
            diff = float(win.frames[kk][i, j] - win.frames[k][i, j])
            feats += [same, near, diff]
        else:
            feats += [np.nan, np.nan, np.nan]
    feats += [float(np.percentile(big, 90)) / peak_s if peak_s > 0 else 0.0, float(win.sd_smooth[k])]
    for o in SUPPORT:  # a ball is there in the frames around too, not far away; a short-lived spot is not
        kk = k + o
        if 0 <= kk < n and peak_d > 0:
            feats.append(float(_box(win.dog[kk], i, j, int(math.ceil(3 + 0.8 * b * abs(o)))).max()) / peak_d)
        else:
            feats.append(np.nan)
    if pad is None:
        pad = np.pad(sm, PATCH // 2, mode="edge")
    patch = pad[i:i + PATCH, j:j + PATCH] / (peak_s if peak_s > 0 else 1.0)
    row = np.concatenate([np.asarray(feats, np.float32), patch.ravel().astype(np.float32)])
    if row.size != N_FEATURES:  # pragma: no cover - a coding error, not an input error
        raise BalltrackError(f"feature row has {row.size} values, expected {N_FEATURES}")
    return row, (x, y)


def find_spots(win: Window) -> Spots:
    """Every spot of every frame of the window, with its features."""
    ks, ijs, xys, rows = [], [], [], []
    for k in range(win.frames.shape[0]):
        peaks = _peaks(win.dog[k], float(win.sd_dog[k]), win.ball_px)
        pad = np.pad(win.smooth[k], PATCH // 2, mode="edge") if len(peaks) else None
        for i, j in peaks:
            row, xy = spot_features(win, k, int(i), int(j), pad)
            ks.append(k)
            ijs.append((int(i), int(j)))
            xys.append(xy)
            rows.append(row)
    if not rows:
        return Spots(np.zeros(0, int), np.zeros((0, 2), int), np.zeros((0, 2)), np.zeros((0, N_FEATURES), np.float32))
    return Spots(np.asarray(ks, int), np.asarray(ijs, int), np.asarray(xys, float), np.stack(rows))


__all__ = ["MAX_SPOTS", "N_FEATURES", "PATCH", "Spots", "Window", "find_spots", "prepare", "refine",
           "spot_features"]
