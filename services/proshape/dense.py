"""Fit a smooth curve through the real frames of a low-frame-rate skeleton.

Slowing a video down cannot add what the camera missed: slow-motion software
invents the in-between frames. The part of it that helps, a smooth path between
real frames, is done here on the skeleton instead of the pixels: a cubic spline
per joint through the real frames, sampled 240 times per second. Phase marks can
then land between real frames, which removes much of the timing error at
broadcast frame rates. sensitivity.py measures how much, on a real 120 fps swing.

Rules:
- The same step runs for every clip under DENSE_BELOW_FPS real frames per second,
  pro or player, so both sides are measured with the same ruler.
- Frame-rate bands still use the real (captured) frame rate, stored in
  meta["fps_captured"]. Nothing here makes a clip count as high frame rate.
- Gaps longer than MAX_GAP_S are never bridged; frames repeated by a re-upload
  are dropped first, so the curve only passes through frames that really differ.
"""

from __future__ import annotations

import warnings
from dataclasses import replace

import numpy as np
from scipy.interpolate import CubicSpline

from proshape.skeleton import Track

DENSE_BELOW_FPS = 100.0
DENSE_FPS = 240.0
MAX_GAP_S = 0.1
REPEAT_PX = 0.5   # image landmarks that move less than this between frames: a repeated frame


def _pieces(t: np.ndarray, ok: np.ndarray, max_gap_s: float) -> list[np.ndarray]:
    """Indices of finite samples, split wherever two neighbours are more than max_gap_s apart."""
    idx = np.flatnonzero(ok)
    if len(idx) == 0:
        return []
    breaks = np.flatnonzero(np.diff(t[idx]) > max_gap_s + 1e-9) + 1
    return [p for p in np.split(idx, breaks) if len(p) >= 2]


def spline_at(t_src: np.ndarray, values: np.ndarray, t_new: np.ndarray,
              max_gap_s: float = MAX_GAP_S) -> np.ndarray:
    """Cubic spline (linear for 2-3 points) of each column of values, NaN outside the data
    and across gaps longer than max_gap_s. values has shape (n, ...)."""
    flat = values.reshape(len(values), -1)
    out = np.full((len(t_new), flat.shape[1]), np.nan)
    for c in range(flat.shape[1]):
        y = flat[:, c]
        for piece in _pieces(t_src, np.isfinite(y), max_gap_s):
            ts, ys = t_src[piece], y[piece]
            inside = (t_new >= ts[0] - 1e-9) & (t_new <= ts[-1] + 1e-9)
            if not inside.any():
                continue
            if len(piece) >= 4:
                out[inside, c] = CubicSpline(ts, ys)(t_new[inside])
            else:
                out[inside, c] = np.interp(t_new[inside], ts, ys)
    return out.reshape((len(t_new),) + values.shape[1:])


def drop_repeats(track: Track, tol_px: float = REPEAT_PX) -> Track:
    """Remove frames whose image landmarks barely moved from the frame before (a repeated
    video frame). Needs image landmarks; otherwise the track is returned unchanged."""
    if track.img is None or len(track) < 3:
        return track
    img = np.asarray(track.img, dtype=float)[..., :2]
    if not np.isfinite(img).any():
        return track
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)   # untracked frames are all NaN
        step = np.nanmax(np.abs(np.diff(img, axis=0)), axis=(1, 2))
    keep = np.r_[True, ~(np.nan_to_num(step, nan=np.inf) < tol_px)]
    if keep.all():
        return track
    idx = np.flatnonzero(keep)
    return replace(track, t=track.t[idx], world=track.world[idx],
                   vis=None if track.vis is None else track.vis[idx], img=track.img[idx])


def densify(track: Track, fps_to: float = DENSE_FPS, max_gap_s: float = MAX_GAP_S) -> Track:
    """The same swing on a 240-per-second grid, through the real frames only."""
    if track.meta.get("dense"):
        return track
    captured = float(track.fps_real)
    src = drop_repeats(track)
    if len(src) < 2:
        raise ValueError("Need at least two real frames to fit a curve")
    t_new = np.arange(src.t[0], src.t[-1] + 1e-9, 1.0 / fps_to)
    world = spline_at(src.t, src.world, t_new, max_gap_s)
    vis = None
    if src.vis is not None:
        nearest = np.clip(np.searchsorted(src.t, t_new), 0, len(src) - 1)
        vis = np.asarray(src.vis)[nearest]
    return replace(track, t=t_new, world=world, fps_real=float(fps_to), vis=vis, img=None,
                   meta=dict(track.meta, dense=True, fps_captured=captured))


def maybe_densify(track: Track) -> Track:
    """densify() below DENSE_BELOW_FPS real frames per second, otherwise unchanged."""
    if track.meta.get("dense") or track.fps_real >= DENSE_BELOW_FPS:
        return track
    return densify(track)


def captured_fps(track: Track) -> float:
    """The real frame rate the camera captured, whether or not the track was densified."""
    return float(track.meta.get("fps_captured", track.fps_real))


def nearest_index(track: Track, t: float) -> int:
    return int(np.clip(np.argmin(np.abs(track.t - t)), 0, len(track) - 1))
