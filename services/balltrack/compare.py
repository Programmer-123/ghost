"""The same MOCK frames through wall_point.py's own detector, and both detectors through its own turn fit. Owner: aryan.

A REPORT, not a verdict on wall_point.py: it was tuned on real footage, so MOCK frames may favour or disfavour
either detector. Nothing here re-writes wall_point.py's code; it calls it:

- wall_point.candidates: its background, darkness and blob rules on the crop (the whole crop is the wall mask);
- wall_point.link: candidates joined frame to frame, with measure_clip's own step limit;
- wall_point.best_turn: the two-sided turn fit, called as measure_clip's pass 2 calls it, around the wall
  sound's moment with the sound as a one-frame prior. A clip has one hit, so by wall_point.py's own rule (it
  needs MIN_CLEAR = 3 clear turns) the clip's video-minus-sound offset is 0.

Not called: measure_clip's last checks on a found point (the far-turn refusal, and to_metres' off-the-wall and
MAX_UNC_M refusals), which need a session's wall mapping. The found pixel is mapped to the wall by the synthetic
camera itself (exact), so the wall mapping's own error is not in the impact error.

For the learned detector, each frame's find (confidence at least FIND_MIN) becomes one candidate, with its
confidence in the place of darkness, and goes through the same link and turn fit.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from balltrack.core import FPS
from balltrack.detector import Frames
from balltrack.render import VISIBLE, Clip
from measure.wall_point import (BALL_M, FIT_FRAMES, IMAGE_SPEED_MPS, MAX_GAP_FRAMES, MIN_SIDE, TIME_PRIOR_FRAMES,
                                Cand, best_turn, candidates, link)


@dataclass
class WallPointFrames:
    """wall_point.py's detector on one window: each frame's darkest candidate (its own ranking), or NaN."""

    xy: np.ndarray  # n x 2
    any: np.ndarray  # n bool: at least one candidate in the frame
    cands: list[list[Cand]]
    noise_grey: float | None


@dataclass
class Impact:
    """One clip's impact point through the turn fit, or why not."""

    ok: bool
    why: str
    px: np.ndarray | None  # the turn's point p0, crop pixels
    error_cm: float  # on the plane of ball centres; inf when no point


def wall_point_frames(clip: Clip) -> WallPointFrames:
    mask = np.ones(clip.frames.shape[1:], bool)
    cands, info = candidates(clip.frames, clip.times, mask, clip.ball_px)
    n = clip.frames.shape[0]
    xy = np.full((n, 2), np.nan)
    for k, cs in enumerate(cands):
        if cs:  # candidates() sorts each frame's list darkest first
            xy[k] = (cs[0].x, cs[0].y)
    return WallPointFrames(xy=xy, any=np.array([bool(c) for c in cands]), cands=cands, noise_grey=info["noise_grey"])


def learned_cands(clip: Clip, fr: Frames) -> list[list[Cand]]:
    out: list[list[Cand]] = []
    for k in range(clip.frames.shape[0]):
        if fr.found[k]:
            out.append([Cand(k, float(clip.times[k]), float(fr.xy[k, 0]), float(fr.xy[k, 1]), float(fr.conf[k]))])
        else:
            out.append([])
    return out


def impact(clip: Clip, cands: list[list[Cand]]) -> Impact:
    """The turn fit on one clip's candidates, as measure_clip's pass 2, and the error of its point."""
    dt = 1.0 / FPS
    max_step = IMAGE_SPEED_MPS * clip.ball_px / BALL_M * dt
    tracks = link(cands, clip.ball_px, max_step)
    turn, why = best_turn(tracks, clip.t_sound, dt, MAX_GAP_FRAMES, clip.ball_px,
                          prior_s=TIME_PRIOR_FRAMES * dt, prior_centre=clip.t_sound)
    if turn is None:
        return Impact(False, why, None, math.inf)
    p = np.asarray(turn.p0, float)
    if not np.all(np.isfinite(p)):
        return Impact(False, "turn point not finite", None, math.inf)
    wall = clip.camera.to_plane(p)[0]
    return Impact(True, "", p, 100.0 * float(np.hypot(*(wall - clip.impact_m))))


def turn_in_view(clip: Clip) -> bool:
    """From the truth only, never from a detector: the ball is in view (VISIBLE) on at least MIN_SIDE frames on
    each side of the impact within FIT_FRAMES frames of it, as many as wall_point.py's turn fit needs. Where the
    player hides the ball at the impact no detector can see the turn."""
    if not clip.has_ball:
        return False
    k = clip.times * FPS  # frames from the impact (at time 0)
    seen = clip.state == VISIBLE
    before = int((seen & (k < 0) & (k >= -FIT_FRAMES)).sum())
    after = int((seen & (k >= 0) & (k <= FIT_FRAMES)).sum())
    return before >= MIN_SIDE and after >= MIN_SIDE


def median_with_failures(errors: list[float]) -> float:
    """The median error, a failure counting as an infinite error (so it can never help the median)."""
    if not errors:
        return math.inf
    return float(np.median(np.asarray(errors, float)))


__all__ = ["Impact", "WallPointFrames", "impact", "learned_cands", "median_with_failures", "turn_in_view",
           "wall_point_frames"]
