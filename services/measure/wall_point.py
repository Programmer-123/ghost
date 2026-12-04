"""Each hit's ball on the front wall, found in the video at the wall sound: wall_x_m, wall_y_m, wall_unc_m and
miss_m with src_wall_point "auto". Owner: aryan.

OFF BY DEFAULT. It is not measured on real footage yet. It runs only when session.yaml says

    wall_points: auto           # off (the default) or auto

or measure.build is given --wall-points auto (which wins over session.yaml; --wall-points off turns it off for
one build). Check it on the pilot footage first (the eval below), then turn it on.

Run from services/:

    python -m measure.wall_point --eval ../data/raw/sessions/2026-12-03-pilot     check it; changes nothing
    python -m measure.build ../data/raw/sessions/2026-12-03-pilot --wall-points auto

What each time means (the settled timing rule; nothing here changes any column's meaning):

- t_wall_s in the hit table is when the wall sound REACHED THE PHONE, on the clip's audio clock (acoustic.run's
  onset; a hand-set wall time in measure/fixes.py keeps that meaning). The ball was at the wall d3 / c earlier:
  `made = t_wall_s - wall_travel_s`, where wall_travel_s is fixes.travel_s(geo, wall point)[1], the wall
  sound's travel from the wall point to the phone (about 28.6 ms from spot A, 7 frames at 240 fps). The first
  look uses the session's target as the wall point; the travel is worked out again with the found point for the
  timing report (it moves by well under a millisecond). When measure.timing.travel_s exists it is used instead,
  with the same arguments and answer.
- t_contact_s is not used to find the ball. It is only passed, unchanged, to measure.build.ball_numbers when the
  speed is solved again with the found wall point (as fixes.py does for a clicked point).
- Frame times are measure.frames.FrameClock.t, each frame's time on the same audio clock.

How the ball is found, for one hit:

1. Frames. Every frame from WINDOW_FRAMES before the frame where the wall sound was made to WINDOW_FRAMES after,
   decoded in order from the start of the clip (grab every frame, keep only the wanted ones, as
   measure/body.py does), so a frame number never lands a frame off. One pass serves all of a clip's hits. Only
   the front wall's part of each frame is kept: the wall quad from pilot_eye.yaml's four clicked wall points for
   the clip's phone spot (measure.fixes.wall_map), from the floor to WALL_TOP_M, widened by WALL_MARGIN_M.
2. Background. The per-pixel median of those frames: the ball never stays on one pixel for long, so the median
   is the empty wall, with its marks. Each frame's brightness is matched to it row by row (the median ratio
   along each row), which takes out light flicker and the rolling shutter's flicker bands (UK mains lights
   flicker at 100 Hz; the phone films at 240).
3. Candidates. Darkness = background minus frame, smoothed to the ball's size. A candidate is a blob darker
   than K_SIGMA times the frame's noise (and MIN_DARK grey levels), of a ball's size: from 0.15 to 12 times a
   ball's disc (motion blur stretches it), no longer than 6 balls. Blobs bigger than that are the player or the
   racket, and anything within one ball of them is dropped. The ball's size comes from pilot_eye.yaml's
   ball_px_across for the spot, else 40 mm through the wall mapping at the target. Each candidate's point is its
   darkness-weighted centre, which on a blurred ball is where it was halfway through the exposure.
4. Tracks. Candidates are linked frame to frame: the next point must be within two balls of where the track's
   own speed puts it (or, for a track's second point, within IMAGE_SPEED_MPS across the wall plane). A track may
   skip MAX_MISS frames.
5. The turn. Seen from behind, the ball's image runs in to the impact point and turns back. A straight 3D path
   at a steady speed is a straight line in the image whose speed changes with depth, exactly
   x(tau) = (p0 + v tau) / (1 + w tau), tau = t - t0, so each track is fitted with that shape before the impact
   and another after it, sharing the point p0 at the impact time t0 (8 numbers, linear for a given t0). t0 is
   searched on a tenth-of-a-frame grid. The fit uses the points within FIT_FRAMES of the impact (plus the
   search range). Pass 1 searches SEARCH_FRAMES either side of the wall sound's moment with no help from the
   sound: a track whose turn pins t0 to within half a frame is a clear turn, and the median gap between the
   video's turn and the sound over a clip's clear turns (VIDEO MINUS SOUND, at least MIN_CLEAR clear turns that
   agree within a frame, at most MAX_OFFSET_FRAMES) is the clip's offset: exposure, rolling shutter and the
   phone's sound-to-picture offset together. Pass 2 fits each hit again around the sound's moment plus that
   offset, with the sound's time as a soft prior (one frame either way) on t0. A clear turn barely feels the
   prior; along a nearly straight path (a weak turn, typical from spot B) the sound decides where on the path
   the impact was. p0 is the found point. The track with the most points near the impact and the best fit
   wins; a second track as good that ends somewhere else makes the hit fail as ambiguous.
6. Metres. p0 goes through the same homography as a click (fixes.map_ball): wall_x_m from the side wall on the
   forehand side, wall_y_m above the floor, and miss_m from the session's target, exactly as for a hand click.
   wall_unc_m is the pixel error plus one frame of the ball's motion, mapped through the homography at p0:
   the fit's residual (at least PX_FLOOR px) times the largest metres-per-pixel there, plus the larger of the
   ball's image motion in one frame before and after the impact, mapped along its direction. It is generous on
   purpose: the impact could be a frame either side. It does not include the wall mapping's own error, which
   the taped cross measures (the eval prints it).

When the detector isn't confident, the columns stay empty, src_wall_point is "failed", and flags says
"wall point not found: <why>". The whys: no ball track at the wall, too few frames either side of the turn,
ball track too noisy, no turn in the ball's track near the wall sound (the two-sided path must fit TURN_F_MIN
times better, as an F ratio, than one straight path: the sound alone never places a point on a track that
doesn't turn), turn more than MAX_GAP_FRAMES frames from the wall sound (pass 1 or pass 2 saw a clear turn
further away), two ball-like tracks, found point off the front wall, found point too uncertain, frames
unreadable. A found point gets src_wall_point
"auto", the speed is solved again with it (measure.build.ball_numbers, as for a clicked point, with wall_unc_m),
and so are the launch angles (measure/launch.py), which flags says "use the taped hitting spot".

Order with hand fixes: measure.build applies fixes.jsonl first (measure/fixes.py), then this. A hit with a hand
wall click in force (src_wall_point "hand", or a click that couldn't be mapped or maps off the wall) is never
touched here, so a hand fix always wins. A hit with only a hand contact frame still gets an auto wall point.

It never runs, and says why ("wall point auto not run: <why>" in flags and in the clip's summary entry), for a
clip with no wall mapping for its phone spot. A sound-only clip and a hit with no wall sound are skipped and
counted in the clip's summary entry ("wall_points").

The eval (`--eval`) runs the detector on every hit in the session's hits.parquet that has a wall time and a
video, and compares it with:
- the hand clicks in fixes.jsonl, when there are any: the error in cm, median and 90th percentile, and how many
  are wrong (more than WRONG_M apart) or outside the auto point's own wall_unc_m;
- pilot_eye.yaml's taped cross (pilot.wall_mapping_check): how far the wall mapping itself puts the cross;
- pilot_eye.yaml's wall_frames (question 2's frames read by eye), against the frame of the video's turn.
It prints how many hits were found and failed (and why), the timing used for each clip (the wall sound's
travel time, the clip's video-minus-sound offset), and writes contact sheets of the impact frames (two frames
either side) with the found point and the track drawn, to data/processed/sessions/<name>/wall_point_eval/
(git-ignored), with eval.json beside them. It changes nothing else.

Known limits: not checked on real footage; the wall mapping's error isn't in wall_unc_m; a ball whose shadow
touches it on the wall pulls its centre towards the shadow; a ball hidden by the player at the impact (more
likely from spot B) fails; the build decodes each clip once more, up to its last hit's wall frame.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator

import numpy as np

from measure.fixes import (FIXES_FILE, HAND, WALL_MARGIN_M, WALL_TOP_M, WallMap, in_force, map_ball,
                           processed_dir_for, read_records, spot_for, wall_map)

try:  # the Mac's measure.timing (same arguments, same answer) once it lands; until then measure.fixes'
    from measure.timing import travel_s  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - which one is present depends on what has merged
    from measure.fixes import travel_s

AUTO = "auto"
MODES = ("off", AUTO)
KEY = "wall_points"  # the session.yaml key

BALL_M = 0.040  # physics/ball.py BALL_DIAMETER_M
WINDOW_FRAMES = 20  # frames read either side of the frame where the wall sound was made
SEARCH_FRAMES = 12  # pass 1 looks for the video's turn this far either side of the sound's moment
FIT_FRAMES = 6  # frames either side of the impact the path fit uses
MAX_GAP_FRAMES = 3  # pass 2 keeps the impact within this many frames of the sound's moment (plus the clip's offset)
MIN_SIDE = 3  # tracked frames needed on each side of the impact
MAX_MISS = 2  # a track may skip this many frames
CLEAR_TURN_FRAMES = 0.5  # a turn that pins t0 within this (profile half-width) is clear
TURN_F_MIN = 20.0  # the two-sided path must beat one straight path by this F ratio: the track really turns
MIN_CLEAR = 3  # clear turns a clip needs before its video-minus-sound offset is used
MAX_OFFSET_FRAMES = 6.0
TIME_PRIOR_FRAMES = 1.0  # the sound's moment as a prior on t0: one frame either way
K_SIGMA = 5.0  # a candidate is this many noise sigmas darker than the background ...
MIN_DARK = 10.0  # ... and at least this many grey levels
AREA_MIN, AREA_MAX = 0.15, 12.0  # a candidate's area, in balls' discs
MAX_LEN_BALLS = 6.0  # longer than this many balls (plus 4 px) is not a ball
MAX_COMPONENTS = 400  # a frame with more blobs than this is noise
MAX_PER_FRAME = 8  # candidates kept per frame (the darkest)
GATE_BALLS = 2.0  # a linked point may be this many balls from where the track's speed puts it
IMAGE_SPEED_MPS = 30.0  # the ball's image crosses the wall plane at most this fast (a track's first step)
PX_FLOOR = 0.5  # the smallest pixel error claimed for a ball's centre
MAX_RMS_BALLS = 0.35  # a fit with residuals above this many balls is too noisy
MAX_UNC_M = 0.15  # a found point more uncertain than this is left empty
AMBIGUOUS_BALLS = 2.0  # a second track as good ending this far from the best makes the hit ambiguous
WRONG_M = 0.10  # the eval: an auto point this far from the hand click is wrong
SHEET_HITS = 8  # hits per contact sheet
EVAL_DIR = "wall_point_eval"

ORANGE = (61, 138, 255)  # #FF8A3D in BGR: what the player did
WHITE = (255, 255, 255)


class WallPointError(ValueError):
    """A wall_points setting, or an eval input, that can't be used."""


# ---- turning it on --------------------------------------------------------------------------------------

def mode_for(raw: dict[str, Any], override: str | None = None) -> tuple[str, str]:
    """("auto" or "off", why) for a session: --wall-points wins, else session.yaml wall_points, else off."""
    if override is not None:
        mode = str(override).strip().lower()
        if mode not in MODES:
            raise WallPointError(f"--wall-points must be auto or off, not {override!r}")
        return mode, "--wall-points"
    value = raw.get(KEY)
    if value is None or value is False:
        return "off", "off unless session.yaml says wall_points: auto"
    mode = str(value).strip().lower()
    if mode not in MODES:
        raise WallPointError(f"session.yaml: wall_points must be auto or off, not {value!r}")
    return mode, "session.yaml wall_points"


# ---- the wall in the frame --------------------------------------------------------------------------------

def _apply(h: np.ndarray, pts: Any) -> np.ndarray:
    p = np.atleast_2d(np.asarray(pts, float))
    q = np.c_[p, np.ones(len(p))] @ h.T
    return q[:, :2] / q[:, 2:3]


def jacobian(h: np.ndarray, px: Any) -> np.ndarray:
    """2 x 2 metres per pixel of the homography h at pixel px (columns: d/dx, d/dy)."""
    x, y = (float(v) for v in px)
    e = 0.5
    a = _apply(h, [[x + e, y], [x - e, y], [x, y + e], [x, y - e]])
    return np.column_stack([(a[0] - a[1]) / (2 * e), (a[2] - a[3]) / (2 * e)])


@dataclass(frozen=True)
class WallView:
    """The front wall as one phone spot sees it."""

    wm: WallMap
    quad_px: np.ndarray  # 4 x 2 pixels: the wall from the floor to WALL_TOP_M, widened by WALL_MARGIN_M
    ball_px: float  # the ball's diameter in pixels at the wall
    ball_basis: str
    target_px: np.ndarray


def wall_view(wm: WallMap, geo: Any, eye: dict[str, Any]) -> WallView:
    from measure.pilot import COURT_WIDTH_M

    inv = np.linalg.inv(wm.h)
    m = WALL_MARGIN_M
    corners = [[-m, -m], [COURT_WIDTH_M + m, -m], [COURT_WIDTH_M + m, WALL_TOP_M], [-m, WALL_TOP_M]]
    quad = _apply(inv, corners)
    target_left = float(geo.target[0])
    target_px = _apply(inv, [[target_left, float(geo.target[1])]])[0]
    given = (eye.get("ball_px_across") or {}) if isinstance(eye.get("ball_px_across"), dict) else {}
    given = {str(k).strip().upper(): v for k, v in given.items()}.get(wm.spot)
    if isinstance(given, (int, float)) and not isinstance(given, bool) and 2 <= float(given) <= 80:
        return WallView(wm, quad, float(given), f"pilot_eye.yaml ball_px_across {wm.spot} (hand-checked)", target_px)
    j = jacobian(wm.h, target_px)
    px_per_m = 1.0 / math.sqrt(abs(float(np.linalg.det(j))))
    return WallView(wm, quad, max(2.0, BALL_M * px_per_m), "40 mm through the wall mapping at the target", target_px)


def _roi(view: WallView, size: tuple[int, int]) -> tuple[tuple[int, int, int, int], np.ndarray]:
    """((x0, y0, x1, y1) crop of the frame, its mask of the wall quad)."""
    import cv2

    w, h = size
    pad = int(math.ceil(2 * view.ball_px))
    q = view.quad_px
    x0, y0 = max(0, int(math.floor(q[:, 0].min())) - pad), max(0, int(math.floor(q[:, 1].min())) - pad)
    x1, y1 = min(w, int(math.ceil(q[:, 0].max())) + pad), min(h, int(math.ceil(q[:, 1].max())) + pad)
    if x1 - x0 < 8 or y1 - y0 < 8:
        raise WallPointError("the wall quad is outside the frame")
    mask = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.fillPoly(mask, [np.round(q - [x0, y0]).astype(np.int32)], 1)
    return (x0, y0, x1, y1), mask.astype(bool)


# ---- frames ------------------------------------------------------------------------------------------------

Reader = Callable[[Path, list[tuple[int, int]], int], Iterator[tuple[int, np.ndarray, np.ndarray]]]


def read_windows(clip: Path, windows: list[tuple[int, int]], n_times: int) -> Iterator[tuple[int, np.ndarray, np.ndarray]]:
    """Yield (window number, frame indices, grey frames) as each window's last frame is read. Frames are decoded in
    order from the start of the clip (grab every frame, retrieve only the wanted ones), so a frame number never
    lands a frame off. Refuses a clip whose frame count differs from its frame times by more than 1."""
    import cv2

    cap = cv2.VideoCapture(str(clip))
    auto = getattr(cv2, "CAP_PROP_ORIENTATION_AUTO", None)
    if auto is not None:  # pixels as the video plays (autorotated), as the wall clicks and the fix page use
        cap.set(auto, 1)
    try:
        if not cap.isOpened():
            raise WallPointError(f"can't read the video of {clip.name}")
        n_file = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if n_file and abs(n_file - n_times) > 1:
            raise WallPointError(f"{clip.name} has {n_file} video frames but {n_times} frame times")
        order = sorted(range(len(windows)), key=lambda k: windows[k][1])
        held: dict[int, list[tuple[int, np.ndarray]]] = {k: [] for k in order}
        want: dict[int, list[int]] = {}
        for k, (a, b) in enumerate(windows):
            for i in range(a, b + 1):
                want.setdefault(i, []).append(k)
        top = max((b for _, b in windows), default=-1)
        nxt = 0
        for i in range(top + 1):
            if not cap.grab():
                break
            if i in want:
                ok, img = cap.retrieve()
                if ok and img is not None:
                    grey = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                    for k in want[i]:
                        held[k].append((i, grey))
            while nxt < len(order) and windows[order[nxt]][1] <= i:
                k = order[nxt]
                got = held.pop(k)
                yield k, np.array([g[0] for g in got], int), (np.stack([g[1] for g in got]) if got else np.zeros((0, 1, 1), np.uint8))
                nxt += 1
        for k in order[nxt:]:  # past the end of the video
            got = held.pop(k, [])
            yield k, np.array([g[0] for g in got], int), (np.stack([g[1] for g in got]) if got else np.zeros((0, 1, 1), np.uint8))
    finally:
        cap.release()


# ---- candidates and tracks ------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Cand:
    k: int  # position in the window
    t: float  # frame time, s (audio clock)
    x: float  # full-frame pixels
    y: float
    dark: float  # peak darkness above the background, grey levels


def candidates(frames: np.ndarray, times: np.ndarray, mask: np.ndarray, ball_px: float,
               offset: tuple[int, int] = (0, 0)) -> tuple[list[list[Cand]], dict[str, Any]]:
    """Ball candidates in each frame (see the module doc, steps 2 and 3). frames: n x h x w grey, cropped to the
    mask's box; offset: the crop's top-left corner in the full frame."""
    import cv2

    f = frames.astype(np.float32)
    bg = np.median(f[::2], axis=0)  # every other frame: the ball still covers any pixel in only a few of them
    cols = mask[:, ::3]  # every third column is plenty for a row's median
    rows_ok = cols.sum(axis=1) >= 8
    safe = np.maximum(bg[:, ::3], 4.0)
    sigma = max(0.8, ball_px / 4.0)
    a_ball = math.pi * ball_px ** 2 / 4.0
    a_min, a_max = max(2.0, AREA_MIN * a_ball), AREA_MAX * a_ball + 4.0 * ball_px
    max_len = MAX_LEN_BALLS * ball_px + 4.0
    reach = int(math.ceil(ball_px))
    out: list[list[Cand]] = []
    noise: list[float] = []
    noisy = 0
    for k in range(f.shape[0]):
        ratio = np.where(cols, f[k][:, ::3] / safe, np.nan)
        with np.errstate(all="ignore"):
            gain = np.nanmedian(ratio[rows_ok], axis=1) if rows_ok.any() else np.array([])
        g = np.ones(f.shape[1], np.float32)
        if gain.size:
            g[rows_ok] = gain
            g[~np.isfinite(g) | (g <= 0)] = 1.0
            g = cv2.medianBlur(g.reshape(-1, 1).astype(np.float32), 5).ravel() if g.size >= 5 else g
        dark = bg - f[k] / g[:, None]
        dark = cv2.GaussianBlur(dark, (0, 0), sigma)
        vals = dark[mask][::7]  # a sample is plenty for the noise level
        sd = 1.4826 * float(np.median(np.abs(vals - np.median(vals)))) if vals.size else 0.0
        noise.append(sd)
        thr = max(K_SIGMA * sd, MIN_DARK)
        hot = ((dark > thr) & mask).astype(np.uint8)
        n, lab, stats, _ = cv2.connectedComponentsWithStats(hot, connectivity=8)
        if n - 1 > MAX_COMPONENTS:
            noisy += 1
            out.append([])
            continue
        big = np.zeros_like(hot)
        keep = []
        for j in range(1, n):
            x, y, w, h, area = (int(v) for v in stats[j])
            if area > a_max or max(w, h) > max_len:
                big[lab == j] = 1
            elif area >= a_min:
                keep.append(j)
        if big.any():
            big = cv2.dilate(big, np.ones((2 * reach + 1, 2 * reach + 1), np.uint8))
        found = []
        for j in keep:
            x, y, w, h, _ = (int(v) for v in stats[j])
            sub = (lab[y:y + h, x:x + w] == j)
            wts = np.where(sub, dark[y:y + h, x:x + w] - thr, 0.0)
            tot = float(wts.sum())
            if tot <= 0:
                continue
            yy, xx = np.mgrid[y:y + h, x:x + w]
            cx, cy = float((wts * xx).sum() / tot), float((wts * yy).sum() / tot)
            if big[min(int(round(cy)), big.shape[0] - 1), min(int(round(cx)), big.shape[1] - 1)]:
                continue
            found.append(Cand(k, float(times[k]), cx + offset[0], cy + offset[1], float(dark[y:y + h, x:x + w][sub].max())))
        found.sort(key=lambda c: -c.dark)
        out.append(found[:MAX_PER_FRAME])
    return out, {"noise_grey": round(float(np.median(noise)), 2) if noise else None, "noisy_frames": noisy}


def link(cands: list[list[Cand]], ball_px: float, max_step_px: float) -> list[list[Cand]]:
    """Tracks through the per-frame candidates (module doc, step 4)."""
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
                px, py, gate = last.x + vx * gap, last.y + vy * gap, gate0 + 0.5 * math.hypot(vx, vy) * gap
            else:
                px, py, gate = last.x, last.y, max_step_px * gap + gate0
            best, best_d = None, gate
            for j, c in enumerate(cs):
                d = math.hypot(c.x - px, c.y - py)
                if j not in used and d <= best_d:
                    best, best_d = j, d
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
    return [t for t in done + active if len(t) >= 2 * MIN_SIDE]


# ---- the turn ------------------------------------------------------------------------------------------------

@dataclass
class Turn:
    t0: float  # the impact time used, s (audio clock)
    p0: np.ndarray  # the impact point, full-frame pixels
    v_before: np.ndarray  # image velocity at the impact, px/s
    v_after: np.ndarray
    rms_px: float
    n_before: int
    n_after: int
    t_video: float  # the turn's time from the video alone (no prior)
    t_video_half: float  # its profile half-width, s
    clear: bool
    turn_f: float  # how much better the two-sided path fits than one straight path (F ratio)
    points: list[Cand] = field(default_factory=list)


def _fit(t: np.ndarray, xy: np.ndarray, t0: float) -> tuple[np.ndarray, float] | None:
    """The two-sided projective path through (t, xy) with its turn at t0: (8 parameters, pixel SSR)."""
    tau = t - t0
    n = len(t)
    A = np.zeros((2 * n, 8))
    b = np.zeros(2 * n)
    pre = tau < 0
    for c in range(2):
        r = slice(c, 2 * n, 2)
        A[r, c] = 1.0
        A[r, 2 + c] = np.where(pre, tau, 0.0)
        A[r, 4] = np.where(pre, -xy[:, c] * tau, 0.0)
        A[r, 5 + c] = np.where(pre, 0.0, tau)
        A[r, 7] = np.where(pre, 0.0, -xy[:, c] * tau)
        b[r] = xy[:, c]
    sol, _, rank, _ = np.linalg.lstsq(A, b, rcond=None)
    if rank < 8:
        return None
    pred = _path(sol, tau)
    if not np.all(np.isfinite(pred)):
        return None
    return sol, float(((xy - pred) ** 2).sum())


def _path(sol: np.ndarray, tau: np.ndarray) -> np.ndarray:
    tau = np.asarray(tau, float)
    pre = (tau < 0)[:, None]
    v = np.where(pre, sol[2:4], sol[5:7])
    w = np.where(pre[:, 0], sol[4], sol[7])[:, None]
    return (sol[:2] + v * tau[:, None]) / (1.0 + w * tau[:, None])


def _straight_ssr(t: np.ndarray, xy: np.ndarray) -> float:
    """Pixel SSR of one projective path through all the points (no turn)."""
    tau = t - t.mean()
    n = len(t)
    A = np.zeros((2 * n, 5))
    b = np.zeros(2 * n)
    for c in range(2):
        r = slice(c, 2 * n, 2)
        A[r, c], A[r, 2 + c], A[r, 4], b[r] = 1.0, tau, -xy[:, c] * tau, xy[:, c]
    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    pred = (sol[:2] + sol[2:4] * tau[:, None]) / (1.0 + sol[4] * tau[:, None])
    return float(((xy - pred) ** 2).sum()) if np.all(np.isfinite(pred)) else math.inf


def _velocity(sol: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Image velocity just before and just after the impact: d/dtau of (p0 + v tau) / (1 + w tau) at 0."""
    return sol[2:4] - sol[:2] * sol[4], sol[5:7] - sol[:2] * sol[7]


def fit_turn(track: list[Cand], centre: float, dt: float, search_frames: float, prior_s: float | None = None,
             prior_centre: float | None = None) -> Turn | None:
    """Fit the turn of one track near `centre` (s). search_frames: how far t0 may be from centre. prior_s: with a
    number, (t0 - prior_centre) / prior_s is added to the fit's cost (in its own noise units)."""
    reach = (search_frames + FIT_FRAMES + 0.5) * dt
    pts = [c for c in track if abs(c.t - centre) <= reach]
    if len(pts) < 2 * MIN_SIDE:
        return None
    t = np.array([c.t for c in pts])
    xy = np.array([[c.x, c.y] for c in pts])
    grid = centre + np.arange(-10 * search_frames, 10 * search_frames + 1) * dt / 10.0
    ssr = np.full(grid.size, np.inf)
    for g_i, g in enumerate(grid):
        nb, na = int((t < g).sum()), int((t >= g).sum())
        if nb < MIN_SIDE or na < MIN_SIDE:
            continue
        got = _fit(t, xy, g)
        if got is not None:
            ssr[g_i] = got[1]
    if not np.isfinite(ssr).any():
        return None
    i_free = int(np.argmin(ssr))
    dof = max(1, 2 * len(pts) - 8)
    sigma2 = max(PX_FLOOR ** 2, ssr[i_free] / dof)
    turn_f = (_straight_ssr(t, xy) - ssr[i_free]) / 3.0 / sigma2
    chi = (ssr - ssr[i_free]) / sigma2
    inside = grid[np.isfinite(chi) & (chi <= 1.0)]
    half = 0.5 * float(inside.max() - inside.min()) if inside.size else math.inf
    cost = chi.copy()
    if prior_s is not None:
        pc = centre if prior_centre is None else prior_centre
        cost = cost + ((grid - pc) / prior_s) ** 2
    i_use = int(np.argmin(cost))
    t0 = float(grid[i_use])
    sol, s = _fit(t, xy, t0)  # type: ignore[misc]
    vb, va = _velocity(sol)
    return Turn(t0=t0, p0=sol[:2].copy(), v_before=vb, v_after=va, rms_px=math.sqrt(s / dof),
                n_before=int((t < t0).sum()), n_after=int((t >= t0).sum()), t_video=float(grid[i_free]),
                t_video_half=half, clear=bool(half <= CLEAR_TURN_FRAMES * dt), turn_f=float(turn_f), points=pts)


def best_turn(tracks: list[list[Cand]], centre: float, dt: float, search_frames: float, ball_px: float,
              prior_s: float | None = None, prior_centre: float | None = None) -> tuple[Turn | None, str]:
    """The ball's turn among the tracks, or (None, why)."""
    fits = []
    for tr in tracks:
        turn = fit_turn(tr, centre, dt, search_frames, prior_s, prior_centre)
        if turn is not None:
            fits.append(turn)
    if not fits:
        return None, "no ball track at the wall" if not tracks else "too few frames either side of the turn"
    good = [f for f in fits if f.rms_px <= max(1.0, MAX_RMS_BALLS * ball_px)]
    if not good:
        return None, "ball track too noisy"
    good = [f for f in good if f.turn_f >= TURN_F_MIN]
    if not good:
        return None, "no turn in the ball's track near the wall sound"
    good.sort(key=lambda f: (-(f.n_before + f.n_after), f.rms_px))
    best = good[0]
    for other in good[1:]:
        if (other.n_before + other.n_after >= best.n_before + best.n_after - 1
                and np.hypot(*(other.p0 - best.p0)) > AMBIGUOUS_BALLS * ball_px
                and other.rms_px <= 1.5 * best.rms_px):
            return None, "two ball-like tracks"
    return best, ""


# ---- one hit, one clip ----------------------------------------------------------------------------------------

@dataclass
class Found:
    """One hit's result: a point, or why not, with the timing it used."""

    ok: bool
    why: str = ""
    turn: Turn | None = None
    wall_x_m: float | None = None
    wall_y_m: float | None = None
    wall_unc_m: float | None = None
    miss_m: float | None = None
    point: np.ndarray | None = None  # court xyz
    px_err_m: float | None = None
    motion_m: float | None = None
    t_made_s: float | None = None  # the wall sound's moment: t_wall_s minus its travel (target as the wall point)
    travel_ms: float | None = None
    travel_found_ms: float | None = None  # the travel again with the found point
    made_frame: int | None = None
    impact_frame: int | None = None  # the frame nearest the impact used
    video_frame: int | None = None  # the frame nearest the video's own turn
    gap_frames: float | None = None  # video's turn minus the sound's moment (found point's travel), frames
    clear: bool = False
    tiles: dict[int, np.ndarray] | None = None  # frame index -> crop, for the contact sheet
    tile_origin: tuple[int, int] | None = None


def to_metres(turn: Turn, view: WallView, geo: Any, dt: float) -> Found:
    m = map_ball(view.wm, turn.p0, geo)
    j = jacobian(view.wm.h, turn.p0)
    smax = float(np.linalg.svd(j, compute_uv=False)[0])
    px_err_m = smax * max(PX_FLOOR, turn.rms_px)
    motion_m = max(float(np.linalg.norm(j @ turn.v_before)), float(np.linalg.norm(j @ turn.v_after))) * dt
    unc = px_err_m + motion_m
    f = Found(ok=True, turn=turn, px_err_m=px_err_m, motion_m=motion_m, clear=turn.clear)
    if not m["on_wall"]:
        f.ok, f.why = False, "found point off the front wall"
        return f
    if not math.isfinite(unc) or unc > MAX_UNC_M:
        f.ok, f.why = False, "found point too uncertain"
        return f
    f.wall_x_m, f.wall_y_m, f.miss_m = m["wall_x_m"], m["wall_y_m"], m["miss_m"]
    f.wall_unc_m = round(unc, 4)
    f.point = m["point"]
    return f


@dataclass
class HitJob:
    t_wall_s: float  # heard, audio clock
    t_made_s: float
    travel_s: float
    made_frame: int
    window: tuple[int, int]


def plan_jobs(t_walls: list[float | None], frames: Any, geo: Any) -> list[HitJob | None]:
    _, travel = travel_s(geo, None)  # the target as the wall point (fixes.travel_s: (d2 / c, d3 / c))
    jobs: list[HitJob | None] = []
    n = int(frames.t.size)
    for tw in t_walls:
        if tw is None or not math.isfinite(tw):
            jobs.append(None)
            continue
        made = float(tw) - travel
        i = frames.index_of(made)
        if i is None:
            jobs.append(None)
            continue
        jobs.append(HitJob(float(tw), made, travel, i, (max(0, i - WINDOW_FRAMES), min(n - 1, i + WINDOW_FRAMES))))
    return jobs


def measure_clip(clip: Path, frames: Any, jobs: list[HitJob | None], view: WallView, geo: Any, *,
                 reader: Reader | None = None, keep_tiles: bool = False) -> tuple[list[Found | None], dict[str, Any]]:
    """Find the ball at the wall for each job of one clip (None jobs give None). Two passes (module doc, step 5)."""
    dt = 1.0 / float(frames.fps)
    max_step = IMAGE_SPEED_MPS * view.ball_px / BALL_M * dt
    windows = [j.window for j in jobs if j is not None]
    idx = [k for k, j in enumerate(jobs) if j is not None]
    stage: dict[int, dict[str, Any]] = {}
    report: dict[str, Any] = {"ball_px": round(view.ball_px, 2), "ball_px_basis": view.ball_basis,
                              "noise_grey": [], "noisy_frames": 0}
    results: list[Found | None] = [None] * len(jobs)
    if windows:
        reader = reader or read_windows
        roi = mask = None
        try:
            for w, fidx, grey in reader(clip, windows, int(frames.t.size)):
                k = idx[w]
                job = jobs[k]
                assert job is not None
                if grey.shape[0] < 2 * MIN_SIDE + 1:
                    results[k] = Found(ok=False, why="frames unreadable")
                    continue
                if roi is None:
                    roi, mask = _roi(view, (grey.shape[2], grey.shape[1]))
                x0, y0, x1, y1 = roi
                crop = grey[:, y0:y1, x0:x1]
                cands, info = candidates(crop, frames.t[fidx], mask, view.ball_px, (x0, y0))
                report["noise_grey"].append(info["noise_grey"])
                report["noisy_frames"] += info["noisy_frames"]
                tracks = link(cands, view.ball_px, max_step)
                turn, why = best_turn(tracks, job.t_made_s, dt, SEARCH_FRAMES, view.ball_px)
                stage[k] = {"tracks": tracks, "turn1": turn, "why1": why}
                if keep_tiles:
                    stage[k]["store"] = _store(fidx, grey, turn.p0 if turn is not None else view.target_px,
                                               job.made_frame, view.ball_px)
        except WallPointError as exc:
            for k in idx:
                if results[k] is None and k not in stage:
                    results[k] = Found(ok=False, why=f"frames unreadable: {exc}")
    # The clip's video-minus-sound offset from its clear turns.
    gaps = [(s["turn1"].t_video - jobs[k].t_made_s) / dt for k, s in stage.items()  # type: ignore[union-attr]
            if s["turn1"] is not None and s["turn1"].clear]
    offset, offset_basis = 0.0, f"none: {len(gaps)} clear turn(s), {MIN_CLEAR} needed"
    if len(gaps) >= MIN_CLEAR:
        med = float(np.median(gaps))
        mad = float(np.median(np.abs(np.array(gaps) - med)))
        if mad > 1.0:
            offset_basis = f"none: the clear turns disagree (spread {mad:.1f} frames)"
        elif abs(med) > MAX_OFFSET_FRAMES:
            offset_basis = f"none: the clear turns say {med:+.1f} frames, more than {MAX_OFFSET_FRAMES:.0f}"
        else:
            offset, offset_basis = med, f"median of {len(gaps)} clear turns"
    report.update(offset_frames=round(offset, 2), offset_ms=round(1000 * offset * dt, 2), offset_basis=offset_basis,
                  clear_turns=len(gaps), travel_ms=None)
    for k, s in stage.items():
        job = jobs[k]
        assert job is not None
        report["travel_ms"] = round(1000 * job.travel_s, 2)
        centre = job.t_made_s + offset * dt
        turn, why = best_turn(s["tracks"], centre, dt, MAX_GAP_FRAMES, view.ball_px,
                              prior_s=TIME_PRIOR_FRAMES * dt, prior_centre=centre)
        if turn is None and s["turn1"] is not None and s["turn1"].clear:
            why = f"turn more than {MAX_GAP_FRAMES} frames from the wall sound"
        f = Found(ok=False, why=why) if turn is None else to_metres(turn, view, geo, dt)
        far = [x for x in (turn, s["turn1"]) if x is not None and x.clear
               and abs(x.t_video - centre) > (MAX_GAP_FRAMES - 0.05) * dt]
        if far:  # the video's clear turn is elsewhere: the point near the sound's moment isn't the impact
            f = Found(ok=False, why=f"turn more than {MAX_GAP_FRAMES} frames from the wall sound", turn=far[0])
        f.t_made_s, f.travel_ms, f.made_frame = job.t_made_s, round(1000 * job.travel_s, 2), job.made_frame
        t1 = s["turn1"]
        ref = turn or t1
        if ref is not None:
            f.impact_frame = frames.index_of(ref.t0)
            f.video_frame = frames.index_of(ref.t_video)
            f.clear = ref.clear
            if f.turn is None:
                f.turn = ref
        if f.point is not None:
            _, tr2 = travel_s(geo, f.point)
            f.travel_found_ms = round(1000 * tr2, 2)
            made2 = job.t_wall_s - tr2
        else:
            made2 = job.t_made_s
        if ref is not None and ref.clear:
            f.gap_frames = round((ref.t_video - made2) / dt, 2)
        if keep_tiles and "store" in s:
            f.tiles, f.tile_origin = _tiles(s["store"], f, view)
        results[k] = f
    return results, report


# ---- measure.build's hook ---------------------------------------------------------------------------------------

def _hand_wall(row: dict[str, Any]) -> bool:
    """A hand wall click is in force for this row (mapped, unmapped or off the wall): auto never touches it."""
    return row.get("src_wall_point") == HAND or any(str(r).startswith("wall point clicked")
                                                    for r in row.get("_reasons", []))


def add_wall_points(rows: list[dict[str, Any]], session: Any, take: Any, frames: Any, geo: Any,
                    sound: dict[str, Any] | None = None, *, reader: Reader | None = None) -> dict[str, Any]:
    """measure.build's hook, after the hand fixes: find each row's ball on the wall, in place. Returns the clip's
    summary entry. rows: one clip's rows from build.sound_rows (after fixes.apply_fixes)."""
    from measure.pilot import load_eye

    rep: dict[str, Any] = {"mode": AUTO, "hits": len(rows), "found": 0, "failed": 0, "hand": 0, "no_wall_time": 0,
                           "not_run": None, "why_failed": {}}
    todo = []
    for row in rows:
        if _hand_wall(row):
            rep["hand"] += 1
        elif row.get("t_wall_s") is None:
            rep["no_wall_time"] += 1
        else:
            todo.append(row)
    if frames is None:
        rep["not_run"] = "no video (sound only)"
        return rep
    try:
        eye = load_eye(session.folder)
    except Exception as exc:  # noqa: BLE001 - a broken pilot_eye.yaml means no mapping, never a failed build
        eye, why = {}, f"pilot_eye.yaml unreadable ({type(exc).__name__})"
        wm = None
    else:
        spot = spot_for(session.raw, take.clip.name, session.cam_spot)
        wm, why = wall_map(eye, spot)
    if wm is None:
        rep["not_run"] = why
        for row in todo:
            row["_reasons"].append(f"wall point auto not run: {why}")
        return rep
    view = wall_view(wm, geo, eye)
    rep["mapping"] = wm.basis
    if not todo:
        return rep
    jobs = plan_jobs([float(r["t_wall_s"]) for r in todo], frames, geo)
    try:
        found, info = measure_clip(take.clip, frames, jobs, view, geo, reader=reader)
    except Exception as exc:  # noqa: BLE001 - this optional stage never stops a build
        why = f"frames unreadable: {type(exc).__name__}: {exc}"
        found, info = [Found(ok=False, why=why) for _ in todo], {}
    rep.update({k: info.get(k) for k in ("ball_px", "ball_px_basis", "travel_ms", "offset_frames", "offset_ms",
                                         "offset_basis", "clear_turns")})
    why_failed: Counter[str] = Counter()
    for row, job, f in zip(todo, jobs, found):
        if job is None or f is None:
            f = Found(ok=False, why="wall frame outside the video")
        if not f.ok:
            row["src_wall_point"] = "failed"
            row["_reasons"].append(f"wall point not found: {f.why}")
            rep["failed"] += 1
            why_failed[f.why.split(":")[0]] += 1
            continue
        row.update(wall_x_m=f.wall_x_m, wall_y_m=f.wall_y_m, wall_unc_m=f.wall_unc_m, miss_m=f.miss_m,
                   src_wall_point=AUTO)
        _solve_speed(row, f, geo, frames, sound)
        rep["found"] += 1
    rep["why_failed"] = dict(why_failed)
    return rep


def _solve_speed(row: dict[str, Any], f: Found, geo: Any, frames: Any, sound: dict[str, Any] | None) -> None:
    """The speed again with the found wall point, and the launch angles (as fixes.apply_one does for a click).
    The times keep their heard meaning: ball_numbers takes t_contact_s and t_wall_s as they are in the row."""
    from measure.build import ball_numbers
    from measure.fixes import BALL_COLUMNS, BALL_REASONS, _drop, _finite
    from measure.launch import LAUNCH_COLUMNS, LAUNCH_REASONS, NO_LAUNCH_TIME

    if not (_finite(row.get("t_contact_s")) and _finite(row.get("t_wall_s"))):
        row["_reasons"].append(NO_LAUNCH_TIME)
        return
    hits = (sound or {}).get("hits") or []
    tw = float(row["t_wall_s"])
    sound_hit = min(hits, key=lambda h: abs(float(h.get("t_wall_s") if h.get("t_wall_s") is not None else math.inf) - tw),
                    default=None)
    half = 0.5 / float(frames.fps) if frames is not None and frames.fps else 0.0
    c_unc = half if row.get("src_contact") == HAND else float((sound_hit or {}).get("t_racket_unc_ms") or 0.0) / 1000.0
    w_unc = half if row.get("src_wall_time") == HAND else float((sound_hit or {}).get("t_wall_unc_ms") or 0.0) / 1000.0
    reasons = row["_reasons"]
    for col in BALL_COLUMNS + LAUNCH_COLUMNS:
        row[col] = None
    _drop(reasons, *BALL_REASONS, "no ball speed", *LAUNCH_REASONS)
    ball, why = ball_numbers(geo, float(row["t_contact_s"]), c_unc, tw, w_unc, wall_xyz=f.point, wall_unc_m=f.wall_unc_m)
    row.update(ball)
    reasons += why


def summary_line(rep: dict[str, Any]) -> str:
    """The clip's part of measure.build's summary line."""
    if rep.get("not_run"):
        return f", wall points: not run ({rep['not_run']})"
    return f", wall points auto {rep['found']}/{rep['hits']} (failed {rep['failed']}, hand {rep['hand']})"


# ---- the eval ---------------------------------------------------------------------------------------------------

def _tile_side(ball_px: float) -> int:
    return int(max(48, round(14 * ball_px)))


def _store(fidx: np.ndarray, grey: np.ndarray, centre: Any, made_frame: int, ball_px: float) -> dict[str, Any]:
    """Small crops kept for the contact sheet (twice a tile's side around the first look's point, the frames near
    the sound's moment), so the eval never holds whole frames for every hit."""
    side = 2 * _tile_side(ball_px)
    h, w = grey.shape[1:]
    x0 = int(min(max(0, round(float(centre[0]) - side / 2)), max(0, w - side)))
    y0 = int(min(max(0, round(float(centre[1]) - side / 2)), max(0, h - side)))
    reach = int(MAX_OFFSET_FRAMES + MAX_GAP_FRAMES + 3)
    keep = np.abs(fidx - made_frame) <= reach
    return {"fidx": fidx[keep], "crops": grey[keep, y0:y0 + side, x0:x0 + side].copy(), "origin": (x0, y0),
            "made": made_frame, "side": _tile_side(ball_px)}


def _tiles(store: dict[str, Any], f: Found, view: WallView) -> tuple[dict[int, np.ndarray], tuple[int, int]]:
    """The impact frame and two either side, cut around the found point (or the first look's centre)."""
    side, (ox, oy), crops = store["side"], store["origin"], store["crops"]
    h, w = crops.shape[1:]
    if f.turn is not None:
        cx, cy = float(f.turn.p0[0]) - ox, float(f.turn.p0[1]) - oy
    else:
        cx, cy = w / 2, h / 2
    centre_i = f.impact_frame if f.impact_frame is not None else store["made"]
    x0 = int(min(max(0, round(cx - side / 2)), max(0, w - side)))
    y0 = int(min(max(0, round(cy - side / 2)), max(0, h - side)))
    out = {}
    for i in range(centre_i - 2, centre_i + 3):
        hit = np.nonzero(store["fidx"] == i)[0]
        if hit.size:
            out[i] = crops[hit[0], y0:y0 + side, x0:x0 + side].copy()
    return out, (ox + x0, oy + y0)


def _tile_row(hit_id: str, f: Found, hand_px: Any, scale: int, label: str) -> np.ndarray | None:
    import cv2

    if not f.tiles:
        return None
    x0, y0 = f.tile_origin or (0, 0)
    side = max(max(g.shape) for g in f.tiles.values())
    cells = []
    centre_i = f.impact_frame if f.impact_frame is not None else sorted(f.tiles)[len(f.tiles) // 2]
    for i in range(centre_i - 2, centre_i + 3):
        g = f.tiles.get(i)
        img = np.zeros((side, side), np.uint8) if g is None else g
        if img.shape != (side, side):
            pad = np.zeros((side, side), np.uint8)
            pad[:img.shape[0], :img.shape[1]] = img
            img = pad
        big = cv2.cvtColor(cv2.resize(img, (side * scale, side * scale), interpolation=cv2.INTER_NEAREST),
                           cv2.COLOR_GRAY2BGR)

        def at(p: Any) -> tuple[int, int]:
            return int(round((float(p[0]) - x0 + 0.5) * scale)), int(round((float(p[1]) - y0 + 0.5) * scale))

        if f.turn is not None:
            for c in f.turn.points:
                cv2.circle(big, at((c.x, c.y)), 1, ORANGE, -1)
            if i == centre_i:
                cv2.circle(big, at(f.turn.p0), scale * 8, ORANGE, 2)
        if hand_px is not None and i == centre_i:
            hx, hy = at(hand_px)
            cv2.drawMarker(big, (hx, hy), WHITE, cv2.MARKER_CROSS, scale * 6, 1)
        cv2.putText(big, f"{i - centre_i:+d}", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, WHITE, 1, cv2.LINE_AA)
        cells.append(big)
    row = np.concatenate(cells, axis=1)
    band = np.zeros((22, row.shape[1], 3), np.uint8)
    cv2.putText(band, f"{hit_id}  {label}"[:110], (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, WHITE, 1, cv2.LINE_AA)
    return np.concatenate([band, row], axis=0)


def _write_sheets(rows_img: list[np.ndarray], folder: Path, stem: str, tag: str) -> list[Path]:
    import cv2

    paths = []
    for s in range(0, len(rows_img), SHEET_HITS):
        part = rows_img[s:s + SHEET_HITS]
        width = max(r.shape[1] for r in part)
        part = [np.pad(r, ((0, 4), (0, width - r.shape[1]), (0, 0))) for r in part]
        head = np.zeros((26, width, 3), np.uint8)
        cv2.putText(head, f"{tag}: orange = auto point and track, white cross = hand click", (4, 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, WHITE, 1, cv2.LINE_AA)
        path = folder / f"{stem}-{s // SHEET_HITS + 1:02d}.jpg"
        cv2.imwrite(str(path), np.concatenate([head, *part], axis=0), [cv2.IMWRITE_JPEG_QUALITY, 90])
        paths.append(path)
    return paths


def _pct(vals: list[float], q: float) -> float | None:
    return None if not vals else round(float(np.percentile(vals, q)), 1)


def _session_paths(arg: str) -> tuple[Path, Path]:
    from coach.hits import PROCESSED_SESSIONS, RAW_SESSIONS

    p = Path(arg).expanduser()
    if p.is_dir():
        raw = p.resolve()
        processed = processed_dir_for(raw) or (PROCESSED_SESSIONS / raw.name)
        return raw, processed
    if "/" in arg or "\\" in arg:
        raise WallPointError(f"{arg}: no such session folder")
    return RAW_SESSIONS / arg, PROCESSED_SESSIONS / arg


def evaluate(session_arg: str, *, out: Path | None = None, only: list[str] | None = None, sheets: bool = True,
             reader: Reader | None = None, frame_clock_fn: Callable[[Any], Any] | None = None) -> dict[str, Any]:
    """Run the detector on every hit of a built session and compare it with the hand checks. Writes only the
    contact sheets and eval.json in `out` (default data/processed/sessions/<name>/wall_point_eval)."""
    from coach.hits import read_parquet
    from measure.fixes import _geometry, match_rows
    from measure.pilot import load_eye, wall_mapping_check
    from measure.session import load_session

    raw_dir, processed = _session_paths(session_arg)
    table = processed / "hits.parquet"
    if not table.is_file():
        raise WallPointError(f"no hits.parquet in {processed}: run python -m measure.build {raw_dir} first")
    session = load_session(raw_dir)
    rows = read_parquet(table)
    try:
        eye = load_eye(session.folder)
    except Exception as exc:  # noqa: BLE001
        raise WallPointError(f"pilot_eye.yaml unreadable: {exc}") from exc
    summary_label = ""
    try:
        summary_label = str(json.loads((processed / "summary.json").read_text(encoding="utf-8")).get("label", ""))
    except (OSError, ValueError):
        pass
    mock = bool(session.raw.get("mock")) or summary_label.upper() == "MOCK"
    records, _ = read_records(processed / FIXES_FILE)
    hand = [f for f in in_force(records) if f.get("wall")]
    out = out or processed / EVAL_DIR
    if sheets:
        out.mkdir(parents=True, exist_ok=True)
    eye_frames = {str(k): v for k, v in (eye.get("wall_frames") or {}).items()}
    takes = {t.clip.name.lower(): t for t in session.takes}
    res: dict[str, Any] = {"session": session.name, "label": "MOCK" if mock else "auto wall points, not checked on court",
                           "settings": {"MAX_GAP_FRAMES": MAX_GAP_FRAMES, "FIT_FRAMES": FIT_FRAMES,
                                        "WINDOW_FRAMES": WINDOW_FRAMES, "MAX_UNC_M": MAX_UNC_M, "WRONG_M": WRONG_M},
                           "clips": [], "hits": [], "cross": {}}
    cross = session.raw.get("cross") or {}
    for spot, clicks in (eye.get("wall_px") or {}).items():
        try:
            res["cross"][str(spot).upper()] = wall_mapping_check(clicks, float(cross["from_forehand_wall_m"]),
                                                                  float(cross["height_m"]), session.geo.hand)
        except Exception as exc:  # noqa: BLE001 - reported, not fatal
            res["cross"][str(spot).upper()] = {"error": str(exc) or "session.yaml has no cross"}
    by_clip: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        if r.get("t_wall_s") is not None and r.get("clip"):
            by_clip.setdefault(str(r["clip"]), []).append(r)
    wanted = None if not only else {Path(o).stem.lower() for o in only}
    started = time.monotonic()
    for clip_name, crow in sorted(by_clip.items()):
        if wanted is not None and Path(clip_name).stem.lower() not in wanted:
            continue
        take = takes.get(clip_name.lower())
        entry: dict[str, Any] = {"clip": clip_name, "hits": len(crow)}
        res["clips"].append(entry)
        if take is None:
            entry["problem"] = "not in the session's phone folder"
            continue
        try:
            fc = (frame_clock_fn or _default_clock)(take)
        except Exception as exc:  # noqa: BLE001
            entry["problem"] = f"frame times: {exc}"
            continue
        if fc is None:
            entry["problem"] = "sound only"
            continue
        spot = spot_for(session.raw, clip_name, session.cam_spot)
        wm, why = wall_map(eye, spot)
        entry["spot"] = spot
        if wm is None:
            entry["problem"] = f"no wall mapping: {why}"
            continue
        geo = _geometry(session.geo, crow[0].get("block"), clip_name)
        view = wall_view(wm, geo, eye)
        crow.sort(key=lambda r: float(r["t_contact_s"]))
        jobs = plan_jobs([float(r["t_wall_s"]) for r in crow], fc, geo)
        t_clip = time.monotonic()
        try:
            found, info = measure_clip(take.clip, fc, jobs, view, geo, reader=reader, keep_tiles=sheets)
        except Exception as exc:  # noqa: BLE001 - one clip's failure is reported, the rest still run
            entry["problem"] = f"frames unreadable: {type(exc).__name__}: {exc}"
            continue
        entry.update(info, seconds=round(time.monotonic() - t_clip, 1), fps=round(float(fc.fps), 3))
        entry["noise_grey"] = None if not info["noise_grey"] else round(float(np.median([v for v in info["noise_grey"] if v is not None] or [0])), 2)
        pairs, _ = match_rows(crow, [f for f in hand if f["clip"].lower() == clip_name.lower()])
        hand_by_id = {id(r): f for r, f in pairs}
        for f in hand:  # a hit whose contact was fixed by hand moved its t_contact_s: match by hit id too
            for r in crow:
                if f["clip"].lower() == clip_name.lower() and f.get("hit_id") == r.get("hit_id"):
                    hand_by_id.setdefault(id(r), f)
        sheet_rows = []
        for r, job, f in zip(crow, jobs, found):
            f = f or Found(ok=False, why="wall frame outside the video")
            h = hand_by_id.get(id(r))
            hm = map_ball(wm, h["wall"]["ball_px"], geo) if h is not None else None
            item: dict[str, Any] = {
                "hit_id": r.get("hit_id"), "clip": clip_name, "found": f.ok, "why": f.why or None,
                "wall_x_m": f.wall_x_m, "wall_y_m": f.wall_y_m, "wall_unc_m": f.wall_unc_m, "miss_m": f.miss_m,
                "px": None if f.turn is None else [round(float(v), 2) for v in f.turn.p0],
                "clear_turn": f.clear, "t_wall_heard_s": r.get("t_wall_s"), "travel_ms": f.travel_ms,
                "travel_found_ms": f.travel_found_ms, "made_frame": f.made_frame, "impact_frame": f.impact_frame,
                "video_turn_frame": f.video_frame, "gap_frames": f.gap_frames,
                "table_src_wall_point": r.get("src_wall_point"),
            }
            if hm is not None and hm["on_wall"]:
                item["hand"] = {"wall_x_m": hm["wall_x_m"], "wall_y_m": hm["wall_y_m"], "px": h["wall"]["ball_px"],
                                "frame": h["wall"]["frame"]}
                if f.ok:
                    err = math.hypot(f.wall_x_m - hm["wall_x_m"], f.wall_y_m - hm["wall_y_m"])
                    item["hand_error_cm"] = round(100 * err, 1)
                    item["wrong"] = bool(err > WRONG_M)
                    item["outside_unc"] = bool(err > (f.wall_unc_m or 0.0))
            e = eye_frames.get(str(r.get("hit_id")))
            if e is not None and f.video_frame is not None:
                item["eye_frame"] = int(e)
                item["video_minus_eye_frames"] = int(f.video_frame) - int(e)
            res["hits"].append(item)
            if sheets:
                label = (f"auto {f.wall_x_m:.2f}, {f.wall_y_m:.2f} m +-{100 * f.wall_unc_m:.0f} cm" if f.ok
                         else f"FAILED: {f.why}") + (f", hand {item['hand_error_cm']} cm off" if "hand_error_cm" in item else "")
                img = _tile_row(str(r.get("hit_id")), f, None if h is None else h["wall"]["ball_px"], 2, label)
                if img is not None:
                    sheet_rows.append(img)
        if sheets and sheet_rows:
            entry["sheets"] = [str(p) for p in _write_sheets(sheet_rows, out, Path(clip_name).stem,
                                                             "MOCK" if mock else "auto wall points, not checked on court")]
    res["seconds"] = round(time.monotonic() - started, 1)
    res["totals"] = totals(res["hits"])
    if sheets:
        (out / "eval.json").write_text(json.dumps(res, indent=1, default=str) + "\n", encoding="utf-8")
        res["out"] = str(out)
    return res


def _default_clock(take: Any) -> Any:
    from measure.frames import frame_clock
    from sync.run import media_info

    return frame_clock(take.clip, take.sidecar, media_info(take.clip))


def totals(hits: list[dict[str, Any]]) -> dict[str, Any]:
    found = [h for h in hits if h["found"]]
    errs = [h["hand_error_cm"] for h in hits if "hand_error_cm" in h]
    gaps = [h["gap_frames"] for h in hits if h.get("gap_frames") is not None]
    eye = [h["video_minus_eye_frames"] for h in hits if "video_minus_eye_frames" in h]
    return {
        "hits": len(hits), "found": len(found), "failed": len(hits) - len(found),
        "why_failed": Counter(str(h["why"]).split(":")[0] for h in hits if not h["found"]).most_common(),
        "hand_clicked": sum("hand" in h for h in hits), "compared": len(errs),
        "hand_clicked_but_failed": sum("hand" in h and not h["found"] for h in hits),
        "wrong": sum(bool(h.get("wrong")) for h in hits), "outside_unc": sum(bool(h.get("outside_unc")) for h in hits),
        "error_cm_median": _pct(errs, 50), "error_cm_p90": _pct(errs, 90),
        "wall_unc_cm_median": _pct([100 * h["wall_unc_m"] for h in found], 50),
        "clear_turns": len(gaps), "gap_frames_median": _pct(gaps, 50),
        "gap_within_1_frame": sum(abs(g) <= 1 for g in gaps),
        "eye_compared": len(eye), "eye_within_1_frame": sum(abs(e) <= 1 for e in eye),
    }


def format_eval(res: dict[str, Any]) -> str:
    t = res["totals"]
    lines = [f"Wall points from video, session {res['session']} [{res['label']}]",
             f"{t['hits']} hits with a wall time: {t['found']} found, {t['failed']} failed"
             + (f" ({', '.join(f'{k} {n}' for k, n in t['why_failed'])})" if t["why_failed"] else "")]
    if t["compared"]:
        lines.append(f"Against {t['compared']} hand clicks (fixes.jsonl): error median {t['error_cm_median']} cm, "
                     f"90th percentile {t['error_cm_p90']} cm; wrong (> {100 * WRONG_M:.0f} cm) {t['wrong']}; "
                     f"outside the auto point's own wall_unc_m {t['outside_unc']}")
    else:
        lines.append("No hand clicks to compare with (click some on /ghost/fix, then run this again).")
    if t["hand_clicked_but_failed"]:
        lines.append(f"Hand-clicked hits the detector failed on: {t['hand_clicked_but_failed']}")
    if t["wall_unc_cm_median"] is not None:
        lines.append(f"wall_unc_m of the found points: median {t['wall_unc_cm_median']} cm")
    for spot, c in sorted(res["cross"].items()):
        lines.append(f"Taped cross, spot {spot}: " + (f"the wall mapping puts it {c['error_cm']} cm off (hand-clicked points; "
                                                      f"not in wall_unc_m)" if "error_cm" in c else f"not checked ({c.get('error')})"))
    if t["clear_turns"]:
        lines.append(f"Video's turn minus the wall sound's moment, over {t['clear_turns']} clear turns: median "
                     f"{t['gap_frames_median']} frames, {t['gap_within_1_frame']} within one frame (auto, not checked)")
    if t["eye_compared"]:
        lines.append(f"Video's turn against the frames read by eye (pilot_eye.yaml wall_frames): "
                     f"{t['eye_within_1_frame']} of {t['eye_compared']} within one frame")
    lines.append("Timing used, per clip (t_wall_s is the heard time; the ball was at the wall the travel earlier):")
    for c in res["clips"]:
        if c.get("problem"):
            lines.append(f"  {c['clip']}: {c['hits']} hits, not run: {c['problem']}")
            continue
        lines.append(f"  {c['clip']} (spot {c.get('spot')}, {c.get('fps')} fps): {c['hits']} hits, wall sound travel "
                     f"{c.get('travel_ms')} ms, video minus sound {c.get('offset_frames')} frames "
                     f"({c.get('offset_basis')}), ball {c.get('ball_px')} px ({c.get('ball_px_basis')}), "
                     f"noise {c.get('noise_grey')} grey, {c.get('seconds')} s")
    if res.get("out"):
        lines.append(f"Contact sheets and eval.json: {res['out']}")
    lines.append(f"Took {res['seconds']} s. Nothing in hits.parquet, summary.json or fixes.jsonl was changed.")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m measure.wall_point", description=__doc__.split("\n\n")[0])
    ap.add_argument("--eval", required=True, metavar="SESSION",
                    help="a session folder (data/raw/sessions/<name>) or its name; needs its hits.parquet")
    ap.add_argument("--only", nargs="+", metavar="CLIP", help="only these clips")
    ap.add_argument("--out", help="where the contact sheets go (default data/processed/sessions/<name>/wall_point_eval)")
    ap.add_argument("--no-sheets", action="store_true", help="print only; write no contact sheets")
    args = ap.parse_args(argv)
    try:
        res = evaluate(args.eval, out=Path(args.out) if args.out else None, only=args.only, sheets=not args.no_sheets)
    except (WallPointError, ValueError, OSError) as exc:
        print(f"measure.wall_point: {exc}", file=sys.stderr)
        return 2
    print(format_eval(res))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
