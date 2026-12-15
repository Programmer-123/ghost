"""One clip's bounces: for each hit, the ball's first floor bounce after the front wall, or why not. Owner: aryan.

For one hit:
1. The wall moment. t_wall_s in the hit table is when the wall sound reached the phone (audio clock); the ball was
   at the wall d / c earlier, d from the wall point (the session's target) to the lens. The window runs from
   START_FRAMES after that moment to WINDOW_S after it, frame-rate aware (60, 120 or 240 fps).
2. Candidates and tracks (track.py), then every track's kinks (fit.py) later than MIN_AFTER_WALL_S after the wall,
   so the wall's own turn never counts. The earliest kink is the first bounce. A second track's kink as strong,
   at the same time, AMBIGUOUS_M away, makes the hit ambiguous.
3. The floor sound, when acoustic heard one in a sane window after the wall (FLOOR_SOUND_S), is a soft prior on
   the bounce time (sd: one frame, at least 4 ms), once its travel from the found floor point to the lens is taken
   off. It only nudges where along the kink's profile the bounce is. It never makes a bounce the video does not
   show, and a sound more than MAX_SOUND_GAP_FRAMES from the video's kink is left out and said so.
4. Metres: bounce_x_m from the forehand side wall, bounce_y_m from the front wall, each with its uncertainty
   (fit.py: fit, bounce time, floor map; COVER_K sds).

Honest failures (bounce_found false, with why): frames unreadable; no ball track after the wall; ball left the
bottom of the frame before a bounce (the bounce is below the frame: common when the phone is low and close);
ball lost before a bounce (hidden by the player or the racket, or too faint); no kink in the ball's track; two
ball-like tracks; bounce too uncertain; no kink comes off the front wall (every kink's incoming arc fails
fit.from_the_wall: a racket, a second bounce or a false track; added in bounce2); bounce at the frame's edge
(EDGE_RULE, bounce240). The failure is read off the ball's
track: the longest track that starts within RETURN_START_S of the window's start (the ball coming back off the
wall), else the longest of all, which the why then says. "Left the bottom" needs that track to end moving down and
near the bottom: within BOTTOM_BALLS balls plus the distance it moves in the MAX_MISS + 1 frames the linker waits
(bounce2: a long streak that touches the frame's edge is dropped, so a fast ball's track ends short of the edge).

Every kink, earliest first, goes through the fine fit and the wall rule; the first that passes is the bounce. When
the earliest passes (nearly always) this is exactly the code before bounce2, so the bounce is unchanged.

Third round (bounce240, post hoc; BOUNCE.md). At 240 fps the earliest kink was sometimes on a short, faint, nearly
still track (a ball mark or an edge at the detector's threshold) while the ball's own track, seen from the wall's
return, ran on elsewhere and bounced later. Three refusals, each a physical reason and none a threshold set on a clip:
the wall rule's first test now asks that the incoming arc be shown to move away from the front wall (fit.AWAY_SHOWN);
a kink on a fainter track while the ball's own track runs through it is not the ball's (ONE_BALL; the ball's own
track is the longest that starts at the wall's return, as for a failure's why, and with none nothing is dropped); and
a bounce whose ball leaves the frame within the MIN_SIDE frames the fit needs is refused (EDGE_RULE). When the
earliest kink passes them all the bounce is exactly the code's before.

Side-wall-first is not handled: a side wall's kink fails the floor bounce's physics (it does not rise after), so
the floor bounce after it can still be found, but nothing says the ball touched the side wall.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator

import numpy as np

from bounce import fit
from bounce.camera import Camera
from bounce.floor import FloorMap
from bounce.track import BALL_M, IMAGE_SPEED_MPS, MAX_MISS, ball_px_for, find_candidates, link

START_FRAMES = 2
WINDOW_S = 1.0
MIN_AFTER_WALL_S = 0.06
FLOOR_SOUND_S = (0.10, 1.0)
MAX_SOUND_GAP_FRAMES = 3.0
AMBIGUOUS_M = 0.5
MAX_UNC_M = 0.75
SOUND_SPEED = 343.0
BOTTOM_BALLS = 3.0  # a track ending this many balls from the frame's bottom left the frame
RETURN_START_S = 0.15  # the ball's track starts this soon after the window opens (after review: hit 005's why)
PARTS = ("fit", "time", "registration", "map")  # the uncertainty's parts (fit.py), in parts_cm's order
# bounce240 (post hoc, BOUNCE.md third round). ONE_BALL: there is one ball. While the ball's own track (the one
# seen from the wall's return, as for a failure's why) runs through a kink on another, fainter track, that kink is
# not the ball's. EDGE_RULE: a bounce whose ball image (fitted centre and radius) leaves the frame within the
# fit.MIN_SIDE frames the fit needs on each side is refused: the frame's edge cuts the fit's least window.
ONE_BALL = True
EDGE_RULE = True

Reader = Callable[[Any, list[tuple[int, int]], int], Iterator[tuple[int, np.ndarray, np.ndarray]]]


@dataclass
class Bounce:
    hit_id: str
    found: bool
    why: str = ""
    t_bounce_s: float | None = None
    frame: int | None = None
    px: list[float] | None = None
    bounce_x_m: float | None = None  # from the forehand side wall
    bounce_y_m: float | None = None  # from the front wall
    unc_x_m: float | None = None
    unc_y_m: float | None = None
    parts_cm: dict[str, list[float]] = field(default_factory=dict)  # sd parts (across, along) before COVER_K
    kink_f: float | None = None
    rms_px: float | None = None
    n_before: int | None = None
    n_after: int | None = None
    speed_in_mps: float | None = None
    speed_out_mps: float | None = None
    moves_per_frame_m: float | None = None
    floor_sound: str = "none heard"
    t_wall_made_s: float | None = None
    court_xz: list[float] | None = None  # court x (from the left wall), z (from the front wall)
    track_px: list[list[float]] = field(default_factory=list)
    tiles: dict[int, np.ndarray] | None = None
    tile_origin: tuple[int, int] | None = None
    time_basis: str = ""  # which set the time share: "profile" or "frame floor" (fit.py)
    off_wall: list[dict[str, Any]] = field(default_factory=list)  # kinks dropped by fit.from_the_wall, earliest first
    not_ball: list[dict[str, Any]] = field(default_factory=list)  # kinks dropped by ONE_BALL, earliest first
    truth_fit: dict[str, Any] | None = None  # validation only: the same points refitted with the true camera

    def row(self) -> dict[str, Any]:
        keep = ("hit_id", "found", "why", "t_bounce_s", "frame", "px", "bounce_x_m", "bounce_y_m", "unc_x_m",
                "unc_y_m", "parts_cm", "kink_f", "rms_px", "n_before", "n_after", "speed_in_mps", "speed_out_mps",
                "moves_per_frame_m", "floor_sound", "t_wall_made_s", "court_xz", "time_basis", "off_wall", "not_ball")
        return {k: getattr(self, k) for k in keep}


@dataclass
class HitIn:
    hit_id: str
    t_wall_s: float | None
    t_floor_s: float | None = None  # floor sound heard at the phone, audio clock, when acoustic found one


def wall_travel_s(cam: Camera, wall_xyz: np.ndarray) -> float:
    return float(np.linalg.norm(np.asarray(wall_xyz, float) - cam.C)) / SOUND_SPEED


def plan(hits: list[HitIn], frames: Any, cam: Camera,
         wall_xyz: np.ndarray) -> list[tuple[float, tuple[int, int]] | None]:
    """(the wall moment, (first frame, last frame)) per hit, or None when it falls outside the video."""
    travel = wall_travel_s(cam, wall_xyz)
    n = int(frames.t.size)
    out: list[tuple[float, tuple[int, int]] | None] = []
    for h in hits:
        if h.t_wall_s is None or not math.isfinite(h.t_wall_s):
            out.append(None)
            continue
        made = float(h.t_wall_s) - travel
        i = frames.index_of(made)
        if i is None:
            out.append(None)
            continue
        last = frames.index_of(min(made + WINDOW_S, float(frames.t[-1])))
        a, b = i + START_FRAMES, n - 1 if last is None else last
        out.append((made, (a, b)) if b - a >= 2 * fit.MIN_SIDE else None)
    return out


def measure_clip(clip: Any, frames: Any, hits: list[HitIn], fm: FloorMap, reader: Reader, *, hand: str = "right",
                 wall_xyz: np.ndarray | None = None, keep_tiles: bool = False,
                 truth_cam: Camera | None = None) -> tuple[list[Bounce], dict[str, Any]]:
    """Every hit's bounce in one clip (module doc). truth_cam (validation only): also refit each found bounce's
    points with this camera, so the fit and time shares can be scored without the floor map's error."""
    cam = fm.cam
    wall = np.asarray(wall_xyz if wall_xyz is not None else (6.4 - 0.8 if hand == "right" else 0.8, 1.78, 0.0), float)
    jobs = plan(hits, frames, cam, wall)
    dt = 1.0 / float(frames.fps)
    ball_px = ball_px_for(cam)
    max_step = IMAGE_SPEED_MPS * ball_px / BALL_M * dt
    cams = fm.samples(seed=1)
    out: list[Bounce] = [Bounce(h.hit_id, False, "wall time outside the video") for h in hits]
    idx = [k for k, j in enumerate(jobs) if j is not None]
    windows = [jobs[k][1] for k in idx]  # type: ignore[index]
    info: dict[str, Any] = {"ball_px": round(ball_px, 2), "fps": round(float(frames.fps), 3),
                            "wall_travel_ms": round(1000 * wall_travel_s(cam, wall), 2), "noise_grey": []}
    if not windows:
        return out, info
    try:
        for w, fidx, grey in reader(clip, windows, int(frames.t.size)):
            k = idx[w]
            made = jobs[k][0]  # type: ignore[index]
            if grey.shape[0] < 2 * fit.MIN_SIDE + 1:
                out[k] = Bounce(hits[k].hit_id, False, "frames unreadable", t_wall_made_s=round(made, 5))
                continue
            b = one_hit(hits[k], made, fidx, grey, frames, fm, cams, hand, dt, ball_px, max_step, info, keep_tiles,
                        truth_cam)
            out[k] = b
    except ValueError as exc:  # measure.wall_point.WallPointError and the reader's own refusals are ValueErrors
        for k in idx:
            if out[k].why == "wall time outside the video":
                out[k] = Bounce(hits[k].hit_id, False, f"frames unreadable: {exc}")
    return out, info


def one_hit(h: HitIn, made: float, fidx: np.ndarray, grey: np.ndarray, frames: Any, fm: FloorMap,
            cams: list[Camera], hand: str, dt: float, ball_px: float, max_step: float, info: dict[str, Any],
            keep_tiles: bool, truth_cam: Camera | None = None) -> Bounce:
    cam = fm.cam
    times = frames.t[fidx]
    cands, cinfo = find_candidates(grey, times, cam, float(frames.fps))
    info["noise_grey"].append(cinfo.get("noise_grey"))
    tracks = link(cands, ball_px, max_step)
    base = Bounce(h.hit_id, False, t_wall_made_s=round(made, 5))
    if not tracks:
        base.why = "no ball track after the wall"
        return base
    t_lo, t_hi = made + MIN_AFTER_WALL_S, made + WINDOW_S
    kinks: list[tuple[fit.Kink, list]] = []
    for tr in tracks:
        t = np.array([c.t for c in tr])
        uv = np.array([[c.x, c.y] for c in tr])
        for kk in fit.coarse_kinks(cam, t, uv, dt, t_lo, t_hi):
            kinks.append((kk, tr))
    if not kinks:
        ball, note = _ball_track(tracks, times[0], dt)
        if _left_bottom(ball, cam.height, ball_px):
            base.why = f"ball left the bottom of the frame before a bounce (the bounce is below the frame){note}"
        elif ball[-1].t < t_hi - 3 * dt:
            base.why = f"ball lost before a bounce (hidden by the player or the racket, or too faint){note}"
        else:
            base.why = f"no kink in the ball's track{note}"
        base.track_px = [[round(c.x, 1), round(c.y, 1)] for c in ball]
        return base
    kinks.sort(key=lambda p: p[0].t0)
    off_wall: list[dict[str, Any]] = []  # kinks whose incoming arc cannot have come off the front wall (fit.py)
    not_ball: list[dict[str, Any]] = []  # kinks on another track while the ball's own track is elsewhere (ONE_BALL)
    own = _wall_return_track(tracks, times[0], dt) if ONE_BALL else None
    for i, (best, best_tr) in enumerate(kinks):
        if own is not None and best_tr is not own and _seen_elsewhere(own, best_tr, best):
            not_ball.append({"t_s": round(best.t0, 5), "court_xz": [round(float(v), 3) for v in best.arcs.theta[:2]],
                             "why": "the ball's own track (seen from the wall's return) is elsewhere then"})
            continue
        for other, tr in kinks[i + 1:]:
            if tr is best_tr or abs(other.t0 - best.t0) > 2 * dt:
                continue
            if np.hypot(*(other.arcs.B - best.arcs.B)[[0, 2]]) > AMBIGUOUS_M and other.F >= 0.5 * best.F:
                base.why, base.off_wall, base.not_ball = "two ball-like tracks", off_wall, not_ball
                return base
        prior, sound = _sound_prior(h, best, cam, made, dt)
        fn = fit.fine_fit(cam, best, dt, prior)
        if fn is None:
            if not (off_wall or not_ball):
                base.why = "no kink in the ball's track"
                return base
            continue
        wall_why = fit.from_the_wall(fn.arcs, made, fn.sigma2) if fit.WALL_RULE else ""
        if not wall_why:
            break
        off_wall.append({"t_s": round(fn.arcs.t0, 5), "court_xz": [round(float(v), 3) for v in fn.arcs.theta[:2]],
                         "why": wall_why})
    else:
        base.off_wall, base.not_ball = off_wall, not_ball
        if off_wall:
            base.why = ("no kink comes off the front wall (a racket, a second bounce or a false track): "
                        + off_wall[0]["why"])
        elif not_ball:
            base.why = ("no kink in the ball's track (the kinks found are on other tracks, while the ball's own "
                        "track from the wall's return was elsewhere)")
        else:
            base.why = "no kink comes off the front wall (a racket, a second bounce or a false track): no fit"
        return base
    a = fn.arcs
    px = cam.project(a.B)[0]
    map_sd = fm.pixel_sd_m(px[None, :], cams=cams)[0]
    # rows: fit, time, registration, map; columns x, z
    parts = np.vstack([fn.fit_sd, fn.b_spread, fn.reg_sd, np.nan_to_num(map_sd, nan=1.0)])
    sd = np.sqrt((parts ** 2).sum(axis=0))
    unc = fit.COVER_K * sd
    extra = {"time_band": fn.band_spread, "time_floor": fn.frame_floor}  # the time share's two candidates
    x_fh = 6.4 - float(a.theta[0]) if hand == "right" else float(a.theta[0])
    b = Bounce(h.hit_id, True, "", round(a.t0, 5), frames.index_of(a.t0), [round(float(v), 1) for v in px],
               round(x_fh, 3), round(float(a.theta[1]), 3), round(float(unc[0]), 3), round(float(unc[1]), 3),
               {**{name: [round(100 * float(v), 2) for v in parts[i]] for i, name in enumerate(PARTS)},
                **{name: [round(100 * float(v), 2) for v in val] for name, val in extra.items()}},
               round(best.F, 1), round(math.sqrt(fn.sigma2), 2), a.n_before, a.n_after,
               round(float(np.linalg.norm(a.v1)), 2), round(float(np.linalg.norm(a.v2)), 2),
               round(float(np.hypot(a.v2[0], a.v2[2])) * dt, 3), sound, round(made, 5),
               [round(float(a.theta[0]), 3), round(float(a.theta[1]), 3)],
               [[round(float(u), 1), round(float(v), 1)] for u, v in best.uv])
    b.time_basis = "frame floor" if np.any(fn.frame_floor > fn.band_spread) else "profile"
    b.off_wall, b.not_ball = off_wall, not_ball
    if truth_cam is not None:
        b.truth_fit = _refit(truth_cam, best, dt, prior)
    edge = _at_the_edge(cam, a, dt) if EDGE_RULE else ""
    if edge:
        b.found, b.why = False, f"bounce at the frame's edge ({edge})"
    elif max(unc) > MAX_UNC_M:
        b.found, b.why = False, f"bounce too uncertain ({max(unc):.2f} m)"
    if keep_tiles:
        b.tiles, b.tile_origin = _tiles(fidx, grey, px, b.frame, ball_px)
    return b


def _left_bottom(ball: list[Any], height: int, ball_px: float) -> bool:
    """The ball's track ends moving down, near enough the frame's bottom to have left it: within BOTTOM_BALLS balls,
    plus how far it moves down in the MAX_MISS + 1 frames the linker waits before it ends a track (bounce2, post hoc:
    a long streak touching the frame's edge is dropped by the detector, so a fast ball's track ends short of it)."""
    if len(ball) < 3 or ball[-1].k <= ball[-3].k:
        return False
    vy = (ball[-1].y - ball[-3].y) / (ball[-1].k - ball[-3].k)  # pixels per frame, down positive
    return vy > 0 and height - ball[-1].y <= BOTTOM_BALLS * ball_px + vy * (MAX_MISS + 1)


def _wall_return_track(tracks: list[list[Any]], t_start: float, dt: float) -> list[Any] | None:
    """The ball's own track for ONE_BALL: the longest that starts within RETURN_START_S of the window's start (the
    ball coming back off the wall, as _ball_track), or None when no track starts then (nothing is excluded)."""
    early = [tr for tr in tracks if tr[0].t <= t_start + RETURN_START_S + 0.5 * dt]
    return max(early, key=len) if early else None


def _seen_elsewhere(own: list[Any], tr: list[Any], k: fit.Kink) -> bool:
    """ONE_BALL: the ball's own track runs through the kink (it has points among the kink's own times both before and
    after its bounce time), so the ball was elsewhere then, and the kink's track is fainter than the ball's own (the
    more ball-like of the two is kept, as the linker keeps the darker candidate)."""
    lo, t0, hi = float(k.t[0]), float(k.t0), float(k.t[-1])
    if not (any(lo <= c.t < t0 for c in own) and any(t0 <= c.t <= hi for c in own)):
        return False
    return _dark_median(tr) < _dark_median(own)


def _dark_median(tr: list[Any]) -> float:
    return float(np.median([c.dark for c in tr]))


def _at_the_edge(cam: Camera, a: fit.Arcs, dt: float) -> str:
    """'' when the ball's image (the fitted centre, by its own radius) stays inside the frame for the fit.MIN_SIDE
    frames each side of the bounce that the fit needs at least; else where it leaves (EDGE_RULE)."""
    tau = np.arange(-fit.MIN_SIDE, fit.MIN_SIDE + 1) * dt
    v = np.where((tau < 0)[:, None], a.v1[None, :], a.v2[None, :])
    X = a.B[None, :] + v * tau[:, None] + 0.5 * fit.G[None, :] * (tau ** 2)[:, None]
    uv = cam.project(X)
    r = cam.f * fit.BALL_R_M / np.maximum(cam.depth(X), 0.2)
    ok = (np.isfinite(uv).all(axis=1) & (uv[:, 0] >= r) & (uv[:, 0] <= cam.width - 1 - r) & (uv[:, 1] >= r)
          & (uv[:, 1] <= cam.height - 1 - r))
    if ok.all():
        return ""
    out = np.nonzero(~ok)[0]
    j = int(out[np.argmin(np.abs(tau[out]))])  # the nearest the bounce
    side = "after" if tau[j] >= 0 else "before"
    return (f"the ball's image leaves the frame {abs(tau[j]) * 1000:.0f} ms {side} it, within the {fit.MIN_SIDE} "
            "frames the fit needs on each side")


def _sound_prior(h: HitIn, best: fit.Kink, cam: Camera, made: float,
                 dt: float) -> tuple[tuple[float, float] | None, str]:
    """(the floor sound's soft prior on t0 or None, what became of the sound) for one kink (module doc, step 3)."""
    prior, sound = None, "none heard"
    if h.t_floor_s is not None and math.isfinite(h.t_floor_s):
        t_made_floor = float(h.t_floor_s) - float(np.linalg.norm(best.arcs.B - cam.C)) / SOUND_SPEED
        gap = t_made_floor - made
        if not FLOOR_SOUND_S[0] <= gap <= FLOOR_SOUND_S[1]:
            sound = f"floor sound {gap:.2f} s after the wall: outside {FLOOR_SOUND_S}, not used"
        elif abs(t_made_floor - best.t0) > MAX_SOUND_GAP_FRAMES * dt:
            sound = f"floor sound {(t_made_floor - best.t0) / dt:+.1f} frames from the video's kink: not used"
        else:
            prior = (t_made_floor, max(dt, 0.004))
            sound = f"used as a soft prior ({(t_made_floor - best.t0) / dt:+.1f} frames from the video's kink)"
    return prior, sound


def _ball_track(tracks: list[list[Any]], t_start: float, dt: float) -> tuple[list[Any], str]:
    """(the ball's track, a note for the why): the longest track starting within RETURN_START_S of the window's
    start, else the longest of all (said in the note, since it may not be the ball)."""
    early = [tr for tr in tracks if tr[0].t <= t_start + RETURN_START_S + 0.5 * dt]
    if early:
        return max(early, key=len), ""
    return max(tracks, key=len), " (no track starts at the wall's return: judged on the longest track)"


def _refit(cam: Camera, k: fit.Kink, dt: float, prior: tuple[float, float] | None) -> dict[str, Any] | None:
    """Validation only: the kink's own points refitted with another camera (the scene's true one)."""
    a = fit.fit_bounce(cam, k.t, k.uv, k.t0)
    if a is None:
        return None
    fn = fit.fine_fit(cam, fit.Kink(k.t0, k.F, a, k.t, k.uv, k.sigma2), dt, prior)
    if fn is None:
        return None
    return {"court_xz": [float(fn.arcs.theta[0]), float(fn.arcs.theta[1])], "fit_sd": [float(v) for v in fn.fit_sd],
            "time_sd": [float(v) for v in fn.b_spread], "band_sd": [float(v) for v in fn.band_spread],
            "reg_sd": [float(v) for v in fn.reg_sd],
            "t0": float(fn.arcs.t0)}


def _tiles(fidx: np.ndarray, grey: np.ndarray, centre: np.ndarray, frame: int | None,
           ball_px: float) -> tuple[dict[int, np.ndarray], tuple[int, int]]:
    side = int(max(64, round(16 * ball_px)))
    h, w = grey.shape[1:]
    x0 = int(min(max(0, round(float(centre[0]) - side / 2)), max(0, w - side)))
    y0 = int(min(max(0, round(float(centre[1]) - side / 2)), max(0, h - side)))
    out = {}
    if frame is None:
        return out, (x0, y0)
    for i in range(frame - 3, frame + 4):
        hit = np.nonzero(fidx == i)[0]
        if hit.size:
            out[i] = grey[hit[0], y0:y0 + side, x0:x0 + side].copy()
    return out, (x0, y0)
