"""The MOCK renderer: a dark 40 mm ball striking the front wall, seen from behind at 240 fps, in memory. Owner: aryan.

Everything this file makes is MOCK, and every planted size (World) is ASSUMED: nobody measured them. The camera
is a pinhole behind the player looking at the front wall (as spot A in measure/tests/test_wall_point.py). Only a
crop of the frame around the wall region where the ball strikes is drawn (CROP_W x CROP_H pixels at full 1080p
scale), to keep the build lean; the crop's corner is placed at random so the impact is not at a fixed spot.

One clip is the WINDOW_FRAMES frames either side of the frame nearest the wall sound's moment, as wall_point.py
reads. Court axes: x from the left wall, y up, z from the front wall into the court (metres). The ball flies in at
15 to 50 m/s under gravity, strikes the wall at a known point and time, and comes back slower. Each frame averages
the ball over its exposure (motion blur), then a small lens blur, a moving capsule player with a racket, still
wall marks, short-lived dark spots, light flicker and sensor noise are added, and the frame is rounded to 8 bits.
No file is ever read or written here.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from balltrack.core import BALL_R_M, FPS, BalltrackError
from measure.wall_point import WINDOW_FRAMES

FULL_W, FULL_H = 1920, 1080
CROP_W, CROP_H = 160, 128
WINDOW = WINDOW_FRAMES  # frames either side of the frame where the sound was made, as wall_point.py reads
GRAVITY = np.array([0.0, -9.81, 0.0])
COURT_W = 6.4
VISIBLE, PARTIAL, ABSENT = 2, 1, 0
VISIBLE_SHARE = 0.6  # a ball counts as visible when at least this share of its disc is in view (and its centre)
ABSENT_SHARE = 0.05  # below this share in view the frame counts as ball-free


@dataclass(frozen=True)
class World:
    """The planted sizes of one simulated world. Every number is ASSUMED. Ranges are drawn per clip."""

    name: str
    focal_px: float = 1386.0  # a 1080p phone main camera, about 69 degrees across
    cam_x: tuple[float, float] = (2.8, 3.6)
    cam_y: tuple[float, float] = (1.1, 1.5)
    cam_z: tuple[float, float] = (8.8, 9.5)
    impact_x: tuple[float, float] = (3.8, 5.9)  # the forehand half of the front wall
    impact_y: tuple[float, float] = (0.7, 2.6)
    speed_mps: tuple[float, float] = (15.0, 50.0)
    yaw_deg: tuple[float, float] = (-7.0, 7.0)  # the ball's incoming direction off straight at the wall
    pitch_deg: tuple[float, float] = (-4.0, 8.0)
    rebound_normal: tuple[float, float] = (0.25, 0.45)  # share of the speed into the wall kept
    rebound_along: tuple[float, float] = (0.60, 0.85)  # share of the speed along the wall kept
    exposure_frames: tuple[float, float] = (0.12, 0.50)  # 1/2000 s to 1/480 s at 240 fps
    wall_grey: tuple[float, float] = (150.0, 200.0)
    ball_contrast: tuple[float, float] = (50.0, 110.0)  # wall grey minus ball grey where the ball fully covers
    noise_sd: tuple[float, float] = (3.0, 8.0)
    psf_sd_px: float = 0.7  # lens blur
    flicker: tuple[float, float] = (0.0, 0.03)  # 100 Hz mains flicker, with the rolling shutter's bands
    line_dark: tuple[float, float] = (60.0, 90.0)  # the red lines' darkness in grey
    marks_mean: float = 6.0  # still ball marks per crop (Poisson mean)
    mark_dark: tuple[float, float] = (10.0, 50.0)
    spots_mean: float = 4.0  # short-lived dark distractor spots per clip (Poisson mean)
    spot_life: tuple[int, int] = (1, 4)  # frames
    spot_dark_share: tuple[float, float] = (0.3, 0.9)  # darkness as a share of the ball's contrast
    spot_size_share: tuple[float, float] = (0.6, 1.4)  # diameter as a share of the ball's
    spot_speed_px: float = 3.0  # each spot drifts up to this many pixels a frame
    player_share: float = 0.6  # clips with the player and racket crossing the crop
    player_grey: tuple[float, float] = (50.0, 120.0)
    player_width_px: tuple[float, float] = (30.0, 60.0)
    racket_grey: tuple[float, float] = (40.0, 80.0)
    no_ball_share: float = 0.2  # clips with no ball at all (more ball-free frames for B2)
    sound_sd_frames: float = 0.5  # the wall sound's moment minus the true impact, sd

    def numbers(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in self.__dict__.items():
            out[k] = list(v) if isinstance(v, tuple) else v
        return out


VERDICT = World("verdict")
# The mismatch world: a lighter (less dark) ball, longer exposures so more blur, and more noise. Fixed in code
# before any validate-seed result; also scored on development seeds while building. A REPORT only: it shows how
# much the pass depends on the renderer.
MISMATCH = replace(VERDICT, name="mismatch", ball_contrast=(20.0, 45.0), exposure_frames=(0.6, 1.0),
                   noise_sd=(6.0, 12.0))
WORLDS = {"verdict": VERDICT, "mismatch": MISMATCH}


@dataclass
class Camera:
    pos: np.ndarray
    R: np.ndarray  # rows: the camera's right, down and forward axes in court coordinates
    focal: float
    x0: int = 0  # the crop's top-left corner in the full frame
    y0: int = 0

    @classmethod
    def at(cls, pos: Any, look_at: Any, focal: float) -> "Camera":
        pos = np.asarray(pos, float)
        fwd = np.asarray(look_at, float) - pos
        fwd /= np.linalg.norm(fwd)
        right = np.cross(fwd, [0.0, 1.0, 0.0])
        right /= np.linalg.norm(right)
        return cls(pos, np.stack([right, np.cross(fwd, right), fwd]), focal)

    def project(self, X: Any) -> tuple[np.ndarray, np.ndarray]:
        """(crop pixels n x 2, depth n). A pixel's centre is at its integer index."""
        c = (np.atleast_2d(np.asarray(X, float)) - self.pos) @ self.R.T
        u = self.focal * c[:, 0] / c[:, 2] + FULL_W / 2 - self.x0
        v = self.focal * c[:, 1] / c[:, 2] + FULL_H / 2 - self.y0
        return np.column_stack([u, v]), c[:, 2]

    def rays(self, px: Any) -> np.ndarray:
        p = np.atleast_2d(np.asarray(px, float))
        d = np.column_stack([(p[:, 0] + self.x0 - FULL_W / 2) / self.focal,
                             (p[:, 1] + self.y0 - FULL_H / 2) / self.focal, np.ones(len(p))])
        return d @ self.R

    def to_plane(self, px: Any, z: float = BALL_R_M) -> np.ndarray:
        """Crop pixels to court (x, y) on the plane at distance z from the front wall (n x 2)."""
        d = self.rays(px)
        t = (z - self.pos[2]) / d[:, 2]
        return (self.pos + d * t[:, None])[:, :2]

    def cm_per_px(self, px: Any) -> float:
        """The largest centimetres per pixel at a crop pixel on the plane of ball centres at impact."""
        p = np.asarray(px, float)
        e = 0.5
        a = self.to_plane([p + [e, 0], p - [e, 0], p + [0, e], p - [0, e]])
        j = np.column_stack([(a[0] - a[1]) / (2 * e), (a[2] - a[3]) / (2 * e)])
        return 100.0 * float(np.linalg.svd(j, compute_uv=False)[0])


@dataclass
class Clip:
    """One MOCK clip and its truth."""

    frames: np.ndarray  # n x CROP_H x CROP_W uint8 grey
    times: np.ndarray  # each frame's time (middle of its exposure), s; the impact is at 0
    truth: np.ndarray  # n x 2: the ball centre in crop pixels at the middle of the exposure (NaN with no ball)
    state: np.ndarray  # n: VISIBLE, PARTIAL or ABSENT
    has_ball: bool
    impact_px: np.ndarray  # the ball centre at the impact, crop pixels
    impact_m: np.ndarray  # court (x, y) of the ball centre at the impact
    t_sound: float  # the wall sound's moment (the true impact plus a small error), s
    ball_px: float  # the ball's diameter in pixels at the wall
    cm_per_px: float  # at the impact point, on the plane of ball centres
    camera: Camera
    planted: dict[str, Any] = field(default_factory=dict)


def _u(rng: np.random.Generator, lo_hi: tuple[float, float]) -> float:
    return float(rng.uniform(lo_hi[0], lo_hi[1]))


def ball_path(p_imp: np.ndarray, v_in: np.ndarray, e_n: float, e_t: float):
    """Court xyz of the ball centre at times t (impact at 0): in under gravity, out after the rebound."""
    v_out = np.array([v_in[0] * e_t, v_in[1] * e_t, -v_in[2] * e_n])

    def at(t: Any) -> np.ndarray:
        t = np.atleast_1d(np.asarray(t, float))[:, None]
        v = np.where(t < 0, v_in, v_out)
        return p_imp + v * t + 0.5 * GRAVITY * t ** 2
    return at


def _disc(img_shape: tuple[int, int], cx: float, cy: float, r: float, acc: np.ndarray, w: float) -> None:
    """Add w times an anti-aliased disc's cover to acc (in place). Pixel centres are at integer indices."""
    h, wd = img_shape
    x0, x1 = int(max(0, math.floor(cx - r - 2))), int(min(wd, math.ceil(cx + r + 3)))
    y0, y1 = int(max(0, math.floor(cy - r - 2))), int(min(h, math.ceil(cy + r + 3)))
    if x0 >= x1 or y0 >= y1:
        return
    yy, xx = np.mgrid[y0:y1, x0:x1]
    acc[y0:y1, x0:x1] += w * np.clip(r + 0.5 - np.hypot(xx - cx, yy - cy), 0.0, 1.0)


def _background(cam: Camera, rng: np.random.Generator, world: World, wall: float, ball_px: float,
                planted: dict[str, Any]) -> np.ndarray:
    import cv2

    jj, ii = np.meshgrid(np.arange(CROP_W), np.arange(CROP_H))
    xy = cam.to_plane(np.column_stack([jj.ravel(), ii.ravel()]), z=0.0).reshape(CROP_H, CROP_W, 2)
    y = xy[..., 1]
    img = np.full((CROP_H, CROP_W), wall, np.float32)
    tex = rng.standard_normal((CROP_H // 8 + 2, CROP_W // 8 + 2)).astype(np.float32)
    tex = cv2.resize(tex, (CROP_W, CROP_H), interpolation=cv2.INTER_CUBIC)
    img += 4.0 * tex + 2.0 * rng.standard_normal((CROP_H, CROP_W)).astype(np.float32)
    dark = _u(rng, world.line_dark)
    img[y < 0.43] -= 0.5 * dark  # the tin
    for lo, hi in ((0.43, 0.48), (1.755, 1.805), (4.52, 4.57)):  # the red lines, grey in the phone's conversion
        img[(y >= lo) & (y <= hi)] = wall - dark
    n_marks = int(rng.poisson(world.marks_mean))
    acc = np.zeros((CROP_H, CROP_W), np.float32)
    for _ in range(n_marks):
        r = 0.5 * ball_px * float(rng.uniform(0.5, 1.5))
        d = _u(rng, world.mark_dark)
        _disc(acc.shape, float(rng.uniform(0, CROP_W)), float(rng.uniform(0, CROP_H)), r, acc, d)
    img -= acc
    planted.update(line_dark_grey=round(dark, 1), marks=n_marks)
    return img


def _capsule(mask: np.ndarray, a: np.ndarray, b: np.ndarray, width: float) -> None:
    import cv2

    pa, pb = tuple(int(round(v)) for v in a), tuple(int(round(v)) for v in b)
    t = max(1, int(round(width)))
    cv2.line(mask, pa, pb, 1.0, t, cv2.LINE_AA)
    cv2.circle(mask, pa, t // 2, 1.0, -1, cv2.LINE_AA)
    cv2.circle(mask, pb, t // 2, 1.0, -1, cv2.LINE_AA)


def render_clip(world: World, seed: np.random.SeedSequence | int, *, ball: bool | None = None) -> Clip:
    """One MOCK clip of the world. The same seed gives the same clip. ball: force a ball (True) or none (False);
    None draws it from world.no_ball_share."""
    import cv2

    rng = np.random.default_rng(seed)
    has_ball = bool(rng.uniform() >= world.no_ball_share) if ball is None else bool(ball)
    pos = np.array([_u(rng, world.cam_x), _u(rng, world.cam_y), _u(rng, world.cam_z)])
    look = np.array([3.2 + rng.uniform(-0.3, 0.3), 1.7 + rng.uniform(-0.2, 0.2), 0.0])
    cam = Camera.at(pos, look, world.focal_px)
    p_imp = np.array([_u(rng, world.impact_x), _u(rng, world.impact_y), BALL_R_M])
    full, _ = cam.project(p_imp)  # x0 = y0 = 0 still: full-frame pixels
    cam.x0 = int(round(full[0, 0] - rng.uniform(0.25, 0.75) * CROP_W))
    cam.y0 = int(round(full[0, 1] - rng.uniform(0.25, 0.75) * CROP_H))
    imp_px, imp_depth = cam.project(p_imp)
    ball_px = 2.0 * world.focal_px * BALL_R_M / float(imp_depth[0])
    speed = _u(rng, world.speed_mps)
    yaw, pitch = math.radians(_u(rng, world.yaw_deg)), math.radians(_u(rng, world.pitch_deg))
    d = np.array([math.sin(yaw) * math.cos(pitch), math.sin(pitch), -math.cos(yaw) * math.cos(pitch)])
    v_in = speed * d
    e_n, e_t = _u(rng, world.rebound_normal), _u(rng, world.rebound_along)
    path = ball_path(p_imp, v_in, e_n, e_t)
    exposure = _u(rng, world.exposure_frames) / FPS
    wall = _u(rng, world.wall_grey)
    contrast = _u(rng, world.ball_contrast)
    ball_grey = wall - contrast
    noise = _u(rng, world.noise_sd)
    flick = _u(rng, world.flicker)
    flick_phase = float(rng.uniform(0, 2 * math.pi))
    planted: dict[str, Any] = {"world": world.name, "has_ball": has_ball, "speed_mps": round(speed, 2),
                               "exposure_s": round(exposure, 6), "wall_grey": round(wall, 1),
                               "ball_contrast_grey": round(contrast, 1), "noise_sd_grey": round(noise, 2),
                               "flicker": round(flick, 4), "ball_px": round(ball_px, 2)}
    bg = _background(cam, rng, world, wall, ball_px, planted)

    # Frames: a grid with a random phase; the window is centred on the frame nearest the sound's moment.
    phase = float(rng.uniform(0, 1))
    t_sound = float(rng.normal(0.0, world.sound_sd_frames)) / FPS
    c = int(round(t_sound * FPS - phase))
    ks = np.arange(c - WINDOW, c + WINDOW + 1)
    times = (ks + phase) / FPS
    n = times.size

    # Distractor spots: short-lived, ball-sized, drifting.
    spots = []
    for _ in range(int(rng.poisson(world.spots_mean))):
        life = int(rng.integers(world.spot_life[0], world.spot_life[1] + 1))
        start = int(rng.integers(0, n))
        spots.append({"start": start, "end": min(n, start + life), "x": float(rng.uniform(0, CROP_W)),
                      "y": float(rng.uniform(0, CROP_H)),
                      "vx": float(rng.uniform(-1, 1)) * world.spot_speed_px,
                      "vy": float(rng.uniform(-1, 1)) * world.spot_speed_px,
                      "r": 0.5 * ball_px * _u(rng, world.spot_size_share),
                      "dark": contrast * _u(rng, world.spot_dark_share)})
    planted["spots"] = len(spots)
    planted["spot_dark_grey"] = [round(s["dark"], 1) for s in spots]

    # The player (a capsule) and racket (a ring on a shaft), crossing the crop in some clips.
    player = None
    if rng.uniform() < world.player_share:
        ang = float(rng.uniform(0, 2 * math.pi))
        start = np.array([CROP_W / 2 + math.cos(ang) * CROP_W * 0.9, CROP_H / 2 + math.sin(ang) * CROP_H * 0.9])
        vel = -np.array([math.cos(ang), math.sin(ang)]) * float(rng.uniform(2.0, 8.0))
        axis = float(rng.uniform(0, math.pi))
        player = {"start": start, "vel": vel, "axis": axis, "len": float(rng.uniform(60, 140)),
                  "width": _u(rng, world.player_width_px), "grey": _u(rng, world.player_grey),
                  "racket_grey": _u(rng, world.racket_grey), "spin": float(rng.uniform(-0.25, 0.25)),
                  "head": (float(rng.uniform(9, 14)), float(rng.uniform(13, 19)))}
    planted["player"] = player is not None

    frames = np.empty((n, CROP_H, CROP_W), np.uint8)
    truth = np.full((n, 2), np.nan)
    state = np.zeros(n, np.int8)
    rows = np.arange(CROP_H, dtype=np.float32)
    for i, t in enumerate(times):
        img = bg.copy()
        cover = np.zeros((CROP_H, CROP_W), np.float32)
        area = 0.0
        if has_ball:
            ends, _ = cam.project(path([t - exposure / 2, t + exposure / 2]))
            blur = float(np.hypot(*(ends[1] - ends[0])))
            n_sub = int(min(15, max(5, math.ceil(blur) + 2)))
            sub = t + (np.arange(n_sub) / (n_sub - 1) - 0.5) * exposure
            pts, depth = cam.project(path(sub))
            for (cx, cy), z in zip(pts, depth):
                r = world.focal_px * BALL_R_M / float(z)
                area += math.pi * r * r / n_sub
                _disc(cover.shape, float(cx), float(cy), r, cover, 1.0 / n_sub)
            mid, _ = cam.project(path([t]))
            truth[i] = mid[0]
            if cover.any():
                cover = cv2.GaussianBlur(cover, (0, 0), world.psf_sd_px)
            img = img * (1.0 - cover) + ball_grey * cover
        sp = np.zeros((CROP_H, CROP_W), np.float32)
        for s in spots:
            if s["start"] <= i < s["end"]:
                k = i - s["start"]
                _disc(sp.shape, s["x"] + s["vx"] * k, s["y"] + s["vy"] * k, s["r"], sp, s["dark"])
        if spots:
            img -= cv2.GaussianBlur(sp, (0, 0), world.psf_sd_px) if sp.any() else sp
        occ = np.zeros((CROP_H, CROP_W), np.float32)
        if player is not None:
            centre = player["start"] + player["vel"] * i
            ax = np.array([math.cos(player["axis"]), math.sin(player["axis"])])
            body = np.zeros((CROP_H, CROP_W), np.float32)
            _capsule(body, centre - ax * player["len"] / 2, centre + ax * player["len"] / 2, player["width"])
            racket = np.zeros((CROP_H, CROP_W), np.float32)
            ang = player["axis"] + 1.2 + player["spin"] * i
            hand = centre + ax * player["len"] / 2
            head = hand + 38.0 * np.array([math.cos(ang), math.sin(ang)])
            cv2.line(racket, tuple(int(round(v)) for v in hand), tuple(int(round(v)) for v in head), 1.0, 3,
                     cv2.LINE_AA)
            cv2.ellipse(racket, tuple(int(round(v)) for v in head),
                        (int(player["head"][0]), int(player["head"][1])), math.degrees(ang), 0, 360, 1.0, 2,
                        cv2.LINE_AA)
            body = np.clip(body, 0, 1)
            racket = np.clip(racket, 0, 1) * (1.0 - body)
            img = img * (1.0 - body - racket) + player["grey"] * body + player["racket_grey"] * racket
            occ = body + racket
        if has_ball:
            seen = float((cover * (1.0 - occ)).sum()) / max(area, 1e-9)
            cx, cy = truth[i]
            inside = 0 <= cx <= CROP_W - 1 and 0 <= cy <= CROP_H - 1
            if seen >= VISIBLE_SHARE and inside:
                state[i] = VISIBLE
            elif seen >= ABSENT_SHARE:
                state[i] = PARTIAL
        if flick:
            img *= (1.0 + flick * np.sin(2 * math.pi * 100.0 * t + flick_phase + rows / 40.0))[:, None]
        img += noise * rng.standard_normal((CROP_H, CROP_W)).astype(np.float32)
        frames[i] = np.clip(np.rint(img), 0, 255).astype(np.uint8)
    return Clip(frames=frames, times=times, truth=truth, state=state, has_ball=has_ball,
                impact_px=imp_px[0], impact_m=p_imp[:2].copy(), t_sound=t_sound, ball_px=ball_px,
                cm_per_px=cam.cm_per_px(imp_px[0]), camera=cam, planted=planted)


def render_set(world: World, seeds: list[np.random.SeedSequence]) -> list[Clip]:
    if not seeds:
        raise BalltrackError("no clips asked for: give at least one seed")
    return [render_clip(world, s) for s in seeds]


__all__ = ["ABSENT", "CROP_H", "CROP_W", "Camera", "Clip", "MISMATCH", "PARTIAL", "VERDICT", "VISIBLE", "WINDOW",
           "WORLDS", "World", "ball_path", "render_clip", "render_set"]
