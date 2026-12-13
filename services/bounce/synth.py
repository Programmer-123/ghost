"""The MOCK renderer: a ball leaving the front wall, bouncing on the floor and coming back, filmed from behind.
Owner: aryan.

Everything here is synthetic and MOCK, drawn the way measure/tests/test_wall_point.py draws its clips: a pinhole
camera behind the player (ray-cast court: front wall with tin and service line, side walls, a wooden floor with
plank texture and its painted lines, static ball marks), a dark 40 mm ball with motion blur (each frame averages
SUBSAMPLES moments over an exposure of 30 to 100% of the frame interval), a dark player blob that walks and can
hide the ball, mains flicker with rolling-shutter bands, and sensor noise. Frames are 960 x 540: half the pixels
of a 1080p clip, so the pixel scale is coarser than the real phone's (a harder test, said so in the doc).

The ball: from a front wall point, aimed at a floor point 4.6 to 8.8 m from the front wall in 0.35 to 0.75 s
(without drag; AIM_IN_VIEW_P of drives are aimed at floor in view, 4.0 to 8.8 m, so the clear set is not tiny),
then flown WITH drag (physics/ball.py's constants), so the found bounce is never the aimed one.
At the floor it keeps FLOOR_COR_RANGE of its vertical speed (reversed) and TANGENT_KEEP_RANGE along the floor.
The truth is the simulated bounce. Clear (pre-registered, from the truth only): the bounce is in the frame two
balls from its edge and the ball is seen (in the frame and not behind the player) in at least half the frames,
and at least fit.MIN_SIDE + 1, within fit.FIT_HALF_S before and after the bounce.

Sounds: the wall sound heard at the lens (true wall point's travel, 0.5 ms jitter); a floor sound in FLOOR_SOUND_P
of clips (1 ms jitter), of which FLOOR_WRONG_P are a wrong sound 80 to 300 ms late (a footstep). Clicks: every
named court point in the frame, plus 1.5 px noise. Every size and rate here is ASSUMED.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Iterator

import numpy as np

from bounce import court, fit
from bounce.camera import Camera, focal_from_fov, look_at
from measure.frames import FrameClock
from physics.ball import AIR_DENSITY, BALL_DIAMETER_M, BALL_MASS_KG, DRAG_COEFF, GRAVITY

W_PX, H_PX = 960, 540
SUBSAMPLES = 6
K_DRAG = 0.5 * AIR_DENSITY * DRAG_COEFF * math.pi * (BALL_DIAMETER_M / 2) ** 2 / BALL_MASS_KG
FLOOR_COR_RANGE = (0.35, 0.50)
TANGENT_KEEP_RANGE = (0.70, 0.85)
FLOOR_SOUND_P, FLOOR_WRONG_P = 0.75, 0.10
CLICK_NOISE_PX = 1.5
TARGET_WALL = (6.4 - 0.8, 1.78, 0.0)  # the session target a right-hander aims at (sound travel uses it)
SIM_DT = 1.0 / 4000.0
AFTER_S = 0.30  # frames continue this long after the bounce
AIM_IN_VIEW_P = 0.7  # share of drives aimed at floor the camera sees (so the clear set is not tiny)


@dataclass
class Scene:
    cam: Camera
    fps: float
    frames: np.ndarray  # n x h x w uint8
    clock: FrameClock
    t_wall: float  # the ball at the wall
    t_wall_heard: float
    t_bounce: float
    bounce_xz: tuple[float, float]  # court x (from the left wall), z (from the front wall)
    clear: bool
    why: str  # why it is not clear, or ""
    t_floor_heard: float | None
    floor_wrong: bool
    clicks: dict[str, Any] = field(default_factory=dict)
    seed: int = 0


def _accel(v: np.ndarray) -> np.ndarray:
    return np.array([0.0, -GRAVITY, 0.0]) - K_DRAG * np.linalg.norm(v) * v


def fly(p: np.ndarray, v: np.ndarray, rng: np.random.Generator, t_max: float) -> tuple[np.ndarray, np.ndarray,
                                                                                       float, np.ndarray]:
    """Positions on a SIM_DT grid from the wall (t = 0): until AFTER_S past the first bounce. Returns (times,
    positions, bounce time, bounce point)."""
    r = BALL_DIAMETER_M / 2
    ts, ps = [0.0], [p.copy()]
    t, bounced, tb, pb = 0.0, False, math.nan, p
    while t < t_max:
        k1 = _accel(v)
        vm = v + 0.5 * SIM_DT * k1
        pn = p + SIM_DT * vm
        vn = v + SIM_DT * _accel(vm)
        if not bounced and pn[1] <= r:
            s = (p[1] - r) / (p[1] - pn[1])
            tb = t + s * SIM_DT
            pb = p + s * (pn - p)
            vb = v + s * (vn - v)
            e, keep = rng.uniform(*FLOOR_COR_RANGE), rng.uniform(*TANGENT_KEEP_RANGE)
            vb = np.array([keep * vb[0], -e * vb[1], keep * vb[2]])
            rest = SIM_DT * (1 - s)
            p, v, t = pb + vb * rest, vb, t + SIM_DT
            bounced = True
            t_max = min(t_max, tb + AFTER_S)
            ts.append(t)
            ps.append(p.copy())
            continue
        p, v, t = pn, vn, t + SIM_DT
        ts.append(t)
        ps.append(p.copy())
    return np.array(ts), np.array(ps), tb, pb


def court_image(cam: Camera, rng: np.random.Generator) -> np.ndarray:
    """The empty court as grey levels (float32)."""
    import cv2

    u, v = np.meshgrid(np.arange(cam.width) + 0.5, np.arange(cam.height) + 0.5)
    d = np.stack([(u - cam.cx) / cam.f, (v - cam.cy) / cam.f, np.ones_like(u)], axis=-1) @ cam.R
    p = cam.C
    best = np.full(u.shape, np.inf)
    kind = np.zeros(u.shape, int)
    with np.errstate(divide="ignore", invalid="ignore"):
        for k, t in enumerate(((0.0 - p[2]) / d[..., 2], (0.0 - p[0]) / d[..., 0], (court.W - p[0]) / d[..., 0],
                               (0.0 - p[1]) / d[..., 1], (6.0 - p[1]) / d[..., 1])):
            ok = (t > 0) & (t < best)
            best[ok], kind[ok] = t[ok], k
    hit = p + d * best[..., None]
    img = np.select([kind == 0, kind <= 2, kind == 3], [208.0, 190.0, 172.0], 80.0)
    x, y, z = hit[..., 0], hit[..., 1], hit[..., 2]
    front, floor = kind == 0, kind == 3
    img[front & (y < 0.43)] = 150.0
    for lo, hi in ((0.43, 0.48), (1.755, 1.805)):
        img[front & (y >= lo) & (y <= hi)] = 95.0
    texture = 5.0 * np.sin(2 * np.pi * (x / 0.07 + 0.3 * np.sin(z)))  # planks along the court
    img[floor] += texture[floor]
    h = court.LINE_M / 2
    lines = ((np.abs(z - court.SHORT_Z) <= h) | ((np.abs(x - court.HALF_X) <= h) & (z >= court.SHORT_Z))
             | ((np.abs(z - court.BOX_BACK_Z) <= h)
                & ((x <= court.BOX_INNER_X + h) | (x >= court.W - court.BOX_INNER_X - h)))
             | ((np.abs(x - court.BOX_INNER_X) <= h) & (z >= court.SHORT_Z) & (z <= court.BOX_BACK_Z + h))
             | ((np.abs(x - (court.W - court.BOX_INNER_X)) <= h) & (z >= court.SHORT_Z) & (z <= court.BOX_BACK_Z + h)))
    img[floor & lines] = 110.0
    img = img.astype(np.float32)
    for _ in range(8):  # old ball marks on the floor and walls: still, so the background keeps them
        c = cam.project(np.array([[rng.uniform(0.3, 6.1), 0.0, rng.uniform(1.0, 8.0)]]))[0]
        if np.all(np.isfinite(c)):
            cv2.circle(img, (int(c[0]), int(c[1])), 2, 120.0, -1)
    return img


def _player(cam: Camera, centre: np.ndarray) -> tuple[np.ndarray, float] | None:
    """The player's outline (polygon pixels) and depth, standing at floor point centre."""
    pts = []
    for y, half in ((0.0, 0.25), (0.9, 0.22), (1.4, 0.24), (1.75, 0.11)):
        pts.append(centre + [-half, y, 0.0])
    for y, half in ((1.75, 0.11), (1.4, 0.24), (0.9, 0.22), (0.0, 0.25)):
        pts.append(centre + [half, y, 0.0])
    X = np.array(pts)
    if np.any(cam.depth(X) < 0.5):
        return None
    return cam.project(X), float(cam.depth(centre[None, :] + [0.0, 1.0, 0.0])[0])


def make_scene(seed: int, fps: float, *, player: bool = True, flicker: bool = True) -> Scene:
    """One synthetic drive (module doc)."""
    import cv2

    rng = np.random.default_rng(seed)
    f = focal_from_fov(W_PX, H_PX, rng.uniform(60.0, 70.0))
    C = np.array([rng.uniform(3.0, 5.6), rng.uniform(1.25, 1.7), rng.uniform(9.3, 9.7)])
    R = look_at(C, np.array([rng.uniform(2.6, 3.8), 0.0, rng.uniform(2.6, 4.4)]), rng.uniform(-2.0, 2.0))
    cam = Camera(f, (W_PX - 1) / 2.0, (H_PX - 1) / 2.0, R, C, W_PX, H_PX)
    side = rng.random() < 0.7
    wall = np.array([rng.uniform(3.6, 6.0) if side else rng.uniform(0.6, 5.8), rng.uniform(0.7, 2.2), 0.0])
    aim = np.array([rng.uniform(4.6, 6.1) if side else rng.uniform(0.4, 6.0), BALL_DIAMETER_M / 2,
                    rng.uniform(4.6, 8.8)])
    if rng.random() < AIM_IN_VIEW_P:  # aim where the camera sees the floor (most drives; the rest anywhere)
        for _ in range(40):
            if bool(cam.in_frame(aim[None, :], 40.0)[0]):
                break
            aim = np.array([rng.uniform(0.4, 6.0), BALL_DIAMETER_M / 2, rng.uniform(4.0, 8.8)])
    T = rng.uniform(0.35, 0.75)
    g = np.array([0.0, -GRAVITY, 0.0])
    v0 = (aim - wall - 0.5 * g * T * T) / T
    ts, ps, tb, pb = fly(wall, v0, rng, 2.5)
    t_wall = 5.0 + rng.uniform(0.0, 1.0 / fps)  # on the audio clock
    t0 = t_wall - 4.0 / fps
    n = int(math.ceil((tb + AFTER_S + 4.0 / fps) * fps))
    t = t0 + np.arange(n) / fps
    expo = rng.uniform(0.3, 1.0) / fps
    bg = court_image(cam, rng)
    noise_sd = rng.uniform(1.0, 3.0)
    bank = rng.normal(0.0, noise_sd, (12, H_PX, W_PX)).astype(np.float32)
    amp = rng.uniform(0.0, 0.04) if flicker else 0.0
    rows = np.arange(H_PX, dtype=np.float32)[:, None]
    p_start = np.array([rng.uniform(1.0, 5.4), 0.0, rng.uniform(3.8, 7.0)])
    p_vel = np.array([rng.uniform(-1.5, 1.5), 0.0, rng.uniform(-0.6, 0.6)])
    frames = np.zeros((n, H_PX, W_PX), np.uint8)
    seen = np.zeros(n, bool)
    r_ball = BALL_DIAMETER_M / 2
    for i, ti in enumerate(t):
        img = bg.copy()
        sub = ti + (np.arange(SUBSAMPLES) + 0.5) / SUBSAMPLES * expo - t_wall
        live = sub[(sub >= 0) & (sub <= ts[-1])]
        pl = _player(cam, p_start + p_vel * (ti - t_wall)) if player else None
        patch, mid, mid_r = None, None, 0.0
        if live.size:
            X = np.stack([np.interp(live, ts, ps[:, j]) for j in range(3)], axis=1)
            uv, z = cam.project(X), cam.depth(X)
            good = np.isfinite(uv).all(axis=1) & (z > 0.5)
            if good.any():
                rad = cam.f * r_ball / z[good]
                lo = np.floor((uv[good] - rad[:, None]).min(axis=0) - 2).astype(int)
                hi = np.ceil((uv[good] + rad[:, None]).max(axis=0) + 3).astype(int)
                x0, y0 = max(0, lo[0]), max(0, lo[1])
                x1, y1 = min(W_PX, hi[0]), min(H_PX, hi[1])
                j = len(X) // 2
                mid, mid_r, mid_z, mid_X = uv[j], cam.f * r_ball / z[j], float(z[j]), X[j]
                if x0 < x1 and y0 < y1:
                    yy, xx = np.mgrid[y0:y1, x0:x1] + 0.5
                    cov = np.zeros(xx.shape, np.float32)
                    for (cx, cy), rr in zip(uv[good], rad):
                        cov += np.clip(rr + 0.5 - np.hypot(xx - cx, yy - cy), 0.0, 1.0) / len(sub)
                    patch = (x0, y0, x1, y1, cov)
        player_nearer = pl is not None and mid is not None and pl[1] < mid_z
        if pl is not None and not player_nearer:
            cv2.fillPoly(img, [np.round(pl[0]).astype(np.int32)], 55.0)
        if patch is not None:
            x0, y0, x1, y1, cov = patch
            img[y0:y1, x0:x1] = img[y0:y1, x0:x1] * (1 - cov) + 30.0 * cov
        if pl is not None and player_nearer:
            cv2.fillPoly(img, [np.round(pl[0]).astype(np.int32)], 55.0)
        if mid is not None and np.all(np.isfinite(mid)):
            in_view = bool(cam.in_frame(mid_X[None, :], 2 * mid_r)[0])
            hidden = player_nearer and cv2.pointPolygonTest(
                pl[0].astype(np.float32).reshape(-1, 1, 2), (float(mid[0]), float(mid[1])), True) > -mid_r
            seen[i] = in_view and not hidden
        if amp:
            img = img * np.float32(1 + amp * math.sin(2 * math.pi * 100 * ti)) * (
                1 + 0.6 * amp * np.sin(rows / 37.0 + 9 * ti)).astype(np.float32)
        img += bank[rng.integers(0, len(bank))]
        frames[i] = np.clip(np.round(img), 0, 255).astype(np.uint8)
    t_bounce = t_wall + tb
    B = np.array([pb[0], 0.0, pb[2]])
    margin = 2 * cam.f * BALL_DIAMETER_M / max(float(cam.depth(B[None, :])[0]), 0.5)
    why = ""
    if not bool(cam.in_frame(B[None, :], margin)[0]):
        why = "bounce outside the frame"
    else:
        for side_sel in ((t >= t_bounce - fit.FIT_HALF_S) & (t < t_bounce),
                         (t >= t_bounce) & (t <= t_bounce + fit.FIT_HALF_S)):
            k = int(side_sel.sum())
            if int(seen[side_sel].sum()) < max(fit.MIN_SIDE + 1, 0.5 * k):
                why = "ball hidden or out of frame near the bounce"
                break
    heard_wall = t_wall + float(np.linalg.norm(wall - C)) / 343.0 + rng.normal(0.0, 0.0005)
    t_floor, wrong = None, False
    if rng.random() < FLOOR_SOUND_P:
        wrong = rng.random() < FLOOR_WRONG_P
        t_floor = t_bounce + float(np.linalg.norm(pb - C)) / 343.0 + rng.normal(0.0, 0.001)
        if wrong:
            t_floor += rng.uniform(0.08, 0.30)
    clicks = make_clicks(cam, rng)
    clock = FrameClock(t=t, fps=float(fps), source="synthetic (MOCK)")
    return Scene(cam, float(fps), frames, clock, t_wall, heard_wall, t_bounce, (float(pb[0]), float(pb[2])),
                 why == "", why, t_floor, wrong, clicks, seed)


def make_clicks(cam: Camera, rng: np.random.Generator) -> dict[str, Any]:
    """A floor_px block: every named court point in the frame, with CLICK_NOISE_PX of click error."""
    out: dict[str, Any] = {}
    for name, X in court.POINTS.items():
        Xa = np.array([X], float)
        if bool(cam.in_frame(Xa, 4.0)[0]):
            uv = cam.project(Xa)[0] + rng.normal(0.0, CLICK_NOISE_PX, 2)
            out[name] = [round(float(uv[0]), 2), round(float(uv[1]), 2)]
    return out


def reader_for(frames: np.ndarray):
    """A reader with measure.wall_point.read_windows' shape over frames held in memory."""
    def read(_clip: Any, windows: list[tuple[int, int]], _n: int) -> Iterator[tuple[int, np.ndarray, np.ndarray]]:
        for k, (a, b) in enumerate(windows):
            a, b = max(0, a), min(frames.shape[0] - 1, b)
            yield k, np.arange(a, b + 1), frames[a:b + 1]
    return read
