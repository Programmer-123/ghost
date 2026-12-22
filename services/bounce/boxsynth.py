"""The MOCK box world: 40-ball sets of straight drives at a taped floor box, filmed by one phone. Owner: aryan.

Everything here is synthetic and MOCK. Every size, share and rate below is ASSUMED, fixed before the registered run.

The court (court_image): front wall with its tin and service line, both side walls, a wooden floor with planks and
painted lines, old ball marks, and the coach's box marked by tape at its 4 corners (L-shaped marks TAPE_LEG_M long and
TAPE_W_M wide along both edges, light on the floor; the corner of the box is the tape's outer corner). The tape is put
down off the plan by up to the world's tape_err_m (the wall corners stay at the nick, and the near corners touch the
service box's back line, off it by line_tape_sd_m): the box is where the tape is.
Pixel convention: integer pixel coordinates are pixel centres, as bounce's camera projects (bounce's own synth.py is
half a pixel off, its limit 12; this world is not).

A set (make_set): one phone placement (the recommended Setup, moved by the world's tripod and aim errors, with a lens
field of view drawn round its ASSUMED value), one taped box, 40 balls. Each ball (make_ball) is one of:
- drive: off the front wall 0.15 to 2 m from the forehand wall, 0.9 to 2.3 m up, aimed at a floor point drawn round
  the box (the world's landing mean, from the forehand wall and from the box's middle, and sd), reached in 0.45 to
  0.8 s without drag, then flown WITH drag (physics/ball.py's constants), so the found bounce is never the aimed one;
- side_first: a drive aimed into the forehand side wall, so it meets the side wall before the floor;
- tin: off the tin (0.15 to 0.45 m up), slow, first bounce 0.8 to 3 m from the front wall;
- out: off the front wall above the out line, long, first bounce deep or off the back wall first.
Side walls and the back wall return the ball with a coefficient of SIDE_E across and SIDE_KEEP along. The truth is
the simulated first floor bounce after the front wall (after any side or back wall). IN when it lands inside the
taped box (its outer corners).

The player: a dark standing body (a vertical cylinder BODY_R_M round, BODY_H_M tall) at the straight drive's usual
hitting spot when the ball is struck (1.1 to 1.8 m from the forehand wall, 7.5 to 8.7 m from the front wall), who
after a reaction delay walks to the T at the world's speed and stays there (in a messy world some players linger at
the spot until after the bounce). The racket and arms are not drawn. A ball sample nearer the lens than the body is
drawn over it, a farther one is hidden.

Sounds (set_audio): per ball, the drop feed's bounce, the racket, the front wall, any side wall touch, the floor
bounce and any back wall touch, each heard at the lens after its travel (acoustic.synth's impact), with the next ball
SPACING_S later. Frames (Renderer, set_clock, set_reader): the whole set on one clock at the set's frame rate,
drawn on demand for the windows the finder asks for, with the ball in play from its wall moment to the end of its
flight (its motion blur as SUBSAMPLES over the exposure), its player, mains flicker with rolling shutter bands and
sensor noise. The ball on its way to the front wall is not drawn: the finder never looks before the wall moment.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from bounce import court
from bounce.boxfile import CORNERS, BoxFile, PlanBox, plan_box
from bounce.camera import Camera, aim, focal_from_fov
from physics.ball import AIR_DENSITY, BALL_DIAMETER_M, BALL_MASS_KG, DRAG_COEFF, GRAVITY

R_BALL = BALL_DIAMETER_M / 2
K_DRAG = 0.5 * AIR_DENSITY * DRAG_COEFF * math.pi * R_BALL ** 2 / BALL_MASS_KG
SIM_DT = 1.0 / 4000.0
SUBSAMPLES = 6
AFTER_S = 0.30
FLOOR_COR = (0.35, 0.50)
FLOOR_KEEP = (0.70, 0.85)
SIDE_E = (0.45, 0.65)
SIDE_KEEP = (0.80, 0.92)
BODY_R_M, BODY_H_M = 0.22, 1.75
T_SPOT = (court.HALF_X, court.SHORT_Z)  # the T, court x and z
SPACING_S = (3.5, 5.5)  # one ball's hit to the next ball's hit
HIDE_WINDOW_S = (-0.15, 0.05)  # the track the finder needs round the bounce (P2 counts a ball hidden in it)
TAPE_W_M, TAPE_LEG_M = 0.05, 0.25
OUT_LINE_M = court.OUT_M
GREY = {"front": 208.0, "side": 190.0, "back": 190.0, "floor": 172.0, "ceiling": 80.0, "tin": 150.0, "line": 110.0,
        "tape": 232.0, "ball": 30.0, "player": 55.0, "mark": 120.0}


@dataclass(frozen=True)
class World:
    name: str
    tin_p: float
    out_p: float
    side_first_p: float
    land_mean: tuple[float, float]  # the aim: from the forehand wall, and from the box's middle towards the back
    land_sd: tuple[float, float]
    delay_s: tuple[float, float]
    speed_mps: tuple[float, float]
    linger_p: float
    noise_sd: tuple[float, float]
    flicker: tuple[float, float]
    expo: tuple[float, float]  # exposure as a share of the frame interval
    click_sd_px: float
    edge_clicks: int
    aim_err_deg: float
    pos_err_m: float
    hfov_sd_deg: float
    marks: int
    tape_err_m: float
    phone_tape_sd_m: float  # the coach's tape measure of the lens's place (box.yaml phone), per axis
    line_tape_sd_m: float  # the near side's tape against the service box's back line, front to back


# PR #195 moved the box 0.69 m deeper before any bar run; the MOCK player aims at the box, so the aim's front-back
# mean is now from the box's middle (it was 7.25 and 7.1 m from the front wall: 0.05 and -0.10 from the old box's).
TIDY = World("tidy", tin_p=0.025, out_p=0.015, side_first_p=0.10, land_mean=(0.45, 0.05), land_sd=(0.30, 0.75),
             delay_s=(0.15, 0.40), speed_mps=(2.0, 3.0), linger_p=0.0, noise_sd=(1.0, 2.5), flicker=(0.0, 0.03),
             expo=(0.3, 0.8), click_sd_px=1.5, edge_clicks=3, aim_err_deg=1.5, pos_err_m=0.05, hfov_sd_deg=1.0,
             marks=8, tape_err_m=0.01, phone_tape_sd_m=0.03, line_tape_sd_m=0.003)
MESSY = World("messy", tin_p=0.075, out_p=0.05, side_first_p=0.25, land_mean=(0.55, -0.10), land_sd=(0.45, 1.10),
              delay_s=(0.20, 0.80), speed_mps=(1.4, 2.6), linger_p=0.15, noise_sd=(2.0, 4.0), flicker=(0.02, 0.06),
              expo=(0.5, 1.0), click_sd_px=2.5, edge_clicks=3, aim_err_deg=3.0, pos_err_m=0.15, hfov_sd_deg=2.0,
              marks=20, tape_err_m=0.03, phone_tape_sd_m=0.06, line_tape_sd_m=0.01)
WORLDS = {"tidy": TIDY, "messy": MESSY}


@dataclass(frozen=True)
class Setup:
    """One phone placement: from the forehand side wall, from the front wall, lens height, turn (right of square to
    the front wall, towards the forehand wall for a right-hander) and tilt (negative = down), the lens's ASSUMED field
    of view, frame and rate."""

    from_forehand_wall_m: float
    from_front_wall_m: float
    height_m: float
    yaw_deg: float
    pitch_deg: float
    hfov_deg: float = 70.0
    width: int = 1920
    height: int = 1080
    fps: float = 240.0
    lens: str = "1x"

    def words(self) -> str:
        turn = (f"facing the back wall, turned {180 - self.yaw_deg:g} deg towards the forehand side wall"
                if abs(self.yaw_deg) > 90 else f"turned {self.yaw_deg:g} deg from the front wall towards the forehand "
                                                "side wall")
        return (f"{self.lens} lens, {self.width} x {self.height} at {self.fps:g} fps; lens "
                f"{self.from_forehand_wall_m:g} m from the forehand side wall, {self.from_front_wall_m:g} m from the "
                f"front wall, {self.height_m:g} m up, {turn}, tilted {-self.pitch_deg:g} deg down")


# The recommended placement (boxplace.py's search and rule on PR #195's box, fixed before the MOCK bar run): 1080p
# 240 fps Slo-mo on the 1x lens; the lens 3.2 m from the forehand side wall (the court's middle), 3.2 m from the front
# wall, 1.7 m up, facing the back wall and turned 27 deg towards the forehand side wall, tilted 17 deg down: aimed at
# the standard box's centre. (On the old 6.2 to 8.2 m box it was 2.6 m from the front wall, turned 30, tilted 18.)
RECOMMENDED = Setup(3.2, 3.2, 1.7, 153.0, -17.0, 70.0, 1920, 1080, 240.0, "1x")


def camera_for(s: Setup, hand: str = "right") -> Camera:
    x = court.W - s.from_forehand_wall_m if hand == "right" else s.from_forehand_wall_m
    yaw = s.yaw_deg if hand == "right" else -s.yaw_deg
    f = focal_from_fov(s.width, s.height, s.hfov_deg)
    return Camera(f, (s.width - 1) / 2.0, (s.height - 1) / 2.0, aim(yaw, s.pitch_deg), np.array(
        [x, s.height_m, s.from_front_wall_m]), s.width, s.height)


# ---- flights -------------------------------------------------------------------------------------------------------


@dataclass
class Flight:
    kind: str
    t: np.ndarray  # s from the ball leaving the front wall
    p: np.ndarray  # (n, 3) ball centre, court coordinates
    t_bounce: float
    bounce: np.ndarray  # the ball's centre at its first floor touch-down
    wall_point: np.ndarray
    side_t: list[float] = field(default_factory=list)  # side wall touches before the first bounce
    back_t: list[float] = field(default_factory=list)


def _accel(v: np.ndarray) -> np.ndarray:
    return np.array([0.0, -GRAVITY, 0.0]) - K_DRAG * np.linalg.norm(v) * v


def fly(p: np.ndarray, v: np.ndarray, rng: np.random.Generator, after_s: float = AFTER_S,
        t_max: float = 3.0) -> tuple[np.ndarray, np.ndarray, float, np.ndarray, list[float], list[float]]:
    """The ball from the front wall (t = 0) with drag, side walls, the back wall and the floor, until after_s past its
    first floor bounce. Returns (times, positions, bounce time, bounce point, side touches, back touches)."""
    r = R_BALL
    ts, ps = [0.0], [p.copy()]
    t, tb, pb = 0.0, math.nan, p.copy()
    side: list[float] = []
    back: list[float] = []
    p, v = p.astype(float).copy(), v.astype(float).copy()
    while t < t_max:
        vm = v + 0.5 * SIM_DT * _accel(v)
        pn = p + SIM_DT * vm
        vn = v + SIM_DT * _accel(vm)
        hit = None
        if math.isnan(tb) and pn[1] <= r:
            hit = ("floor", (p[1] - r) / (p[1] - pn[1]))
        for name, k, lim, sign in (("right", 0, court.W - r, 1), ("left", 0, r, -1), ("back", 2, court.L - r, 1)):
            if sign * (pn[k] - lim) > 0 and sign * (p[k] - lim) <= 0:
                s = (lim - p[k]) / (pn[k] - p[k])
                if hit is None or s < hit[1]:
                    hit = (name, s)
        if hit is None:
            p, v, t = pn, vn, t + SIM_DT
            ts.append(t)
            ps.append(p.copy())
            continue
        name, s = hit
        pc, vc = p + s * (pn - p), v + s * (vn - v)
        if name == "floor":
            e, keep = rng.uniform(*FLOOR_COR), rng.uniform(*FLOOR_KEEP)
            vc = np.array([keep * vc[0], -e * vc[1], keep * vc[2]])
            tb, pb = t + s * SIM_DT, pc.copy()
            t_max = min(t_max, tb + after_s)
        elif name in ("right", "left"):
            e, keep = rng.uniform(*SIDE_E), rng.uniform(*SIDE_KEEP)
            vc = np.array([-e * vc[0], keep * vc[1], keep * vc[2]])
            if math.isnan(tb):
                side.append(t + s * SIM_DT)
        else:
            e, keep = rng.uniform(*SIDE_E), rng.uniform(*SIDE_KEEP)
            vc = np.array([keep * vc[0], keep * vc[1], -e * vc[2]])
            back.append(t + s * SIM_DT)
        rest = SIM_DT * (1 - s)
        p, v, t = pc + vc * rest, vc, t + SIM_DT
        ts.append(t)
        ps.append(p.copy())
    return np.array(ts), np.array(ps), tb, pb, side, back


def _launch(rng: np.random.Generator, wall: np.ndarray, aim_pt: np.ndarray, T: float) -> np.ndarray:
    g = np.array([0.0, -GRAVITY, 0.0])
    return (aim_pt - wall - 0.5 * g * T * T) / T


def make_flight(rng: np.random.Generator, world: World, plan: PlanBox, after_s: float = AFTER_S) -> Flight:
    """One ball off the front wall (module doc), in court coordinates."""
    u = rng.random()
    kind = ("tin" if u < world.tin_p else "out" if u < world.tin_p + world.out_p else
            "side_first" if u < world.tin_p + world.out_p + world.side_first_p else "drive")
    xc = plan.x_court
    for _ in range(50):
        if kind == "tin":
            wall = np.array([xc(float(np.clip(rng.normal(0.7, 0.3), 0.1, 2.5))), rng.uniform(0.15, 0.45), R_BALL])
            aim_pt = np.array([xc(float(np.clip(rng.normal(0.6, 0.3), 0.05, 2.5))), R_BALL, rng.uniform(0.8, 3.0)])
            T = rng.uniform(0.25, 0.45)
        elif kind == "out":
            wall = np.array([xc(float(np.clip(rng.normal(0.9, 0.3), 0.1, 2.5))), rng.uniform(OUT_LINE_M + 0.03, 5.2),
                             R_BALL])
            aim_pt = np.array([xc(float(np.clip(rng.normal(0.7, 0.4), 0.05, 3.0))), R_BALL, rng.uniform(8.6, 10.4)])
            T = rng.uniform(0.9, 1.3)
        else:
            wall = np.array([xc(float(np.clip(rng.normal(0.8, 0.25), 0.15, 2.0))), rng.uniform(0.9, 2.3), R_BALL])
            if kind == "side_first":
                ax = rng.uniform(-0.7, -0.05)
            else:
                ax = float(np.clip(rng.normal(world.land_mean[0], world.land_sd[0]), 0.03, 3.2))
            mid = 0.5 * (plan.near_m + plan.far_m)
            az = float(np.clip(rng.normal(mid + world.land_mean[1], world.land_sd[1]), 4.5, 9.4))
            aim_pt = np.array([xc(ax), R_BALL, az])
            T = rng.uniform(0.45, 0.80)
        v0 = _launch(rng, wall, aim_pt, T)
        ts, ps, tb, pb, side, back = fly(wall, v0, rng, after_s=after_s)
        if math.isfinite(tb):
            return Flight(kind, ts, ps, tb, pb, wall, side, back)
    raise RuntimeError("no flight reached the floor")  # never on these ranges


# ---- the player ----------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Player:
    spot: tuple[float, float]  # court x, z at the hit
    t_hit: float  # s, on the ball's clock (the front wall is 0)
    delay_s: float
    speed_mps: float
    target: tuple[float, float]
    linger_until: float | None  # stays at the spot until this time (a messy world's lingering player)

    def at(self, t: float) -> np.ndarray:
        s = np.array(self.spot)
        if self.linger_until is not None and t < self.linger_until:
            return s
        t0 = self.t_hit + self.delay_s if self.linger_until is None else self.linger_until
        if t <= t0:
            return s
        d = np.array(self.target) - s
        n = float(np.linalg.norm(d))
        step = min(n, self.speed_mps * (t - t0))
        return s + (d / n) * step if n > 0 else s


def make_player(rng: np.random.Generator, world: World, plan: PlanBox, t_hit: float, t_bounce: float) -> Player:
    spot = (plan.x_court(rng.uniform(1.1, 1.8)), rng.uniform(7.5, 8.7))
    target = (T_SPOT[0] + rng.normal(0.0, 0.2), T_SPOT[1] + rng.normal(0.0, 0.2))
    linger = t_bounce + 0.3 if rng.random() < world.linger_p else None
    return Player(spot, t_hit, rng.uniform(*world.delay_s), rng.uniform(*world.speed_mps), target, linger)


def body_points(centre_xz: np.ndarray, n: int = 16) -> np.ndarray:
    a = np.linspace(0.0, 2 * math.pi, n, endpoint=False)
    ring = np.c_[centre_xz[0] + BODY_R_M * np.cos(a), np.zeros(n), centre_xz[1] + BODY_R_M * np.sin(a)]
    top = ring.copy()
    top[:, 1] = BODY_H_M
    return np.r_[ring, top]


def body_hull(cam: Camera, centre_xz: np.ndarray) -> tuple[np.ndarray, float] | None:
    """The body's outline in the image (convex hull, pixels) and its depth, or None when it is behind the lens."""
    import cv2

    X = body_points(np.asarray(centre_xz, float))
    if np.any(cam.depth(X) < 0.3):
        return None
    uv = cam.project(X).astype(np.float32)
    hull = cv2.convexHull(uv.reshape(-1, 1, 2)).reshape(-1, 2)
    mid = np.array([[centre_xz[0], 0.5 * BODY_H_M, centre_xz[1]]])
    return hull, float(np.linalg.norm(mid[0] - cam.C))


def hidden_by(cam: Camera, centre_xz: np.ndarray, X: np.ndarray, margin_px: float = 0.0) -> bool:
    """Whether the body at centre_xz hides court point X (nearer the lens, and over X's image)."""
    import cv2

    got = body_hull(cam, centre_xz)
    if got is None:
        return False
    hull, d_body = got
    if d_body >= float(np.linalg.norm(np.asarray(X, float) - cam.C)):
        return False
    q = cam.project(np.asarray(X, float)[None, :])[0]
    if not np.all(np.isfinite(q)):
        return False
    return cv2.pointPolygonTest(hull.reshape(-1, 1, 2), (float(q[0]), float(q[1])), True) >= -margin_px


def hidden_near(cam: Camera, f: Flight, pl: Player, step_s: float = 0.01) -> bool:
    """Whether the body hides the ball at any time in HIDE_WINDOW_S round its first bounce (every step_s)."""
    for dt in np.arange(HIDE_WINDOW_S[0], HIDE_WINDOW_S[1] + 1e-9, step_s):
        t = float(np.clip(f.t_bounce + dt, 0.0, f.t[-1]))
        X = np.array([np.interp(t, f.t, f.p[:, j]) for j in range(3)])
        if bool(cam.in_frame(X[None, :], 0.0)[0]) and hidden_by(cam, pl.at(t), X):
            return True
    return False


# ---- a set ---------------------------------------------------------------------------------------------------------


@dataclass
class Ball:
    k: int
    flight: Flight
    player: Player
    t_wall: float  # the ball leaves the front wall, on the set's audio clock
    t_hit: float
    contact: np.ndarray
    truth_in: bool
    truth_edge_m: float  # signed distance to the nearest open edge of the taped box (+ inside)
    hidden: bool  # the player hides the bounce point at the bounce
    in_view: bool  # the bounce point is in the frame
    seed: int
    hidden_near: bool = False  # the player hides the ball at some time in HIDE_WINDOW_S round the bounce


@dataclass
class BoxSet:
    seed: int
    world: World
    setup: Setup
    cam: Camera  # the true camera
    plan: PlanBox
    tape_xz: dict[str, np.ndarray]  # the taped corners on court, court x and z
    box: BoxFile  # the clicked box file (MOCK)
    court_clicks: dict[str, Any]
    balls: list[Ball]
    fps: float
    expo_s: float
    noise_sd: float
    flicker: float
    mark_seed: int


def tape_corners(rng: np.random.Generator, world: World, plan: PlanBox) -> dict[str, np.ndarray]:
    out = {}
    for k, X in plan.corners_court().items():
        dx = 0.0 if k.startswith("wall") else rng.normal(0.0, world.tape_err_m)
        on_line = k.endswith("near") and plan.near_on_line
        out[k] = np.array([X[0] + dx, X[2] + rng.normal(0.0, world.line_tape_sd_m if on_line else world.tape_err_m)])
    return out


def edge_to_box(xz: np.ndarray, tape: dict[str, np.ndarray], plan: PlanBox) -> tuple[bool, float]:
    """(inside the taped box, signed distance to its nearest open edge: + inside) for a court floor point. The
    wall side (wall_near to wall_far) is the side wall: never an open edge."""
    poly = np.array([tape[k] for k in CORNERS])
    p = np.asarray(xz, float)
    edges = [(poly[i], poly[(i + 1) % 4]) for i in range(4)]
    sgn = [(b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]) for a, b in edges]
    inside = all(s >= 0 for s in sgn) or all(s <= 0 for s in sgn)

    def seg(a: np.ndarray, b: np.ndarray) -> float:
        ab = b - a
        t = float(np.clip(np.dot(p - a, ab) / np.dot(ab, ab), 0.0, 1.0))
        return float(np.linalg.norm(p - (a + t * ab)))

    d = min(seg(a, b) for a, b in edges[1:])  # edges[0] is the wall side
    return bool(inside), (d if inside else -d)


def make_set(seed: int, world: World, setup: Setup, n_balls: int = 40, hand: str = "right",
             size: str = "standard") -> BoxSet:
    """One 40-ball set (module doc). Deterministic in seed."""
    from bounce.synth import make_clicks

    rng = np.random.default_rng(seed)
    plan = plan_box("straight-drive", size, hand)
    placed = replace(setup, from_forehand_wall_m=setup.from_forehand_wall_m + rng.normal(0, world.pos_err_m),
                     from_front_wall_m=min(9.6, setup.from_front_wall_m + rng.normal(0, world.pos_err_m)),
                     height_m=setup.height_m + rng.normal(0, 0.5 * world.pos_err_m),
                     yaw_deg=setup.yaw_deg + rng.normal(0, world.aim_err_deg),
                     pitch_deg=setup.pitch_deg + rng.normal(0, world.aim_err_deg),
                     hfov_deg=setup.hfov_deg + rng.normal(0, world.hfov_sd_deg))
    cam = camera_for(placed, hand)
    tape = tape_corners(rng, world, plan)
    corners_px = {k: cam.project(np.array([[v[0], 0.0, v[1]]]))[0] + rng.normal(0, world.click_sd_px, 2)
                  for k, v in tape.items()}
    a, b = plan.wall_line_court()
    zs = [z for z in np.linspace(4.0, 9.6, 15) if bool(cam.in_frame(np.array([[a[0], 0.0, z]]), 30.0)[0])]
    pick = [zs[int(round(i))] for i in np.linspace(0, len(zs) - 1, world.edge_clicks)] if len(zs) >= 2 else []
    edge = [cam.project(np.array([[a[0], 0.0, z]]))[0] + rng.normal(0, world.click_sd_px, 2) for z in pick]
    line_px = []
    if plan.near_on_line:  # the painted line's back edge, side wall to the service box's inner line
        a, b = plan.near_line_court()
        xs = [x for x in np.linspace(a[0], b[0], 15)[1:-1]
              if bool(cam.in_frame(np.array([[x, 0.0, a[2]]]), 30.0)[0])]
        pk = [xs[int(round(i))] for i in np.linspace(0, len(xs) - 1, world.edge_clicks)] if len(xs) >= 2 else []
        line_px = [cam.project(np.array([[x, 0.0, a[2]]]))[0] + rng.normal(0, world.click_sd_px, 2) for x in pk]
    meas = np.random.default_rng([seed, 23]).normal(0.0, world.phone_tape_sd_m, 3)
    phone = {"from_forehand_wall_m": round(placed.from_forehand_wall_m + meas[0], 2),
             "from_front_wall_m": round(placed.from_front_wall_m + meas[1], 2),
             "height_m": round(placed.height_m + meas[2], 2)}
    box = BoxFile(plan, corners_px, (setup.width, setup.height), edge, lens=setup.lens, feed="drop",
                  phone=phone, clip=f"mock-{world.name}-{seed}", frame=0,
                  provenance={"source": "MOCK synthetic box world (bounce.boxsynth)", "clicked_by": "MOCK"},
                  mock=True, near_line_px=line_px)
    clicks = make_clicks(cam, rng)
    balls: list[Ball] = []
    t = 3.0
    for k in range(n_balls):
        fl_ = make_flight(rng, world, plan)
        contact = np.array([plan.x_court(rng.uniform(0.4, 1.0)), rng.uniform(0.3, 0.9), rng.uniform(7.2, 8.6)])
        flight_in = float(np.linalg.norm(fl_.wall_point - contact)) / rng.uniform(18.0, 28.0)
        t_hit = t
        t_wall = t_hit + flight_in
        pl = make_player(rng, world, plan, -flight_in, fl_.t_bounce)
        inside, dist = edge_to_box(fl_.bounce[[0, 2]], tape, plan)
        X = fl_.bounce
        hid = hidden_by(cam, pl.at(fl_.t_bounce), X)
        view = bool(cam.in_frame(X[None, :], 2.0)[0])
        balls.append(Ball(k, fl_, pl, t_wall, t_hit, contact, inside, dist, hid, view, seed,
                          hidden_near(cam, fl_, pl)))
        t = t_hit + rng.uniform(*SPACING_S)
    return BoxSet(seed, world, placed, cam, plan, tape, box, clicks, balls, setup.fps,
                  rng.uniform(*world.expo) / setup.fps, rng.uniform(*world.noise_sd), rng.uniform(*world.flicker),
                  int(rng.integers(0, 2 ** 31)))


# ---- sounds --------------------------------------------------------------------------------------------------------


def sound_events(bs: BoxSet, c: float = 343.0) -> tuple[list[float], list[float], list[dict[str, Any]]]:
    """(times heard, levels, what each is) for the whole set (module doc)."""
    rng = np.random.default_rng(bs.seed + 7)
    C = bs.cam.C
    times, levels, what = [], [], []

    def add(t: float, X: np.ndarray, lv: float, kind: str, k: int) -> None:
        times.append(t + float(np.linalg.norm(np.asarray(X, float) - C)) / c)
        levels.append(lv)
        what.append({"ball": k, "kind": kind})

    for b in bs.balls:
        f = b.flight
        add(b.t_hit - rng.uniform(0.35, 0.6), np.array([b.player.spot[0], 0.0, b.player.spot[1]]),
            rng.uniform(0.05, 0.09), "feed bounce", b.k)
        add(b.t_hit, b.contact, rng.uniform(0.35, 0.5), "racket", b.k)
        add(b.t_wall, f.wall_point, rng.uniform(0.3, 0.45) if f.kind == "tin" else rng.uniform(0.2, 0.35), "wall",
            b.k)
        for ts in f.side_t:
            add(b.t_wall + ts, f.p[int(np.searchsorted(f.t, ts))], rng.uniform(0.08, 0.18), "side wall", b.k)
        add(b.t_wall + f.t_bounce, f.bounce, rng.uniform(0.08, 0.15), "floor", b.k)
        for ts in f.back_t:
            add(b.t_wall + ts, f.p[min(len(f.t) - 1, int(np.searchsorted(f.t, ts)))], rng.uniform(0.12, 0.25),
                "back wall", b.k)
    return times, levels, what


def set_audio(bs: BoxSet, rate: int = 48000) -> Any:
    from acoustic.synth import court_audio

    times, levels, _ = sound_events(bs)
    return court_audio(times, levels, duration_s=max(times) + 2.0, rate=rate, seed=bs.seed + 11)


# ---- frames --------------------------------------------------------------------------------------------------------


def court_image(bs: BoxSet) -> np.ndarray:
    """The empty court with the taped box as grey levels (float32), integer pixel coordinates at pixel centres."""
    import cv2

    cam = bs.cam
    rng = np.random.default_rng(bs.mark_seed)
    u, v = np.meshgrid(np.arange(cam.width, dtype=np.float64), np.arange(cam.height, dtype=np.float64))
    d = np.stack([(u - cam.cx) / cam.f, (v - cam.cy) / cam.f, np.ones_like(u)], axis=-1) @ cam.R
    p = cam.C
    best = np.full(u.shape, np.inf)
    kind = np.zeros(u.shape, int)
    with np.errstate(divide="ignore", invalid="ignore"):
        planes = ((0.0 - p[2]) / d[..., 2], (0.0 - p[0]) / d[..., 0], (court.W - p[0]) / d[..., 0],
                  (0.0 - p[1]) / d[..., 1], (6.0 - p[1]) / d[..., 1], (court.L - p[2]) / d[..., 2])
        for k, t in enumerate(planes):
            ok = (t > 0) & (t < best)
            best[ok], kind[ok] = t[ok], k
    hit = p + d * best[..., None]
    img = np.select([kind == 0, (kind == 1) | (kind == 2), kind == 3, kind == 5],
                    [GREY["front"], GREY["side"], GREY["floor"], GREY["back"]], GREY["ceiling"])
    x, y, z = hit[..., 0], hit[..., 1], hit[..., 2]
    front, floor = kind == 0, kind == 3
    img[front & (y < 0.43)] = GREY["tin"]
    for lo, hi in ((0.43, 0.48), (1.755, 1.805), (OUT_LINE_M - 0.05, OUT_LINE_M)):
        img[front & (y >= lo) & (y <= hi)] = 95.0
    img[floor] += (5.0 * np.sin(2 * np.pi * (x / 0.07 + 0.3 * np.sin(z))))[floor]
    h = court.LINE_M / 2
    lines = ((np.abs(z - court.SHORT_Z) <= h) | ((np.abs(x - court.HALF_X) <= h) & (z >= court.SHORT_Z))
             | ((np.abs(z - court.BOX_BACK_Z) <= h)
                & ((x <= court.BOX_INNER_X + h) | (x >= court.W - court.BOX_INNER_X - h)))
             | ((np.abs(x - court.BOX_INNER_X) <= h) & (z >= court.SHORT_Z) & (z <= court.BOX_BACK_Z + h))
             | ((np.abs(x - (court.W - court.BOX_INNER_X)) <= h) & (z >= court.SHORT_Z) & (z <= court.BOX_BACK_Z + h)))
    img[floor & lines] = GREY["line"]
    img[floor & tape_mask(bs, x, z)] = GREY["tape"]
    img = img.astype(np.float32)
    for _ in range(bs.world.marks):
        c = cam.project(np.array([[rng.uniform(0.3, 6.1), 0.0, rng.uniform(1.0, 9.5)]]))[0]
        if np.all(np.isfinite(c)) and 0 <= c[0] < cam.width and 0 <= c[1] < cam.height:
            cv2.circle(img, (int(round(c[0])), int(round(c[1]))), 2, GREY["mark"], -1)
    return img


def tape_mask(bs: BoxSet, x: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Floor points under the corner tape: L marks inside the box from each taped corner along both edges."""
    out = np.zeros(x.shape, bool)
    tape = bs.tape_xz
    for i, k in enumerate(CORNERS):
        c = tape[k]
        for j in (i - 1, i + 1):
            o = tape[CORNERS[j % 4]]
            e = (o - c) / np.linalg.norm(o - c)
            n = np.array([-e[1], e[0]])
            centre = np.mean([tape[q] for q in CORNERS], axis=0)
            if np.dot(centre - c, n) < 0:
                n = -n
            a = (x - c[0]) * e[0] + (z - c[1]) * e[1]
            b = (x - c[0]) * n[0] + (z - c[1]) * n[1]
            out |= (a >= 0) & (a <= TAPE_LEG_M) & (b >= 0) & (b <= TAPE_W_M)
    return out


def ball_window(bs: BoxSet, k: int) -> tuple[np.ndarray, float]:
    """(frame times on the set's clock, the first frame's phase) for ball k."""
    b = bs.balls[k]
    rng = np.random.default_rng(bs.seed * 1000 + k + 5)
    t0 = b.t_wall - 4.0 / bs.fps + rng.uniform(0.0, 1.0 / bs.fps)
    n = int(math.ceil((b.flight.t_bounce + AFTER_S + 4.0 / bs.fps) * bs.fps))
    return t0 + np.arange(n) / bs.fps, t0


class Renderer:
    """One set's frames, ball by ball. The empty court and a bank of noise frames are made once per set."""

    def __init__(self, bs: BoxSet):
        self.bs = bs
        self.bg = court_image(bs)
        rng = np.random.default_rng(bs.seed + 3)
        self.bank = rng.normal(0.0, bs.noise_sd, (8, bs.cam.height, bs.cam.width)).astype(np.float32)
        self.rows = np.arange(bs.cam.height, dtype=np.float32)[:, None]

    def frames(self, k: int) -> tuple[np.ndarray, np.ndarray]:
        """(times, frames n x h x w uint8) of ball k alone (module doc)."""
        t, _ = ball_window(self.bs, k)
        rng = np.random.default_rng(self.bs.seed * 1000 + k + 9)
        return t, np.stack([self.frame_at(float(ti), k, rng) for ti in t])

    def ball_at(self, ti: float) -> int:
        """The ball in play at time ti: the last one struck before ti + 1 s (or the first)."""
        hits = [b.t_hit for b in self.bs.balls]
        return max(0, int(np.searchsorted(hits, ti + 1.0, side="right")) - 1)

    def frame_at(self, ti: float, k: int, rng: np.random.Generator) -> np.ndarray:
        """One frame at time ti with ball k (and its player) in it, uint8."""
        import cv2

        bs, b = self.bs, self.bs.balls[k]
        cam, f = bs.cam, b.flight
        img = self.bg + self.bank[int(rng.integers(0, len(self.bank)))]
        sub = ti + (np.arange(SUBSAMPLES) + 0.5) / SUBSAMPLES * bs.expo_s - b.t_wall
        live = sub[(sub >= 0) & (sub <= f.t[-1])]
        body = body_hull(cam, b.player.at(ti - b.t_wall))
        patch, mid_d = None, math.inf
        if live.size:
            X = np.stack([np.interp(live, f.t, f.p[:, j]) for j in range(3)], axis=1)
            uv, z = cam.project(X), cam.depth(X)
            good = np.isfinite(uv).all(axis=1) & (z > 0.3)
            if good.any():
                rad = cam.f * R_BALL / z[good]
                lo = np.floor((uv[good] - rad[:, None]).min(axis=0) - 2).astype(int)
                hi = np.ceil((uv[good] + rad[:, None]).max(axis=0) + 3).astype(int)
                x0, y0 = max(0, lo[0]), max(0, lo[1])
                x1, y1 = min(cam.width, hi[0]), min(cam.height, hi[1])
                mid_d = float(np.linalg.norm(X[len(X) // 2] - cam.C))
                if x0 < x1 and y0 < y1:
                    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
                    cov = np.zeros(xx.shape, np.float32)
                    for (cx, cy), rr in zip(uv[good], rad):
                        cov += np.clip(rr + 0.5 - np.hypot(xx - cx, yy - cy), 0.0, 1.0) / len(sub)
                    patch = (x0, y0, x1, y1, cov)
        body_first = body is not None and body[1] < mid_d
        if body is not None and not body_first:
            cv2.fillPoly(img, [np.round(body[0]).astype(np.int32)], GREY["player"])
        if patch is not None:
            x0, y0, x1, y1, cov = patch
            img[y0:y1, x0:x1] = img[y0:y1, x0:x1] * (1 - cov) + GREY["ball"] * cov
        if body is not None and body_first:
            cv2.fillPoly(img, [np.round(body[0]).astype(np.int32)], GREY["player"])
        if bs.flicker:
            g = (1 + bs.flicker * math.sin(2 * math.pi * 100 * ti)) * (
                1 + 0.6 * bs.flicker * np.sin(self.rows / 37.0 + 9 * ti))
            img *= g.astype(np.float32)
        np.clip(img + 0.5, 0, 255, out=img)
        return img.astype(np.uint8)


def set_clock(bs: BoxSet) -> Any:
    """The whole set's frame clock (measure.frames.FrameClock, source MOCK): every frame from 0 to 2 s after the last
    ball's bounce, the first frame at a random phase."""
    from measure.frames import FrameClock

    rng = np.random.default_rng(bs.seed + 13)
    last = bs.balls[-1]
    n = int(math.ceil((last.t_wall + last.flight.t_bounce + 2.0) * bs.fps))
    return FrameClock(t=rng.uniform(0.0, 1.0 / bs.fps) + np.arange(n) / bs.fps, fps=float(bs.fps),
                      source="MOCK boxsynth set clock")


def set_reader(r: Renderer, clock: Any) -> Any:
    """A reader with measure.wall_point.read_windows' shape that draws the set's frames on demand."""
    def read(_clip: Any, windows: list[tuple[int, int]], _n: int) -> Any:
        for w, (a, b) in enumerate(windows):
            a, b = max(0, int(a)), min(int(clock.t.size) - 1, int(b))
            idx = np.arange(a, b + 1)
            rng = np.random.default_rng([r.bs.seed, a, 17])
            yield w, idx, np.stack([r.frame_at(float(clock.t[i]), r.ball_at(float(clock.t[i])), rng)
                                    for i in idx]) if idx.size else np.zeros((0, r.bs.cam.height, r.bs.cam.width),
                                                                              np.uint8)
    return read


def reader_for(frames: np.ndarray) -> Any:
    from bounce.synth import reader_for as rf

    return rf(frames)
