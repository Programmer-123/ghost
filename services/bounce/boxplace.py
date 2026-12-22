"""Where to put the phone to count a straight drive's floor box (PREDICTED, bars P1 to P3). Owner: aryan.

    python -m bounce.boxplace            (the search and the target page's two spots, printed)

Everything here is PREDICTED: bounce's pinhole camera (no lens distortion), an iPhone 17's ASSUMED lens fields of
view (boxmap.LENS_HFOV: 1x about 70 deg, 0.5x about 106 deg across a 16:9 frame) and the MOCK box world's balls and
players (boxsynth.py). It judges a phone placement on the coach page's standard box (PR #195: 0 to 1.0 m from the
forehand side wall, 7.14 to 8.64 m from the front wall), and on the big box (1.4 m wide, to 9.24 m) for the frame,
so the coach can change the size without moving the phone:

- P1, the frame: all 4 corners of the box at least MARGIN_PX inside the frame, with the tripod's aim off by up to
  AIM_SLOP_DEG either way (turn and tilt); and the ball (40 mm) at least BALL_MIN_PX across at the box corner farthest
  from the lens. The same on the big box is P1 big.
- P2, the player: the share of MOCK balls that the player's body hides from the lens at some moment from 0.15 s
  before their first bounce to 0.05 s after it (boxsynth.hidden_near: the track the finder needs round the bounce;
  the player stands at the usual straight-drive hitting spot when the ball is struck, then walks to the T), over
  P2_SETS sets of 40 balls per world.
- P3, the ball's flight: the MOCK balls flown on to FLIGHT_AFTER_S past their first bounce (so off the back wall
  too), every 0.25 ms, and the closest any comes to the lens; a placement passes when no more than P3_MAX_SHARE of
  balls come within P3_CLEAR_M, and the lens is at least REACH_M (racket, arm and a step, ASSUMED) from every
  hitting spot and from the T.
- Then the map's grain: cm of floor per pixel at the box's far corners (along and across), smaller is better.
Before PR #195 the search ran on the old box (6.2 to 8.2 m; recommended then: 3.2 m from the forehand wall, 2.6 m
from the front wall, 1.7 m up, turned 150 deg, tilted 18 deg down). The box moved before any bar run, so the search
and the rule were run again on the new box; the old result is kept in BOXCOUNT.md.

The search: tripod against the back wall (the lens LENS_FROM_BACK_M in front of it), along the backhand side wall, or
in the front court looking back at the box; lens 1.3 to 1.7 m up (a normal tripod; ASSUMED), aimed at the standard
box's centre or at the big box's centre; 1080p 240 fps on the 1x lens, 4K 60 fps on the 0.5x lens and 1080p 240 fps
on the 0.5x lens. The rule, fixed before the MOCK bar run:
1. The mode is 1080p 240 fps Slo-mo on the 1x lens (MODE). On dev seeds (not the bar run's), at one back-wall spot,
   the finder's sd at 4K 60 fps on the 0.5x lens was about twice that at 1080p 240 fps (2.0 and 4.8 cm against 0.9
   and 1.6 cm, across and along), with the same grain; 1080p 240 fps on the 0.5x lens fails P1 (the ball is under
   6 px) at most spots.
2. Of the placements passing P1, P1 big, P2 and P3 in that mode: a hidden share up to HIDDEN_OK first, then the
   finest grain.
Found on the way (dev seeds): from every back-wall spot clear of the racket the player, walking from the hitting spot
to the T, crosses the line of sight to the box in the 0.15 s before the bounce for 39 to 67 % of the MOCK balls
(boxsynth.hidden_near), and the finder loses many of those tracks (3 of 12 balls on dev seeds at one such spot).
A lens in the front court that looks back at the box sees the box past the player, who is behind it or off to the
side.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from bounce import boxsynth as bx
from bounce import court
from bounce.boxfile import plan_box
from bounce.boxmap import LENS_HFOV

MARGIN_PX = 20.0  # app/ghost/target/shots.ts MARGIN_PX
AIM_SLOP_DEG = 2.0  # the coach's aim, either way. ASSUMED
BALL_MIN_PX = 6.0
BALL_D_M = 0.040
P2_SETS = 10
P2_MAX = 0.20
FLIGHT_AFTER_S = 1.5
P3_CLEAR_M = 1.5  # a ball in usual play this close to the phone is too close. ASSUMED
P3_MAX_SHARE = 0.002
REACH_M = 2.0  # racket 0.69 m, arm 0.7 m and a step, from a hitting spot or the T. ASSUMED
LENS_FROM_BACK_M = 0.30  # a tripod's legs against the back wall. ASSUMED
HIDDEN_OK = 0.05  # a hidden share up to this is as good as none
SEED0 = 4100  # the placement search's MOCK seeds (not the bar run's)
MODES = (("1x", 1920, 1080, 240.0), ("0.5x", 3840, 2160, 60.0), ("0.5x", 1920, 1080, 240.0))
MODE = MODES[0]  # the recommended mode (module doc: the finder's sd at 4K 60 fps was twice that at 1080p 240 fps)


@dataclass
class Judged:
    setup: bx.Setup
    margin_px: float  # the worst corner's inset over the aim slop (standard box)
    margin_big_px: float
    ball_px: float  # at the farthest corner
    ball_big_px: float  # at the big box's farthest corner
    hidden: dict[str, float]  # world -> share
    out_of_view: dict[str, float]
    clear_m: float  # the closest any flight came to the lens
    near_share: float  # share of flights within P3_CLEAR_M
    reach_m: float  # lens to the nearest hitting spot
    grain_cm: tuple[float, float]  # (along, across) cm per pixel at the worst far corner

    @property
    def p1(self) -> bool:
        return self.margin_px >= MARGIN_PX and self.ball_px >= BALL_MIN_PX

    @property
    def p1_big(self) -> bool:
        return self.margin_big_px >= MARGIN_PX and self.ball_big_px >= BALL_MIN_PX

    @property
    def p2(self) -> bool:
        return max(self.hidden.values()) <= P2_MAX

    @property
    def p3(self) -> bool:
        return self.near_share <= P3_MAX_SHARE and self.reach_m >= REACH_M

    def row(self) -> dict[str, Any]:
        s = self.setup
        return {"setup": s.words(), "lens": s.lens, "frame": f"{s.width}x{s.height}@{s.fps:g}",
                "fh_m": s.from_forehand_wall_m, "front_m": s.from_front_wall_m, "h_m": s.height_m,
                "yaw_deg": s.yaw_deg, "pitch_deg": s.pitch_deg, "P1": self.p1, "margin_px": round(self.margin_px, 1),
                "P1_big": self.p1_big, "margin_big_px": round(self.margin_big_px, 1),
                "ball_px": round(self.ball_px, 1), "ball_big_px": round(self.ball_big_px, 1), "P2": self.p2,
                "hidden": {k: round(v, 3) for k, v in self.hidden.items()},
                "out_of_view": {k: round(v, 3) for k, v in self.out_of_view.items()}, "P3": self.p3,
                "closest_flight_m": round(self.clear_m, 2), "flights_within_clear": round(self.near_share, 4),
                "reach_m": round(self.reach_m, 2), "grain_cm_along_across": [round(v, 2) for v in self.grain_cm]}


def aimed(fh: float, front: float, h: float, lens: str, w: int, hgt: int, fps: float,
          hand: str = "right", size: str = "standard") -> bx.Setup:
    """A setup aimed at a box's centre (turn and tilt rounded to whole degrees, as a coach sets them)."""
    plan = plan_box("straight-drive", size, hand)
    tx, tz = 0.5 * (plan.lo_m + plan.hi_m), 0.5 * (plan.near_m + plan.far_m)
    C = np.array([court.W - fh, h, front])
    T = np.array([court.W - tx, 0.0, tz])
    d = (T - C) / np.linalg.norm(T - C)
    yaw = math.degrees(math.atan2(d[0], -d[2]))
    pitch = math.degrees(math.asin(d[1]))
    return bx.Setup(fh, front, h, float(round(yaw)), float(round(pitch)), LENS_HFOV[lens], w, hgt, fps, lens)


def corners_xyz(size: str, hand: str = "right") -> np.ndarray:
    return np.array(list(plan_box("straight-drive", size, hand).corners_court().values()))


def margin(setup: bx.Setup, size: str, slop: float = AIM_SLOP_DEG) -> float:
    X = corners_xyz(size)
    worst = math.inf
    for dy in (-slop, 0.0, slop):
        for dp in (-slop, 0.0, slop):
            cam = bx.camera_for(replace(setup, yaw_deg=setup.yaw_deg + dy, pitch_deg=setup.pitch_deg + dp))
            if np.any(cam.depth(X) < 0.3):
                return -math.inf
            uv = cam.project(X)
            m = np.min(np.c_[uv[:, 0], cam.width - 1 - uv[:, 0], uv[:, 1], cam.height - 1 - uv[:, 1]])
            worst = min(worst, float(m))
    return worst


def grain(setup: bx.Setup) -> tuple[float, float]:
    """(along, across) cm of floor per pixel, the worst over the standard box's corners."""
    cam = bx.camera_for(setup)
    X = corners_xyz("standard")
    uv = cam.project(X)
    worst = [0.0, 0.0]
    for q in uv:
        P = cam.on_plane(np.array([q, q + [1, 0], q + [0, 1]]), 0.0)
        du, dv = P[1] - P[0], P[2] - P[0]
        J = np.array([[du[0], dv[0]], [du[2], dv[2]]])  # rows court x, z; columns u, v
        sx = math.hypot(J[0, 0], J[0, 1])
        sz = math.hypot(J[1, 0], J[1, 1])
        worst = [max(worst[0], 100 * sz), max(worst[1], 100 * sx)]
    return worst[0], worst[1]


def ball_px(setup: bx.Setup, size: str = "standard") -> float:
    cam = bx.camera_for(setup)
    return float(cam.f * BALL_D_M / np.max(cam.depth(corners_xyz(size))))


def mock_balls(n_sets: int = P2_SETS) -> dict[str, list[bx.Ball]]:
    """The MOCK balls and players P2 is judged on, per world (the same for every placement)."""
    ref = aimed(3.2, court.L - LENS_FROM_BACK_M, 1.5, "1x", 1920, 1080, 240.0)
    return {name: [b for s in range(n_sets)
                   for b in bx.make_set(SEED0 + 100 * (name == "messy") + s, world, ref).balls]
            for name, world in bx.WORLDS.items()}


def p2(setup: bx.Setup, balls: dict[str, list[bx.Ball]]) -> tuple[dict[str, float], dict[str, float]]:
    cam = bx.camera_for(setup)
    hidden, out = {}, {}
    for name, bl in balls.items():
        view = [bool(cam.in_frame(b.flight.bounce[None, :], 2.0)[0]) for b in bl]
        hid = [v and bx.hidden_near(cam, b.flight, b.player) for b, v in zip(bl, view)]
        hidden[name], out[name] = float(np.mean(hid)), 1.0 - float(np.mean(view))
    return hidden, out


def flights(n: int = 400, seed: int = SEED0 + 7) -> list[np.ndarray]:
    """MOCK ball paths (both worlds): the drive from the racket to the front wall (a straight line), then on to
    FLIGHT_AFTER_S past the first bounce, sampled every 0.25 ms (court x, y, z)."""
    out = []
    plan = plan_box("straight-drive", "standard", "right")
    for name, world in bx.WORLDS.items():
        rng = np.random.default_rng(seed + (name == "messy"))
        for _ in range(n // 2):
            f = bx.make_flight(rng, world, plan, after_s=FLIGHT_AFTER_S)
            contact = np.array([plan.x_court(rng.uniform(0.4, 1.0)), rng.uniform(0.3, 0.9), rng.uniform(7.2, 8.6)])
            out.append(np.r_[np.linspace(contact, f.wall_point, 200), f.p])  # the drive to the wall, then on
    return out


def p3(setup: bx.Setup, paths: list[np.ndarray]) -> tuple[float, float, float]:
    C = bx.camera_for(setup).C
    d = np.array([float(np.min(np.linalg.norm(p - C, axis=1))) for p in paths])
    spots = [(court.W - fh, z) for fh in (1.1, 1.8) for z in (7.5, 8.7)] + [bx.T_SPOT]
    reach = min(math.hypot(C[0] - x, C[2] - z) for x, z in spots)
    return float(d.min()), float(np.mean(d < P3_CLEAR_M)), reach


def judge(setup: bx.Setup, paths: list[np.ndarray], balls: dict[str, list[bx.Ball]]) -> Judged:
    hid, out = p2(setup, balls)
    clear, near, reach = p3(setup, paths)
    return Judged(setup, margin(setup, "standard"), margin(setup, "big"), ball_px(setup), ball_px(setup, "big"), hid,
                  out, clear, near, reach, grain(setup))


def candidates() -> list[bx.Setup]:
    out = []
    back = court.L - LENS_FROM_BACK_M
    for lens, w, h, fps in MODES:
        for size in ("standard", "big"):
            for hgt in (1.3, 1.5, 1.7):
                for fh in (2.0, 2.6, 3.2, 3.8, 4.4, 5.0, 5.6):
                    out.append(aimed(fh, back, hgt, lens, w, h, fps, size=size))
                for front in (7.0, 8.0, 9.0):  # along the backhand side wall
                    out.append(aimed(court.W - LENS_FROM_BACK_M, front, hgt, lens, w, h, fps, size=size))
                for front in (0.6, 1.2, 2.0, 2.6, 3.2):  # in the front court, looking back at the box
                    for fh in (2.6, 3.2, 3.8, 4.4, 5.0, 5.8):
                        out.append(aimed(fh, front, hgt, lens, w, h, fps, size=size))
    seen, uniq = set(), []
    for c in out:  # the two aims round to the same turn and tilt at some spots
        if c not in seen:
            seen.add(c)
            uniq.append(c)
    return uniq


def target_spots() -> list[bx.Setup]:
    """The target page's two spots (app/ghost/target/shots.ts SPOTS), both 0.5x 4K: copied numbers."""
    return [bx.Setup(3.2, 9.6, 2.3, 0.0, -35.0, 106.0, 3840, 2160, 60.0, "0.5x"),
            bx.Setup(5.2, 8.5, 2.2, 38.0, -36.0, 106.0, 3840, 2160, 60.0, "0.5x")]


def best(judged: list[Judged]) -> Judged | None:
    ok = [j for j in judged if j.p1 and j.p1_big and j.p2 and j.p3 and j.setup.lens == MODE[0]
          and j.setup.fps == MODE[3]]
    if not ok:
        return None
    return min(ok, key=rank)


def rank(j: Judged) -> tuple[bool, float]:
    """The rule (module doc): a hidden share over HIDDEN_OK last, then the coarsest grain of the two."""
    return max(j.hidden.values()) > HIDDEN_OK, max(j.grain_cm)


def main() -> int:
    paths, balls = flights(), mock_balls()
    print("PREDICTED placement (bounce.boxplace): pinhole, ASSUMED lens fields of view, MOCK balls and players")
    print("the target page's spots:")
    for s in target_spots():
        print("  ", judge(s, paths, balls).row())
    rows = []
    for s in candidates():
        j = judge(s, paths, balls)
        rows.append(j)
        r = j.row()
        print(f"  {r['frame']:>14} {r['lens']:>4} fh {r['fh_m']:.1f} front {r['front_m']:.2f} h {r['h_m']:.1f} "
              f"yaw {r['yaw_deg']:+.0f} pitch {r['pitch_deg']:+.0f}: P1 {r['P1']} (margin {r['margin_px']}, ball "
              f"{r['ball_px']} px) P1 big {r['P1_big']} (margin {r['margin_big_px']}, ball {r['ball_big_px']} px) "
              f"P2 {r['P2']} {r['hidden']} P3 {r['P3']} (closest {r['closest_flight_m']} m, reach {r['reach_m']} m) "
              f"grain {r['grain_cm_along_across']}")
    top = [j for j in rows if j.p1 and j.p1_big and j.p2 and j.p3]
    top.sort(key=rank)
    print("passing P1, P1 big, P2 and P3, best first:")
    for j in top[:8]:
        print("  ", j.row())
    b = best(rows)
    print("recommended:", b.row() if b else None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
