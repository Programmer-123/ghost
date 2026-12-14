"""One clip's 3D world: fusion.synth's forehand placed on a court, a racket in the hand, a ball, a camera. Owner: aryan.

The body is fusion.synth's (imported, never copied): its swing file frame (hip-centred, y up, z away from the phone)
is turned into court coordinates (physics/ball.py: x from the left wall, y up, z from the front wall) by a half
turn about the vertical, so the phone at the back wall looks along the swing file's z. The hips move with
fusion.synth's own "shift" and "drop" curves over feet that stay planted. The player is placed so the racket's
sweet spot at contact sits over the hitting spot. The racket is rigid with the forearm (fusion.synth's forearm
frame); at contact it points at the forehand side wall, tilted and turned by ASSUMED angles, face to the front
wall. The ball comes in to the sweet spot, and after contact leaves partly along the racket head's path at
physics/ball.py's 1.31 x head speed. Contact is t = 0; frame k is exposed around
t_k = (k - c) / fps + phase, with |phase| < half a frame, so frame c is the frame nearest contact.

Every array here is MOCK. Looks are drawn from a LookRanges (settings.py) by their own random stream, so the same
seed under two looks gives the same swing.
"""

from __future__ import annotations

import colorsys
from dataclasses import dataclass, fields

import numpy as np

from fusion.config import L_ANKLE, L_HIP, L_SH, L_WR, R_ANKLE, R_HIP, R_SH, R_WR, SLOT, SOLVED
from fusion.synth import Motion, SynthConfig, make_motion
from physics.ball import COURT_WIDTH_M, GRAVITY
from synthview.camera import Camera, look_at
from synthview.settings import COLOURS, LookRanges, RenderSettings

SWING_TO_COURT = np.diag([-1.0, 1.0, -1.0])  # a half turn about y: swing z (towards the front wall) is court -z
WRIST_SLOT = SLOT[R_WR]  # the hitting wrist: synthview renders right-handers only (see the doc's limits)


class SceneError(ValueError):
    """A clip that can't be built from these settings."""


@dataclass(frozen=True)
class Look:
    """One clip's drawn look: every LookRanges field as one value, plus colours."""

    values: dict[str, float]
    floor_bgr: tuple[float, float, float]
    wall_bgr: tuple[float, float, float]
    line_bgr: tuple[float, float, float]
    shirt_bgr: tuple[float, float, float]
    shorts_bgr: tuple[float, float, float]
    skin_bgr: tuple[float, float, float]
    shoe_bgr: tuple[float, float, float]
    racket_bgr: tuple[float, float, float]
    ball_bgr: tuple[float, float, float]

    def __getitem__(self, name: str) -> float:
        return self.values[name]


def _hsv(h: float, s: float, v: float) -> tuple[float, float, float]:
    r, g, b = colorsys.hsv_to_rgb((h % 360.0) / 360.0, min(max(s, 0.0), 1.0), min(max(v, 0.0), 1.0))
    return (255.0 * b, 255.0 * g, 255.0 * r)


SKIN_LIGHT = np.array(COLOURS.skin_light_bgr)  # BGR (settings.ColourDraws, ASSUMED, no source)
SKIN_DARK = np.array(COLOURS.skin_dark_bgr)


def draw_look(rng: np.random.Generator, ranges: LookRanges) -> Look:
    """One look from the ranges. The order of draws is fixed, so a seed always gives the same look."""
    vals: dict[str, float] = {}
    for f in fields(ranges):
        if f.name == "name":
            continue
        lo, hi = getattr(ranges, f.name)
        vals[f.name] = float(rng.uniform(lo, hi)) if hi > lo else float(lo)
    u = lambda lo, hi: float(rng.uniform(lo, hi))  # noqa: E731
    floor = _hsv(vals["floor_hue"], vals["floor_sat"], vals["floor_val"])
    c = COLOURS  # the order of the draws below is fixed: changing it changes every look
    wall = _hsv(u(*c.wall_hue), vals["wall_sat"], vals["wall_val"])
    line = _hsv(vals["line_hue"], u(*c.line_sat), vals["line_val"])
    shirt = _hsv(u(*c.shirt_hue), u(*c.shirt_sat), vals["shirt_val"])
    shorts = _hsv(u(*c.shorts_hue), u(*c.shorts_sat), u(*c.shorts_val))
    skin = tuple(float(v) for v in SKIN_LIGHT + vals["skin_tone"] * (SKIN_DARK - SKIN_LIGHT))
    shoe = _hsv(u(*c.shoe_hue), u(*c.shoe_sat), u(*c.shoe_val))
    racket = _hsv(u(*c.racket_hue), u(*c.racket_sat), u(*c.racket_val))
    ball = _hsv(0.0, 0.0, u(*c.ball_val))
    return Look(values=vals, floor_bgr=floor, wall_bgr=wall, line_bgr=line, shirt_bgr=shirt, shorts_bgr=shorts,
                skin_bgr=skin, shoe_bgr=shoe, racket_bgr=racket, ball_bgr=ball)  # type: ignore[arg-type]


@dataclass(frozen=True)
class Scene:
    """Everything needed to draw one clip and to know its truth."""

    seed: int
    look: Look
    look_name: str
    motion: Motion
    camera: Camera
    base: np.ndarray  # (3,) court position of the swing file's origin before the hips move
    heading_rot: np.ndarray  # (3, 3) fusion.synth's heading, in the swing file's frame
    racket_local: np.ndarray  # (2, 3) the racket's direction and face normal in the forearm's own axes
    contact_frame: int
    phase_s: float
    exposure_s: float
    v_in: np.ndarray  # (3,) court m/s, the ball before contact
    v_out: np.ndarray  # (3,) after contact
    contact_point: np.ndarray  # (3,) the sweet spot at t = 0, court
    render: RenderSettings

    @property
    def frame_times(self) -> np.ndarray:
        """Each frame's exposure centre, seconds from contact."""
        k = np.arange(self.render.n_frames)
        return (k - self.contact_frame) / self.render.fps + self.phase_s

    # ---- the body, the racket and the ball at any times (court coordinates) -------------------------------

    def _hip_offset(self, t: np.ndarray) -> np.ndarray:
        shift, drop = self.motion.angle("shift", t), self.motion.angle("drop", t)
        centre = shift[..., None] * np.array([0.0, 0.0, 1.0]) - drop[..., None] * np.array([0.0, 1.0, 0.0])
        return (centre @ self.heading_rot.T) @ SWING_TO_COURT.T

    def landmarks(self, t: np.ndarray) -> np.ndarray:
        """All 33 landmarks (..., 33, 3) in court coordinates."""
        t = np.asarray(t, dtype=float)
        L = self.motion.landmarks(t) @ SWING_TO_COURT.T
        return L + self.base + self._hip_offset(t)[..., None, :]

    def joints(self, t: np.ndarray) -> np.ndarray:
        """The 12 solved joints (..., 12, 3) in court coordinates, SOLVED order."""
        return self.landmarks(t)[..., list(SOLVED), :]

    def racket(self, t: np.ndarray) -> dict[str, np.ndarray]:
        """Racket points (court): hand, butt, throat, head centre, the head's two axes, and the tip."""
        t = np.asarray(t, dtype=float)
        F = SWING_TO_COURT @ self.motion.forearm_R(t)  # columns e1 (elbow to wrist), e2 (thumb side), e3
        e1 = F[..., :, 0]
        d = F @ self.racket_local[0]
        across = np.cross(d, F @ self.racket_local[1])
        wrist = self.landmarks(t)[..., R_WR, :]
        r = self.render
        hand = wrist + r.hand_from_wrist_m * e1
        butt = hand - r.hand_from_butt_m * d
        throat = butt + r.throat_m * d
        half_len = 0.5 * (r.racket_length_m - r.throat_m)
        centre = throat + half_len * d
        return {"hand": hand, "butt": butt, "throat": throat, "centre": centre, "along": d * half_len,
                "across": across * (0.5 * r.head_width_m), "tip": centre + half_len * d}

    def ball(self, t: np.ndarray) -> np.ndarray:
        """The ball's centre (..., 3): coming in before contact, leaving after."""
        t = np.asarray(t, dtype=float)[..., None]
        g = np.array([0.0, -GRAVITY, 0.0])
        v = np.where(t < 0.0, self.v_in, self.v_out)
        return self.contact_point + v * t + 0.5 * g * t * t


def _heading_rot(motion: Motion) -> np.ndarray:
    c, s = np.cos(motion.heading), np.sin(motion.heading)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])  # rotation about y, as fusion.synth's _rot


def make_scene(seed: int, ranges: LookRanges, render: RenderSettings = RenderSettings()) -> Scene:
    """One clip's scene. The motion, the look and the timing each draw from their own stream of the seed."""
    motion = make_motion(np.random.default_rng([seed, 0]), SynthConfig(hand="R", extras=True))
    look = draw_look(np.random.default_rng([seed, 1]), ranges)
    rng = np.random.default_rng([seed, 2])
    if not 0 <= render.contact_lo < render.contact_hi <= render.n_frames:
        raise SceneError("the contact frame range must sit inside the clip")
    contact = int(rng.integers(render.contact_lo, render.contact_hi))
    phase = float(rng.uniform(-0.49, 0.49)) / render.fps
    heading = _heading_rot(motion)
    # Place the player: feet planted on the floor, the sweet spot at contact over the hitting spot.
    feet_y = float(np.min(motion.joints(np.array([-0.3]))[0][[SLOT[L_ANKLE], SLOT[R_ANKLE]], 1]))
    base = np.array([0.0, render.ankle_above_floor_m - feet_y, 0.0])
    # The racket is rigid with the forearm. At contact it points towards the forehand side wall (+x), tilted and
    # turned by the look's ASSUMED angles, with its face towards the front wall.
    tilt, yaw = np.radians(look["racket_tilt_deg"]), np.radians(look["racket_yaw_deg"])
    d0 = np.array([np.cos(tilt) * np.cos(yaw), np.sin(tilt), -np.cos(tilt) * np.sin(yaw)])
    n0 = np.array([0.0, 0.0, -1.0]) - d0[2] * d0
    n0 /= np.linalg.norm(n0)
    F0 = SWING_TO_COURT @ motion.forearm_R(np.zeros(1))[0]
    local = np.stack([F0.T @ d0, F0.T @ n0])
    draft = Scene(seed=seed, look=look, look_name=ranges.name, motion=motion, camera=_dummy_camera(render),
                  base=base, heading_rot=heading, racket_local=local, contact_frame=contact,
                  phase_s=phase, exposure_s=look["exposure_s"], v_in=np.zeros(3), v_out=np.zeros(3),
                  contact_point=np.zeros(3), render=render)
    sweet0 = draft.racket(np.zeros(1))["centre"][0]
    spot = np.array([COURT_WIDTH_M - look["spot_from_fh_wall_m"], 0.0, look["spot_from_front_m"]])
    base = base + np.array([spot[0] - sweet0[0], 0.0, spot[2] - sweet0[2]])
    draft = _with(draft, base=base)
    rk = draft.racket(np.array([-0.002, 0.0, 0.002]))
    contact_point = rk["centre"][1]
    head_v = (rk["centre"][2] - rk["centre"][0]) / 0.004
    speed_out = float(np.clip(render.ball_speed_ratio * np.linalg.norm(head_v), *render.ball_out_speed_clip))
    aim = np.array([rng.uniform(*render.ball_out_aim_x), rng.uniform(*render.ball_out_aim_y), -1.0])
    aim /= np.linalg.norm(aim)
    hv = head_v / max(np.linalg.norm(head_v), 1e-9)
    out_dir = render.ball_out_head_share * hv + (1.0 - render.ball_out_head_share) * aim
    out_dir[2] = min(out_dir[2], -0.5)  # always towards the front wall
    out_dir /= np.linalg.norm(out_dir)
    in_dir = np.array([rng.uniform(*render.ball_in_dir_x), rng.uniform(*render.ball_in_dir_y), 1.0])
    in_dir /= np.linalg.norm(in_dir)
    v_in = float(rng.uniform(*render.ball_in_speed)) * in_dir
    # The camera at the back wall, aimed at the player's middle with a small jitter.
    eye = np.array([COURT_WIDTH_M - look["cam_from_fh_wall_m"], look["cam_height_m"], look["cam_from_front_m"]])
    mid_body = draft.joints(np.zeros(1))[0][[SLOT[L_SH], SLOT[R_SH], SLOT[L_HIP], SLOT[R_HIP]]].mean(axis=0)
    target = mid_body + np.array([0.0, -render.aim_below_mid_body_m, 0.0])
    jy, jp = np.radians(look["aim_jitter_deg"]), np.radians(float(rng.uniform(*_jitter(ranges))))
    target = eye + _turn(target - eye, jy, jp)
    R, t = look_at(eye, target, np.radians(look["roll_deg"]))
    f = render.focal_ref_px * render.width / render.focal_ref_width * look["focal_scale"]
    cam = Camera(fx=f, fy=f, cx=render.width / 2.0, cy=render.height / 2.0, R=R, t=t, k1=look["k1"], k2=0.0,
                 width=render.width, height=render.height)
    return _with(draft, camera=cam, v_in=v_in, v_out=speed_out * out_dir, contact_point=contact_point)


def _jitter(ranges: LookRanges) -> tuple[float, float]:
    lo, hi = ranges.aim_jitter_deg
    return (lo, hi) if hi > lo else (lo, lo + 1e-12)


def _turn(v: np.ndarray, yaw: float, pitch: float) -> np.ndarray:
    cy, sy, cp, sp = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch)
    Ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]])
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]])
    return Ry @ Rx @ v


def _dummy_camera(render: RenderSettings) -> Camera:
    R, t = look_at(np.array([3.2, 1.3, 9.5]), np.array([3.2, 1.0, 5.0]))
    return Camera(fx=466.7, fy=466.7, cx=render.width / 2, cy=render.height / 2, R=R, t=t,
                  width=render.width, height=render.height)


def _with(scene: Scene, **kw: object) -> Scene:
    from dataclasses import replace

    return replace(scene, **kw)


__all__ = ["Look", "Scene", "SceneError", "SWING_TO_COURT", "WRIST_SLOT", "draw_look", "make_scene"]
