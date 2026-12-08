"""Draw one synthetic back-wall clip in memory, with its exact truth (all MOCK). Owner: aryan.

    render_clip(seed, ranges, render) -> Clip     frames (n, H, W, 3) uint8 BGR, plus Truth

Per frame: the court (floor, front and side walls, red lines) is drawn once per clip; the body (capsules around
fusion.synth's joints), the racket and the ball are drawn far to near at several moments across the exposure and
averaged (motion blur, box shutter); then lighting (gain, warmth, vignette), sensor noise and JPEG compression.
Every drawn point comes from Camera.project, the same function that writes the 2D truth.

Truth per frame: the 12 joints in 3D (court coordinates) and their 2D projections at the exposure's centre; per
clip: the contact frame and the hitting wrist's 2D point at the contact frame's exposure centre. Nothing is
written to disk here.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from fusion.config import (L_ANKLE, L_EL, L_HIP, L_KNEE, L_SH, L_WR, R_ANKLE, R_EL, R_HIP, R_KNEE, R_SH, R_WR,
                          SLOT)
from physics.ball import BACK_OUT_M, COURT_LENGTH_M, COURT_WIDTH_M, FRONT_OUT_M, SHORT_LINE_M, TIN_M
from synthview.camera import Camera, clip_frustum, subdivide
from synthview.scene import WRIST_SLOT, Scene, make_scene
from synthview.settings import LookRanges, RenderSettings

SHIFT = 4  # cv2 drawing with 4 fractional bits: points land within 1/16 px of where they are projected
SCALE = float(1 << SHIFT)
SERVICE_LINE_M = 1.78  # acoustic/geometry.py (front-wall service line)
SUB_PER_EXPOSURE = 1920.0  # moments drawn per second of exposure: 4 at 1/480 s, 8 at 1/240 s (at least 2)


@dataclass(frozen=True)
class Truth:
    joints3d: np.ndarray  # (n, 12, 3) court metres, SOLVED order, at each frame's exposure centre
    joints2d: np.ndarray  # (n, 12, 2) pixels
    contact_frame: int
    wrist2d: np.ndarray  # (2,) the hitting wrist at the contact frame's exposure centre
    wrist2d_t0: np.ndarray  # (2,) the hitting wrist at the moment of contact itself
    frame_times: np.ndarray  # (n,) s from contact
    label: str = "MOCK"


@dataclass(frozen=True)
class Clip:
    seed: int
    look_name: str
    frames: np.ndarray  # (n, H, W, 3) uint8 BGR
    truth: Truth
    scene: Scene
    label: str = "MOCK"


# ---- the court, drawn once per clip ----------------------------------------------------------------------

def _poly3(cam: Camera, P: np.ndarray, pieces: int = 12) -> np.ndarray | None:
    Xc = clip_frustum(cam, cam.to_camera(P))
    if len(Xc) < 3:
        return None
    return cam.project_camera(subdivide(Xc, pieces))


def _fill(img: np.ndarray, pts: np.ndarray | None, colour: tuple[float, ...], aa: bool = False) -> None:
    if pts is None:
        return
    p = np.round(pts * SCALE).astype(np.int64)
    p = np.clip(p, -(1 << 26), 1 << 26).astype(np.int32)
    cv2.fillPoly(img, [p], colour, lineType=cv2.LINE_AA if aa else cv2.LINE_8, shift=SHIFT)


def _strip(a: np.ndarray, b: np.ndarray, normal: np.ndarray, width: float) -> np.ndarray:
    """A flat line of `width` from a to b on the surface with this normal, as a 3D quad."""
    side = np.cross(b - a, normal)
    side = side / np.linalg.norm(side) * width / 2.0
    return np.array([a - side, b - side, b + side, a + side])


def background(scene: Scene) -> np.ndarray:
    """The empty court as the camera sees it (unlit BGR uint8)."""
    cam, look, r = scene.camera, scene.look, scene.render
    img = np.empty((r.height, r.width, 3), np.uint8)
    img[:] = np.array(look.wall_bgr) * 0.9
    W, L, H = COURT_WIDTH_M, COURT_LENGTH_M, r.wall_height_m
    shade = lambda c, k: tuple(float(v) * k for v in c)  # noqa: E731
    _fill(img, _poly3(cam, np.array([[0, H, 0], [W, H, 0], [W, 0, 0], [0, 0, 0]], float)), look.wall_bgr)
    _fill(img, _poly3(cam, np.array([[0, H, 0], [0, H, L], [0, 0, L], [0, 0, 0]], float)), shade(look.wall_bgr, 0.93))
    _fill(img, _poly3(cam, np.array([[W, H, 0], [W, H, L], [W, 0, L], [W, 0, 0]], float)), shade(look.wall_bgr, 0.88))
    _fill(img, _poly3(cam, np.array([[0, 0, 0], [W, 0, 0], [W, 0, L], [0, 0, L]], float)), look.floor_bgr)
    up, fwd, x = np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0])
    lines = [  # floor: short line, half-court line, service boxes; front wall: out line, service line, tin
        (np.array([0, 0.002, SHORT_LINE_M]), np.array([W, 0.002, SHORT_LINE_M]), up),
        (np.array([W / 2, 0.002, SHORT_LINE_M]), np.array([W / 2, 0.002, L]), up),
        (np.array([0, 0.002, SHORT_LINE_M + 1.6]), np.array([1.6, 0.002, SHORT_LINE_M + 1.6]), up),
        (np.array([1.6, 0.002, SHORT_LINE_M]), np.array([1.6, 0.002, SHORT_LINE_M + 1.6]), up),
        (np.array([W, 0.002, SHORT_LINE_M + 1.6]), np.array([W - 1.6, 0.002, SHORT_LINE_M + 1.6]), up),
        (np.array([W - 1.6, 0.002, SHORT_LINE_M]), np.array([W - 1.6, 0.002, SHORT_LINE_M + 1.6]), up),
        (np.array([0, FRONT_OUT_M, 0.002]), np.array([W, FRONT_OUT_M, 0.002]), fwd),
        (np.array([0, SERVICE_LINE_M, 0.002]), np.array([W, SERVICE_LINE_M, 0.002]), fwd),
        (np.array([0, TIN_M, 0.002]), np.array([W, TIN_M, 0.002]), fwd),
        (np.array([0.002, FRONT_OUT_M, 0]), np.array([0.002, BACK_OUT_M, L]), x),
        (np.array([W - 0.002, FRONT_OUT_M, 0]), np.array([W - 0.002, BACK_OUT_M, L]), -x),
    ]
    for a, b, n in lines:
        _fill(img, _poly3(cam, _strip(a.astype(float), b.astype(float), n, r.line_width_m), 8), look.line_bgr, aa=True)
    return img


# ---- the moving parts, drawn per moment ------------------------------------------------------------------

# Extra points after the 33 landmarks, then the racket's hoop.
P_SH_MID, P_HIP_MID, P_HEAD, P_SLV_L, P_SLV_R, P_THI_L, P_THI_R = 33, 34, 35, 36, 37, 38, 39
P_HEEL_L, P_HEEL_R, P_TOE_L, P_TOE_R, P_HAND, P_HAND_L, P_BUTT, P_GRIP, P_THROAT, P_BALL = range(40, 50)
N_HOOP = 20
P_HOOP = 50
N_POINTS = P_HOOP + N_HOOP


def _capsules(r: RenderSettings) -> list[tuple[int, int, float, str, str]]:
    """(point a, point b, radius m, colour, part) for every capsule of the body and racket."""
    caps = [(L_SH, L_HIP, r.r_torso_side, "shirt", "torso"), (R_SH, R_HIP, r.r_torso_side, "shirt", "torso"),
            (L_SH, R_SH, r.r_shoulder_line, "shirt", "torso"), (L_HIP, R_HIP, r.r_hip_line, "shorts", "hips"),
            (P_SH_MID, P_HIP_MID, r.r_torso, "shirt", "torso"), (P_SH_MID, P_HEAD, r.r_neck, "skin", "neck")]
    for sh, el, wr, slv in ((L_SH, L_EL, L_WR, P_SLV_L), (R_SH, R_EL, R_WR, P_SLV_R)):
        caps += [(sh, slv, r.r_upper_arm, "shirt", "upper"), (slv, el, r.r_upper_arm * 0.9, "skin", "upper"),
                 (el, wr, r.r_forearm, "skin", "fore")]
    for hip, knee, ankle, mid, heel, toe in ((L_HIP, L_KNEE, L_ANKLE, P_THI_L, P_HEEL_L, P_TOE_L),
                                            (R_HIP, R_KNEE, R_ANKLE, P_THI_R, P_HEEL_R, P_TOE_R)):
        caps += [(hip, mid, r.r_thigh, "shorts", "thigh"), (mid, knee, r.r_thigh * 0.85, "skin", "thigh"),
                 (knee, ankle, r.r_shank, "skin", "shank"), (heel, toe, r.r_foot, "shoe", "foot")]
    caps += [(P_BUTT, P_GRIP, r.r_shaft_m * 1.6, "grip", "grip"), (P_GRIP, P_THROAT, r.r_shaft_m, "racket", "shaft")]
    return caps


def _spheres(r: RenderSettings) -> list[tuple[int, float, str, str]]:
    return [(P_HEAD, r.r_head, "skin", "head"), (P_HAND, r.r_hand, "skin", "hand"),
            (P_HAND_L, r.r_hand, "skin", "hand"), (P_BALL, r.ball_radius_m, "ball", "ball")]


PART_SHADE = {"torso": 1.0, "hips": 0.95, "upper": 0.92, "fore": 0.97, "hand": 1.03, "thigh": 0.9, "shank": 0.95,
              "foot": 1.0, "head": 1.0, "neck": 0.9, "shaft": 1.0, "hoop": 1.0, "ball": 1.0, "grip": 1.0}


def points(scene: Scene, t: np.ndarray) -> np.ndarray:
    """(m, N_POINTS, 3) court points of every drawn shape at the moments t."""
    r = scene.render
    J = scene.landmarks(t)
    rk = scene.racket(t)
    P = np.empty((len(t), N_POINTS, 3))
    P[:, :33] = J
    P[:, P_SH_MID] = 0.5 * (J[:, L_SH] + J[:, R_SH])
    P[:, P_HIP_MID] = 0.5 * (J[:, L_HIP] + J[:, R_HIP])
    P[:, P_HEAD] = J[:, 0:11].mean(axis=1)
    P[:, P_SLV_L] = J[:, L_SH] + 0.45 * (J[:, L_EL] - J[:, L_SH])
    P[:, P_SLV_R] = J[:, R_SH] + 0.45 * (J[:, R_EL] - J[:, R_SH])
    P[:, P_THI_L] = J[:, L_HIP] + 0.55 * (J[:, L_KNEE] - J[:, L_HIP])
    P[:, P_THI_R] = J[:, R_HIP] + 0.55 * (J[:, R_KNEE] - J[:, R_HIP])
    down = np.array([0.0, -r.heel_toe_drop_m, 0.0])
    P[:, P_HEEL_L], P[:, P_HEEL_R] = J[:, L_ANKLE] + down, J[:, R_ANKLE] + down
    P[:, P_TOE_L], P[:, P_TOE_R] = J[:, 31] + down, J[:, 32] + down
    P[:, P_HAND] = rk["hand"]
    P[:, P_HAND_L] = J[:, [17, 19, 21]].mean(axis=1)
    P[:, P_BUTT] = rk["butt"]
    P[:, P_GRIP] = rk["butt"] + (rk["throat"] - rk["butt"]) * (0.2 / r.throat_m)
    P[:, P_THROAT] = rk["throat"]
    P[:, P_BALL] = scene.ball(t)
    ang = np.linspace(0.0, 2.0 * np.pi, N_HOOP, endpoint=False)
    P[:, P_HOOP:] = (rk["centre"][:, None, :] + np.cos(ang)[None, :, None] * rk["along"][:, None, :]
                     + np.sin(ang)[None, :, None] * rk["across"][:, None, :])
    return P


def _colours(scene: Scene) -> dict[str, tuple[float, float, float]]:
    lk = scene.look
    return {"shirt": lk.shirt_bgr, "shorts": lk.shorts_bgr, "skin": lk.skin_bgr, "shoe": lk.shoe_bgr,
            "racket": lk.racket_bgr, "ball": lk.ball_bgr, "grip": (30.0, 30.0, 30.0)}


def _draw_moment(img: np.ndarray, uv: np.ndarray, z: np.ndarray, f: float, scene: Scene, x0: int, y0: int) -> None:
    """Draw one moment's shapes far to near onto img (an ROI whose top left is pixel (x0, y0))."""
    r = scene.render
    cols = _colours(scene)
    p = np.round((uv - np.array([x0, y0], float)) * SCALE).astype(np.int64)
    p = np.clip(p, -(1 << 26), 1 << 26)
    items: list[tuple[float, int, tuple]] = []
    for ia, ib, rad, col, part in _capsules(r):
        za, zb = z[ia], z[ib]
        if min(za, zb) > 0.1:
            items.append((0.5 * (za + zb), 0, (ia, ib, max(1, int(round(2.0 * f * rad / (0.5 * (za + zb))))),
                                                 col, part)))
    for i, rad, col, part in _spheres(r):
        if z[i] > 0.1:
            items.append((z[i], 1, (i, max(1, int(round(f * rad / z[i] * SCALE))), col, part)))
    torso = [L_SH, R_SH, R_HIP, L_HIP]
    if z[torso].min() > 0.1:
        items.append((float(z[torso].mean()), 2, (torso, "shirt", "torso")))
    hz = z[P_HOOP:]
    if hz.min() > 0.1:
        hoop_px = max(1, int(round(2.0 * f * r.hoop_thickness_m / hz.mean())))
        items.append((float(hz.mean()), 3, (hoop_px, "racket", "hoop")))
    items.sort(key=lambda it: -it[0])
    for _, kind, d in items:
        if kind == 0:
            ia, ib, th, col, part = d
            c = tuple(v * PART_SHADE[part] for v in cols[col])
            cv2.line(img, (int(p[ia, 0]), int(p[ia, 1])), (int(p[ib, 0]), int(p[ib, 1])), c, th, cv2.LINE_AA, SHIFT)
        elif kind == 1:
            i, rad, col, part = d
            c = tuple(v * PART_SHADE[part] for v in cols[col])
            cv2.circle(img, (int(p[i, 0]), int(p[i, 1])), rad, c, -1, cv2.LINE_AA, SHIFT)
        elif kind == 2:
            idx, col, part = d
            cv2.fillPoly(img, [p[idx].astype(np.int32)], cols[col], cv2.LINE_AA, SHIFT)
        else:
            th, col, part = d
            cv2.polylines(img, [p[P_HOOP:].astype(np.int32)], True, cols[col], th, cv2.LINE_AA, SHIFT)


def light_map(scene: Scene) -> np.ndarray:
    """(H, W, 3) float32: gain x warmth x vignette, applied to every frame."""
    look, r = scene.look, scene.render
    yy, xx = np.mgrid[0:r.height, 0:r.width].astype(np.float32)
    rr = ((xx - r.width / 2) / (r.width / 2)) ** 2 + ((yy - r.height / 2) / (r.width / 2)) ** 2
    vig = 1.0 - look["vignette"] * rr / 1.28
    w = look["light_warmth"]
    tint = np.array([1.0 / w, 1.0, w], np.float32) * look["light_gain"]
    return (vig[..., None] * tint).astype(np.float32)


def render_clip(seed: int, ranges: LookRanges, render: RenderSettings = RenderSettings(),
                scene: Scene | None = None) -> Clip:
    """One MOCK clip and its truth. The same seed and ranges always give the same frames."""
    scene = make_scene(seed, ranges, render) if scene is None else scene
    cam, r = scene.camera, render
    times = scene.frame_times
    n_sub = max(2, int(round(scene.exposure_s * SUB_PER_EXPOSURE)))
    offsets = (np.arange(n_sub) + 0.5) / n_sub - 0.5
    sub_t = (times[:, None] + offsets[None, :] * scene.exposure_s).reshape(-1)
    P = points(scene, sub_t)
    Z = cam.depth(P)
    front = Z > 0.1
    UV = np.full(P.shape[:-1] + (2,), np.nan)
    UV[front] = cam.project(P[front])
    bg = background(scene)
    light = light_map(scene)
    nrng = np.random.default_rng([seed, 3])
    pad = 32
    noise = np.round(nrng.standard_normal((r.height + pad, r.width + pad, 3), dtype=np.float32)
                     * np.float32(scene.look["noise_sd"]))
    n_pos = np.clip(noise, 0, 255).astype(np.uint8)
    n_neg = np.clip(-noise, 0, 255).astype(np.uint8)
    bg_lit = np.clip(bg.astype(np.float32) * light + 0.5, 0, 255).astype(np.uint8)
    q = int(round(scene.look["jpeg_quality"]))
    frames = np.empty((r.n_frames, r.height, r.width, 3), np.uint8)
    margin = 4.0 + cam.fx * 0.15 / max(float(Z[front].min()), 0.1)
    for k in range(r.n_frames):
        sl = slice(k * n_sub, (k + 1) * n_sub)
        uv = UV[sl][front[sl]]
        x0, y0 = np.floor(np.nanmin(uv, axis=0) - margin).astype(int)
        x1, y1 = np.ceil(np.nanmax(uv, axis=0) + margin).astype(int)
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(r.width, x1), min(r.height, y1)
        frame = bg_lit.copy()
        if x1 > x0 and y1 > y0:
            acc = np.zeros((y1 - y0, x1 - x0, 3), np.uint16)
            for m in range(k * n_sub, (k + 1) * n_sub):
                roi = bg[y0:y1, x0:x1].copy()
                _draw_moment(roi, UV[m], Z[m], cam.fx, scene, int(x0), int(y0))
                acc += roi
            roi = acc.astype(np.float32) * (light[y0:y1, x0:x1] / np.float32(n_sub))
            frame[y0:y1, x0:x1] = np.clip(roi + 0.5, 0, 255).astype(np.uint8)
        dx, dy = nrng.integers(0, pad, size=2)
        out = cv2.subtract(cv2.add(frame, n_pos[dy:dy + r.height, dx:dx + r.width]),
                           n_neg[dy:dy + r.height, dx:dx + r.width])
        ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, q])
        if not ok:  # pragma: no cover - opencv's encoder does not fail on a valid image
            raise RuntimeError("opencv could not compress a frame")
        frames[k] = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    J3 = scene.joints(times)
    J2 = cam.project(J3)
    c = scene.contact_frame
    w0 = cam.project(scene.joints(np.zeros(1))[0][WRIST_SLOT])
    truth = Truth(joints3d=J3, joints2d=J2, contact_frame=c, wrist2d=J2[c, WRIST_SLOT].copy(), wrist2d_t0=w0,
                  frame_times=times)
    return Clip(seed=seed, look_name=ranges.name, frames=frames, truth=truth, scene=scene)


__all__ = ["Clip", "Truth", "background", "light_map", "render_clip", "SLOT"]
