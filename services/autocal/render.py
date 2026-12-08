"""Synthetic court frames drawn with cv2 from a known camera (MOCK). Owner: aryan.

The court model of autocal/court.py is drawn as filled polygons: the floor, the walls, the tin board, the 50 mm
painted bands, then a capsule player (body, head, racket arm) with motion blur. Every polygon is clipped in the
camera's frame and its edges cut into short pieces before projection, so the lens distortion bends straight lines
as a real lens does. Then the whole frame gets an uneven light, a shake blur, an optical blur, sensor noise and
JPEG compression, as a 240 fps phone clip has (short exposure, high gain, heavy compression). Every colour and
every effect size is ASSUMED and drawn per frame from the ranges in autocal/synth.py. Nothing here is real.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from autocal import court as ct
from autocal.camera import Camera

SHIFT = 4  # cv2 drawing with 1/16 pixel precision
CLIP_SLOPE_X, CLIP_SLOPE_Y = 1.0, 0.75  # clip polygons to |x/z| <= 1.0, |y/z| <= 0.75 before projecting
PIECE = 0.02  # edge pieces at most this long in normalised image units (about 28 px), so distortion bends them


@dataclass(frozen=True)
class Player:
    """A capsule player standing on the floor at (x, z): body, head and one arm to a racket hand."""

    x: float
    z: float
    height: float = 1.75
    radius: float = 0.22
    hand: tuple[float, float, float] = (0.6, 1.1, 0.2)  # racket hand relative to the feet (m)
    colour: tuple[int, int, int] = (40, 40, 160)  # BGR
    blur_px: float = 12.0  # length of the motion blur on the arm and racket
    blur_deg: float = 30.0


@dataclass(frozen=True)
class Look:
    """How one rendered frame looks. Every number is ASSUMED (synth.py draws them)."""

    wall: float = 230.0  # front wall grey level
    side: float = 0.92  # side walls' brightness relative to the front wall
    floor: tuple[int, int, int] = (120, 160, 205)  # BGR wood
    line: tuple[int, int, int] = (40, 40, 190)  # BGR red paint
    tin: float = 200.0  # tin board grey level
    sky: float = 60.0  # above the walls
    light_ramp: float = 0.1  # brightness change across the frame
    light_deg: float = 0.0
    vignette: float = 0.15
    shake_px: float = 2.0  # camera shake blur length
    shake_deg: float = 0.0
    blur_sd_px: float = 1.2  # optical blur
    noise_sd: float = 4.0  # sensor noise, grey levels
    jpeg_quality: int = 70
    dropped: tuple[str, ...] = ()  # painted lines left off (worn or unpainted)
    paint_shift: tuple[tuple[str, float], ...] = ()  # painted bands moved across themselves (m): paint off plan
    players: tuple[Player, ...] = field(default_factory=tuple)
    occluders: tuple[tuple[float, float, float, float], ...] = ()  # dark boxes in the frame: (u0, v0, u1, v1) share


def _clip(Xc: np.ndarray) -> np.ndarray:
    """Clip a polygon (k, 3) in camera coordinates to the near plane and a wide frustum (Sutherland-Hodgman)."""
    planes = [np.array([0.0, 0.0, 1.0, -0.05]), np.array([1.0, 0.0, CLIP_SLOPE_X, 0.0]),
              np.array([-1.0, 0.0, CLIP_SLOPE_X, 0.0]), np.array([0.0, 1.0, CLIP_SLOPE_Y, 0.0]),
              np.array([0.0, -1.0, CLIP_SLOPE_Y, 0.0])]
    poly = list(Xc)
    for p in planes:
        if not poly:
            break
        out = []
        for i in range(len(poly)):
            a, b = poly[i], poly[(i + 1) % len(poly)]
            da, db = p[:3] @ a + p[3], p[:3] @ b + p[3]
            if da >= 0:
                out.append(a)
            if (da >= 0) != (db >= 0):
                out.append(a + (b - a) * (da / (da - db)))
        poly = out
    return np.array(poly) if len(poly) >= 3 else np.zeros((0, 3))


def _subdivide(P: np.ndarray) -> np.ndarray:
    out = []
    for i in range(len(P)):
        a, b = P[i], P[(i + 1) % len(P)]
        span = np.linalg.norm(a[:2] / a[2] - b[:2] / b[2])
        n = max(1, int(np.ceil(span / PIECE)))
        t = np.arange(n) / n
        out.append(a + t[:, None] * (b - a))
    return np.concatenate(out)


def project_polygon(cam: Camera, X: np.ndarray) -> np.ndarray | None:
    """The polygon of court points X (k, 3) as pixels after clipping and distortion, or None when out of view."""
    Xc = _clip(cam.to_cam(X))
    if len(Xc) == 0:
        return None
    uv = cam.project_cam(_subdivide(Xc))
    return None if not np.all(np.isfinite(uv)) else uv


def _fill(img: np.ndarray, uv: np.ndarray | None, colour: tuple | float) -> None:
    if uv is None:
        return
    pts = np.round(uv * (1 << SHIFT)).astype(np.int64)
    pts = np.clip(pts, -(1 << 28), 1 << 28).astype(np.int32)
    col = colour if isinstance(colour, tuple) else (float(colour),) * 3
    cv2.fillPoly(img, [pts.reshape(-1, 1, 2)], col, lineType=cv2.LINE_AA, shift=SHIFT)


def _surfaces(cam: Camera, look: Look) -> list[tuple[np.ndarray, tuple]]:
    W, L, T = ct.W, ct.L, ct.WALL_TOP_M
    wall = look.wall
    side = wall * look.side
    out = [(np.array([[0, 0, 0], [W, 0, 0], [W, 0, L], [0, 0, L]], float), tuple(float(c) for c in look.floor)),
           (np.array([[0, 0, 0], [0, 0, L], [0, T, L], [0, T, 0]], float), (side,) * 3),
           (np.array([[W, 0, 0], [W, T, 0], [W, T, L], [W, 0, L]], float), (side * 0.98,) * 3),
           (np.array([[0, 0, 0], [0, T, 0], [W, T, 0], [W, 0, 0]], float), (wall,) * 3),
           (np.array([[0, 0, 0], [W, 0, 0], [W, ct.TIN_M - ct.LINE_M, 0], [0, ct.TIN_M - ct.LINE_M, 0]], float),
            (look.tin,) * 3)]
    if cam.C[2] < L:  # a phone behind the back wall films through glass: no back wall drawn
        out.insert(3, (np.array([[0, 0, L], [W, 0, L], [W, T, L], [0, T, L]], float), (side,) * 3))
    return out


def _capsule_points(a: np.ndarray, b: np.ndarray, r: float, n: int = 16) -> np.ndarray:
    """Points on a capsule's surface from a to b with radius r, enough for its outline's convex hull."""
    ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
    sph = np.array([[np.cos(t) * np.sin(p), np.cos(p), np.sin(t) * np.sin(p)]
                    for p in np.linspace(0, np.pi, 7) for t in ang])
    return np.concatenate([a + r * sph, b + r * sph])


def _draw_player(base: np.ndarray, cam: Camera, pl: Player) -> np.ndarray:
    feet = np.array([pl.x, 0.0, pl.z])
    parts = [(feet + [0, pl.radius, 0], feet + [0, pl.height - 0.30, 0], pl.radius),
             (feet + [0, pl.height - 0.12, 0], feet + [0, pl.height - 0.12, 0], 0.12)]
    arm = [(feet + [0.18, pl.height - 0.40, 0], feet + np.asarray(pl.hand), 0.05)]
    hand = feet + np.asarray(pl.hand)
    racket = [(hand, hand + 0.65 * (hand - (feet + [0.18, pl.height - 0.4, 0])) /
               max(1e-6, float(np.linalg.norm(hand - (feet + [0.18, pl.height - 0.4, 0])))), 0.10)]
    layer = np.zeros_like(base)
    mask = np.zeros(base.shape[:2], np.float32)
    moving_layer, moving_mask = np.zeros_like(base), np.zeros_like(mask)
    for group, lay, msk, col in ((parts, layer, mask, pl.colour), (arm + racket, moving_layer, moving_mask,
                                                                    tuple(int(0.7 * c) for c in pl.colour))):
        for a, b, r in group:
            X = _capsule_points(np.asarray(a, float), np.asarray(b, float), r)
            if np.any(cam.depth(X) < 0.3):
                continue
            uv = cam.project(X)
            hull = cv2.convexHull(np.round(uv * (1 << SHIFT)).astype(np.int32).reshape(-1, 1, 2))
            cv2.fillPoly(lay, [hull], tuple(float(c) for c in col), lineType=cv2.LINE_AA, shift=SHIFT)
            cv2.fillPoly(msk, [hull], 1.0, lineType=cv2.LINE_AA, shift=SHIFT)
    ys, xs = np.nonzero(moving_mask > 0)
    if pl.blur_px > 1 and len(ys):
        k = _line_kernel(pl.blur_px, pl.blur_deg)
        pad = k.shape[0]
        y0, y1 = max(0, ys.min() - pad), min(mask.shape[0], ys.max() + pad + 1)
        x0, x1 = max(0, xs.min() - pad), min(mask.shape[1], xs.max() + pad + 1)
        moving_layer[y0:y1, x0:x1] = cv2.filter2D(moving_layer[y0:y1, x0:x1], -1, k)
        moving_mask[y0:y1, x0:x1] = cv2.filter2D(moving_mask[y0:y1, x0:x1], -1, k)
    out = base * (1 - mask[..., None]) + layer * mask[..., None]
    return (out * (1 - moving_mask[..., None]) + moving_layer).astype(np.float32)


def _line_kernel(length: float, deg: float) -> np.ndarray:
    n = int(np.ceil(length)) | 1
    k = np.zeros((n, n), np.float32)
    c = n // 2
    dx, dy = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    for t in np.linspace(-length / 2, length / 2, 4 * n):
        k[int(round(c + t * dy)), int(round(c + t * dx))] = 1.0
    return k / k.sum()


def render(cam: Camera, look: Look, seed: int = 0) -> np.ndarray:
    """A BGR uint8 frame of the court from `cam` as `look` says. MOCK."""
    rng = np.random.default_rng(seed)
    img = np.full((cam.height, cam.width, 3), look.sky, np.float32)
    for X, col in _surfaces(cam, look):
        _fill(img, project_polygon(cam, X), col)
    shift = dict(look.paint_shift)
    for name, X in ct.BANDS.items():
        if name not in look.dropped:
            Xs = X + shift.get(name, 0.0) * ct.band_side(name)
            _fill(img, project_polygon(cam, Xs), tuple(float(c) for c in look.line))
    for pl in sorted(look.players, key=lambda p: -float(np.linalg.norm(cam.C - [p.x, 1.0, p.z]))):
        img = _draw_player(img, cam, pl)
    for u0, v0, u1, v1 in look.occluders:
        cv2.rectangle(img, (int(u0 * cam.width), int(v0 * cam.height)), (int(u1 * cam.width), int(v1 * cam.height)),
                      (35.0, 35.0, 35.0), -1)
    gw, gh = 64, max(2, int(round(64 * cam.height / cam.width)))
    yy, xx = np.mgrid[0:gh, 0:gw].astype(np.float32)
    nx, ny = (xx + 0.5) / gw - 0.5, ((yy + 0.5) / gh - 0.5) * cam.height / cam.width
    ramp = np.cos(np.radians(look.light_deg)) * nx + np.sin(np.radians(look.light_deg)) * ny
    gain = (1.0 + look.light_ramp * ramp) * (1.0 - look.vignette * (nx * nx + ny * ny) * 2.0)
    img *= cv2.resize(gain.astype(np.float32), (cam.width, cam.height), interpolation=cv2.INTER_LINEAR)[..., None]
    if look.shake_px > 1:
        img = cv2.filter2D(img, -1, _line_kernel(look.shake_px, look.shake_deg))
    if look.blur_sd_px > 0:
        img = cv2.GaussianBlur(img, (0, 0), look.blur_sd_px)
    img += np.float32(look.noise_sd) * rng.standard_normal(img.shape, dtype=np.float32)
    out = np.clip(img, 0, 255).astype(np.uint8)
    ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, int(look.jpeg_quality)])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR) if ok else out
