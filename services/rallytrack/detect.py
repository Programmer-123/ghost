"""Ball candidates and player boxes from pixels, and the drop rule both paths share (SPEC 4.2). Owner: aryan.

Built the way the repo's wall_point detector is built, but new and small: rallytrack never calls or edits
wall_point. Ball channel: yellowness = (R + G) / 2 - B (ASSUMED: right for a yellow ball on a blue or green hard
court and over white lines; clay is untested). Background: each pixel's median over about 0.5 s of frames round
the frame. Difference = channel - background; noise SD per row band from the median absolute deviation. Blobs:
above 5 noise SDs (ASSUMED, as wall_point) and above a floor, connected, sized against the ball the camera expects
at that row. Larger blobs are player boxes. A candidate within one ball width of a box, the net tape's image or a
post is dropped and counted, because a part-hidden centroid is biased.

One pixel convention everywhere: integer coordinates are pixel centres; the top left pixel's centre is (0, 0).
Every window and gate is written in seconds or metres and turned into frames and pixels by rates(fps).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import cv2
import numpy as np

from . import court as ct
from .camera import BALL_R_M, Camera

K_SIGMA = 5.0  # ASSUMED, as wall_point
FLOOR = 4.0  # grey levels of the ball channel: no blob below this, whatever the noise
AREA_MIN_DISCS = 0.15
AREA_MAX_DISCS = 12.0
WIDTH_MAX = 3.0  # a ball in the air is nearer: up to 3 court widths passes
TOP_SPEED_MPS = 75.0  # sport table
MAX_PER_FRAME = 12
BACKGROUND_S = 0.5
ROW_BANDS = 8
PLAYER_MIN_DISCS = 40.0
POST_HALF_M = 0.04  # half a post's width (MOCK world, ASSUMED)  # a blob this large is a player, not a ball


@dataclass(frozen=True)
class Rates:
    """Seconds and metres turned into frames for one frame rate."""

    fps: float

    @property
    def dt(self) -> float:
        return 1.0 / self.fps

    def frames(self, seconds: float) -> int:
        return max(1, int(round(seconds * self.fps)))


def rates(fps: float) -> Rates:
    return Rates(float(fps))


def yellowness(bgr: np.ndarray) -> np.ndarray:
    """(R + G) / 2 - B as float32, for a BGR uint8 picture."""
    f = bgr.astype(np.float32)
    return 0.5 * (f[..., 2] + f[..., 1]) - f[..., 0]


def background(stack: np.ndarray) -> np.ndarray:
    """The per-pixel median of a stack of ball-channel frames (n, H, W)."""
    return np.median(stack, axis=0)


def row_noise(diff: np.ndarray, bands: int = ROW_BANDS) -> np.ndarray:
    """Noise SD per row (from the median absolute deviation of each row band)."""
    H = diff.shape[0]
    out = np.empty(H, np.float32)
    edges = np.linspace(0, H, bands + 1).astype(int)
    for a, b in zip(edges[:-1], edges[1:]):
        band = diff[a:b]
        med = np.median(band)
        out[a:b] = 1.4826 * np.median(np.abs(band - med)) + 1e-3
    return out


@dataclass
class Found:
    """One frame's candidates (arrays) and player boxes ((n, 4) u0, v0, u1, v1)."""

    u: np.ndarray
    v: np.ndarray
    strength: np.ndarray
    area: np.ndarray
    length: np.ndarray
    angle: np.ndarray
    boxes: np.ndarray


def detect(diff: np.ndarray, noise: np.ndarray, ball_px_at: Callable[[np.ndarray, np.ndarray], np.ndarray],
           frame_dt: float, px_per_m_at: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
           origin: tuple[float, float] = (0.0, 0.0)) -> Found:
    """Blobs of one frame's difference picture. ball_px_at(u, v): the width in px of a ball on the court under that
    pixel. origin: where the window's top left pixel centre sits in the full frame."""
    thr = np.maximum(K_SIGMA * noise[:, None], FLOOR)
    mask = (diff > thr).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    us, vs, st, ar, ln, an, boxes = [], [], [], [], [], [], []
    H, W = diff.shape
    for k in range(1, n):
        x0, y0, w, h, area = stats[k]
        cu, cv = origin[0] + x0 + 0.5 * (w - 1), origin[1] + y0 + 0.5 * (h - 1)
        d = float(np.nan_to_num(ball_px_at(np.array([cu]), np.array([cv]))[0], nan=2.0))
        d = max(d, 1.0)
        disc = math.pi * d * d / 4.0
        if area > PLAYER_MIN_DISCS * disc * WIDTH_MAX ** 2:
            boxes.append([origin[0] + x0 - 0.5, origin[1] + y0 - 0.5, origin[0] + x0 + w - 0.5,
                          origin[1] + y0 + h - 0.5])
            continue
        # brightness-weighted centroid over the blob grown by one pixel (keeps the faint rim, so no bias)
        a0, a1 = max(0, y0 - 1), min(H, y0 + h + 1)
        b0, b1 = max(0, x0 - 1), min(W, x0 + w + 1)
        sub = (lab[a0:a1, b0:b1] == k).astype(np.uint8)
        sub = cv2.dilate(sub, np.ones((3, 3), np.uint8)).astype(bool)
        wts = np.where(sub, np.maximum(diff[a0:a1, b0:b1], 0.0), 0.0)
        tot = float(wts.sum())
        if tot <= 0:
            continue
        yy, xx = np.mgrid[a0:a1, b0:b1]
        mu_u = float((wts * xx).sum() / tot)
        mu_v = float((wts * yy).sum() / tot)
        du, dv = xx - mu_u, yy - mu_v
        cuu, cvv, cuv = (wts * du * du).sum() / tot, (wts * dv * dv).sum() / tot, (wts * du * dv).sum() / tot
        lam = 0.5 * (cuu + cvv) + math.sqrt(max(0.25 * (cuu - cvv) ** 2 + cuv * cuv, 0.0))
        length = 4.0 * math.sqrt(max(lam, 0.0))
        angle = 0.5 * math.atan2(2 * cuv, cuu - cvv)
        streak_max = WIDTH_MAX * d
        if px_per_m_at is not None:
            streak_max += TOP_SPEED_MPS * frame_dt * float(px_per_m_at(np.array([cu]), np.array([cv]))[0])
        if area < AREA_MIN_DISCS * disc or area > AREA_MAX_DISCS * disc * WIDTH_MAX ** 2 or length > streak_max + d:
            continue
        us.append(origin[0] + mu_u)
        vs.append(origin[1] + mu_v)
        st.append(tot / max(float(noise[min(int(mu_v), H - 1)]), 1e-3))
        ar.append(float(area))
        ln.append(length)
        an.append(angle)
    order = np.argsort(-np.asarray(st))[:MAX_PER_FRAME] if st else np.zeros(0, int)
    arr = lambda x: np.asarray(x, float)[order] if len(x) else np.zeros(0)  # noqa: E731
    return Found(arr(us), arr(vs), arr(st), arr(ar), arr(ln), arr(an), np.asarray(boxes, float).reshape(-1, 4))


def court_ball_px(cam: Camera) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
    """ball_px_at for detect(): the width of a ball on the court under each pixel (NaN above the horizon)."""
    def f(u: np.ndarray, v: np.ndarray) -> np.ndarray:
        X = cam.on_plane(np.column_stack([u, v]), BALL_R_M)
        return cam.ball_px(X)
    return f


def px_per_m(cam: Camera) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
    def f(u: np.ndarray, v: np.ndarray) -> np.ndarray:
        return court_ball_px(cam)(u, v) / (2 * BALL_R_M)
    return f


# ---- the drop rule (both paths) -------------------------------------------------------------------------------

def net_image(cam: Camera, n: int = 41) -> dict[str, np.ndarray]:
    """Polylines of the net tape's top and bottom edges and the two posts, in pixels."""
    x = np.linspace(-ct.POST_X_M, ct.POST_X_M, n)
    top = ct.net_top(x)
    T = cam.project(np.column_stack([x, np.full(n, ct.NET_Y_M), top]))
    B = cam.project(np.column_stack([x, np.full(n, ct.NET_Y_M), top - ct.TAPE_DEPTH_M]))
    posts = []
    for px in (-ct.POST_X_M, ct.POST_X_M):
        z = np.linspace(0.0, ct.NET_HEIGHT_POST_M, 9)
        posts.append(cam.project(np.column_stack([np.full(9, px), np.full(9, ct.NET_Y_M), z])))
    return {"top": T, "bottom": B, "post_L": posts[0], "post_R": posts[1]}


def _dist_to_polyline(p: np.ndarray, line: np.ndarray) -> np.ndarray:
    a, b = line[:-1], line[1:]
    ab = b - a
    L2 = np.maximum((ab * ab).sum(1), 1e-12)
    ap = p[:, None, :] - a[None, :, :]
    s = np.clip((ap * ab[None]).sum(2) / L2[None], 0.0, 1.0)
    q = a[None] + s[..., None] * ab[None]
    return np.sqrt(((p[:, None, :] - q) ** 2).sum(2)).min(1)


def drop_rule(cam: Camera, f: np.ndarray, u: np.ndarray, v: np.ndarray, box_f: np.ndarray, boxes: np.ndarray
              ) -> tuple[np.ndarray, dict[str, int]]:
    """keep mask for candidates (frame index f, pixel u, v): dropped within one ball width of a player box of the same
    frame, of the net tape's image (between its edges, or within a width of them) or of a post. Counts by reason."""
    uv = np.column_stack([u, v])
    d = np.nan_to_num(court_ball_px(cam)(u, v), nan=2.0)
    d = np.maximum(d, 1.0)
    near_box = np.zeros(len(u), bool)
    if len(boxes):
        order = np.argsort(box_f, kind="stable")
        bf = box_f[order]
        bx = boxes[order]
        lo = np.searchsorted(bf, f, "left")
        hi = np.searchsorted(bf, f, "right")
        for k in range(int((hi - lo).max()) if len(u) else 0):
            idx = lo + k
            has = idx < hi
            if not has.any():
                break
            b = bx[np.minimum(idx, len(bx) - 1)]
            inside = (u >= b[:, 0] - d) & (u <= b[:, 2] + d) & (v >= b[:, 1] - d) & (v <= b[:, 3] + d)
            near_box |= has & inside
    net = net_image(cam)
    T, B = net["top"], net["bottom"]
    tape = np.zeros(len(u), bool)
    if np.isfinite(T).all() and np.isfinite(B).all() and len(u):
        vt = np.interp(u, T[:, 0], T[:, 1], left=np.nan, right=np.nan)
        vb = np.interp(u, B[:, 0], B[:, 1], left=np.nan, right=np.nan)
        with np.errstate(invalid="ignore"):
            tape = (v >= np.minimum(vt, vb) - d) & (v <= np.maximum(vt, vb) + d)
    post = np.zeros(len(u), bool)
    for k in ("post_L", "post_R"):
        P = net[k]
        if np.isfinite(P).all() and len(u):
            post |= _dist_to_polyline(uv, P) <= d * (1.0 + POST_HALF_M / (2 * BALL_R_M))
    keep = ~(near_box | tape | post)
    return keep, {"player": int(near_box.sum()), "tape": int((tape & ~near_box).sum()),
                  "post": int((post & ~near_box & ~tape).sum())}


# ---- a candidate's centroid SD from its blob (the estimator's own law, from the detector's pixel tests) ----------

SD_LAW = {"a0": 0.15, "a1": 0.5, "a2": 0.03}  # px: a0 + a1 / width + a2 x streak (set with the list law, frozen)
SD_FLOOR_PX = 0.3


def blob_width(area: np.ndarray, length: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(width, streak) of a swept disc with this area and length: area = pi w^2 / 4 + streak w, length = w + streak."""
    a = 1.0 - math.pi / 4.0
    L = np.asarray(length, float)
    A = np.asarray(area, float)
    disc = np.maximum(L * L - 4 * a * A, 0.0)
    w = (L - np.sqrt(disc)) / (2 * a)
    w = np.where(np.isfinite(w) & (w > 0.5), w, np.sqrt(4 * A / math.pi))
    w = np.minimum(w, L)
    return w, np.maximum(L - w, 0.0)


def blob_sd(area: np.ndarray, length: np.ndarray) -> np.ndarray:
    w, s = blob_width(area, length)
    L = SD_LAW
    return np.maximum(L["a0"] + L["a1"] / np.maximum(w, 0.5) + L["a2"] * s, SD_FLOOR_PX)
