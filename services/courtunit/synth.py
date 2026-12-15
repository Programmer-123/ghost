"""Drawn court frames from a known camera, for the tests and the demo (MOCK). Owner: aryan.

A simpler copy of services/autocal/render.py (not imported): floor, walls, tin board and the 50 mm red bands as
filled polygons, clipped to the camera's view, an optional dark box standing in for a player, then a light ramp,
blur, sensor noise and JPEG compression. Every colour and effect size is ASSUMED. Nothing here is real. The two
named views are a good camera A spot and one like aryan's 11 Dec 2026 camera A (phone 8 m from the front wall,
1.4 m up, near level: the left front corner just outside the frame, the out line above it, no short line or T).
"""

from __future__ import annotations

import cv2
import numpy as np

from courtunit import court as ct
from courtunit.camera import Camera, focal_from_fov, look_at, make


def _clip(Xc: np.ndarray, slope: float = 3.0) -> np.ndarray:
    """Clip a polygon (k, 3) in camera coordinates to the near plane and a wide frustum (Sutherland-Hodgman)."""
    planes = [np.array([0.0, 0.0, 1.0, -0.05]), np.array([1.0, 0.0, slope, 0.0]), np.array([-1.0, 0.0, slope, 0.0]),
              np.array([0.0, 1.0, slope, 0.0]), np.array([0.0, -1.0, slope, 0.0])]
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


def _fill(img: np.ndarray, cam: Camera, X: np.ndarray, colour: tuple[float, float, float]) -> None:
    Xc = _clip(cam.to_cam(np.asarray(X, float)))
    if len(Xc) == 0:
        return
    uv = np.stack([cam.f * Xc[:, 0] / Xc[:, 2] + cam.cx, cam.f * Xc[:, 1] / Xc[:, 2] + cam.cy], axis=1)
    pts = np.clip(np.round(uv * 16), -(1 << 26), 1 << 26).astype(np.int32)
    cv2.fillPoly(img, [pts.reshape(-1, 1, 2)], colour, lineType=cv2.LINE_AA, shift=4)


def _bands() -> list[np.ndarray]:
    W, L, LM, H = ct.W, ct.L, ct.LINE_M, ct.LINE_M / 2
    out = []
    for lo in (ct.TIN_M - LM, ct.SERVICE_LINE_M, ct.FRONT_OUT_M):
        out.append(np.array([(0, lo, 0), (W, lo, 0), (W, lo + LM, 0), (0, lo + LM, 0)], float))
    for x in (0.0, W):
        out.append(np.array([(x, ct.FRONT_OUT_M, 0), (x, ct.BACK_OUT_M, L), (x, ct.BACK_OUT_M + LM, L),
                             (x, ct.FRONT_OUT_M + LM, 0)], float))
    out.append(np.array([(0, ct.BACK_OUT_M, L), (W, ct.BACK_OUT_M, L), (W, ct.BACK_OUT_M + LM, L),
                         (0, ct.BACK_OUT_M + LM, L)], float))
    z0, z1, zb = ct.SHORT_LINE_M, ct.SHORT_BACK_M, ct.BOX_BACK_Z - H
    out.append(np.array([(0, 0, z0), (W, 0, z0), (W, 0, z1), (0, 0, z1)], float))
    out.append(np.array([(W / 2 - H, 0, z1), (W / 2 + H, 0, z1), (W / 2 + H, 0, L), (W / 2 - H, 0, L)], float))
    for xa, xb in ((ct.BOX_M, ct.BOX_M + LM), (W - ct.BOX_M - LM, W - ct.BOX_M)):
        out.append(np.array([(xa, 0, z1), (xb, 0, z1), (xb, 0, zb + LM), (xa, 0, zb + LM)], float))
    out.append(np.array([(0, 0, zb), (ct.BOX_M + LM, 0, zb), (ct.BOX_M + LM, 0, zb + LM), (0, 0, zb + LM)], float))
    out.append(np.array([(W - ct.BOX_M - LM, 0, zb), (W, 0, zb), (W, 0, zb + LM), (W - ct.BOX_M - LM, 0, zb + LM)],
                        float))
    return out


def render(cam: Camera, seed: int = 0, blur_sd: float = 1.0, noise_sd: float = 3.0, gain: float = 1.0,
           player: tuple[float, float] | None = None) -> np.ndarray:
    """A BGR uint8 frame of the drawn court from `cam`. MOCK."""
    rng = np.random.default_rng(seed)
    W, L, T = ct.W, ct.L, ct.WALL_TOP_M
    img = np.full((cam.height, cam.width, 3), 55.0, np.float32)
    surfaces = [(np.array([[0, 0, 0], [W, 0, 0], [W, 0, L], [0, 0, L]]), (120.0, 160.0, 205.0)),
                (np.array([[0, 0, 0], [0, 0, L], [0, T, L], [0, T, 0]]), (212.0, 212.0, 212.0)),
                (np.array([[W, 0, 0], [W, T, 0], [W, T, L], [W, 0, L]]), (208.0, 208.0, 208.0)),
                (np.array([[0, 0, 0], [0, T, 0], [W, T, 0], [W, 0, 0]]), (232.0, 232.0, 232.0)),
                (np.array([[0, 0, 0], [W, 0, 0], [W, ct.TIN_M - ct.LINE_M, 0], [0, ct.TIN_M - ct.LINE_M, 0]]),
                 (196.0, 196.0, 196.0))]
    if cam.C[2] < L:  # a camera in the court sees the back wall; one behind it films through glass
        surfaces.insert(3, (np.array([[0, 0, L], [W, 0, L], [W, T, L], [0, T, L]]), (214.0, 214.0, 214.0)))
    for X, col in surfaces:
        _fill(img, cam, np.asarray(X, float), col)
    for X in _bands():
        if np.all(X[:, 2] == L) and cam.C[2] >= L:
            continue
        _fill(img, cam, X, (40.0, 40.0, 190.0))
    if player is not None:
        px, pz = player
        for dx0, dx1, y0, y1 in ((-0.25, 0.25, 0.0, 1.45), (-0.12, 0.12, 1.45, 1.75)):
            _fill(img, cam, np.array([[px + dx0, y0, pz], [px + dx1, y0, pz], [px + dx1, y1, pz],
                                      [px + dx0, y1, pz]], float), (50.0, 50.0, 140.0))
    yy, xx = np.mgrid[0:cam.height, 0:cam.width].astype(np.float32)
    img *= (gain * (1.0 + 0.08 * (xx / cam.width - 0.5)))[..., None]
    if blur_sd > 0:
        img = cv2.GaussianBlur(img, (0, 0), blur_sd)
    img += np.float32(noise_sd) * rng.standard_normal(img.shape, dtype=np.float32)
    out = np.clip(img, 0, 255).astype(np.uint8)
    ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR) if ok else out


def good_view_a(width: int = 1920, height: int = 1080) -> Camera:
    """A camera A spot that sees everything (PREDICTED by courtunit's own checks): 3.25 m behind the back wall,
    1.0 m up, the 1x lens (69.4 deg), pitched 5 deg down. MOCK."""
    return make(width, height, 69.4, (3.25, 1.0, 13.0), 0.3, -5.0, 0.4)


def dec11_view_a(width: int = 1920, height: int = 1080) -> Camera:
    """Like aryan's 11 Dec 2026 camera A: placement's fitted 11 Dec placement (services/placement/reality.py, the 69
    deg row of PLACEMENT.md section 4, copied as numbers): lens 0.76 m from the right wall, 7.51 m from the front
    wall, 1.40 m up, yaw -2.0, pitch 0.4, 69 deg. The left front corner is about 16 px outside the left edge, the
    out line above the top edge, the floor seen only to about 3.8 m (no short line or T). MOCK."""
    return make(width, height, 69.0, (ct.W - 0.76, 1.40, 7.51), -2.0, 0.4, 0.0)


def view_b(width: int = 1920, height: int = 1080) -> Camera:
    """Camera B at twoview's spot: 0.30 m from the front wall, 2.00 m from the left wall, 1.20 m up, aimed at the
    hitting spot (4.7, 1.0, 5.0). MOCK."""
    c = np.array([2.0, 1.2, 0.3])
    return Camera(focal_from_fov(width, height, 69.4), (width - 1) / 2, (height - 1) / 2,
               look_at(c, np.array(ct.HIT_SPOT_B)), c, width, height)
