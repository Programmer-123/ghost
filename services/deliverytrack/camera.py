"""The phone's camera from the pitch clicks: the pinhole, the click solve, its covariance and the map table.
Owner: aryan.

Camera, rodrigues, focal_from_hfov, homography, the finite-difference Jacobian, plane_point_jacobian and
metres_per_px are copied from services/rallytrack/camera.py (rallytrack's isolation test forbids importing it; a
test compares the copies with that file's text). Model: a pinhole with square pixels, principal point at the frame
centre, no distortion (ASSUMED). 7 numbers: a small rotation (3, radians, applied to the base rotation), the lens
position (3, m) and the log focal length. One pixel convention everywhere: integer coordinates are pixel centres and
the top left pixel's centre is (0, 0). The renderer (synth.py), the detector (detect.py) and this camera all use it.

The pitch frame (pitch.py) is left-handed: x to the right seen from the bowler's end, y towards the bowler, z up. So
the world-to-camera matrix R has determinant -1 (its rows are the camera's right, down and forward directions, with
right = up x forward and down = right x forward, as bowltarget/camera.py builds it). The homography start sets the
third column to -(r1 x r2) for the same reason; every later rotation is a proper small turn applied to it.

The solve (rallytrack SPEC 4.1, written for the pitch): least squares over named-point clicks (bowltarget's crease
corners and optional tape marks, 2 residuals each) with a weak prior on the field of view (SD 8%), started from a
homography of the named points. Click SD: from the residuals when there are 6 named points or more (never below
0.5 px), else ASSUMED 1.5 px. Covariance: click SD squared times the inverse normal matrix (7 x 7).
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.optimize import least_squares

from . import pitch as pt
from .core import DeliveryError

HFOV_DEG = 69.4  # ASSUMED: the iPhone main lens in 16:9 video (rallytrack's and bowltarget's)
FOV_REL_SD = 0.08
CLICK_SD_PX = 1.5  # ASSUMED when fewer than 6 named points
CLICK_SD_MIN_PX = 0.5
MIN_POINTS = 4
MEASURED_POINTS = 6
BALL_R_M = pt.BALL_RADIUS_M
RESID_WARN_PX = 3.0
# The places of the map table, on the middle-stump line: lengths from the batter's stumps.
PLACES: tuple[tuple[str, float], ...] = (
    ("yorker, y = 1 m", 1.0), ("full, y = 4 m", 4.0), ("good length, y = 6 m", 6.0), ("good length, y = 7 m", 7.0),
    ("good length, y = 8 m", 8.0), ("short, y = 10 m", 10.0), ("bowler's popping crease", pt.BOWLER_POPPING_Y_M))


# ---- copied from rallytrack/camera.py ------------------------------------------------------------------------------

def rodrigues(w: np.ndarray) -> np.ndarray:
    w = np.asarray(w, float)
    th = float(np.linalg.norm(w))
    if th < 1e-12:
        return np.eye(3)
    k = w / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K


def focal_from_hfov(width: int, hfov_deg: float) -> float:
    return (width / 2.0) / math.tan(math.radians(hfov_deg) / 2.0)


@dataclass
class Camera:
    R: np.ndarray  # world to camera
    C: np.ndarray  # lens position, m
    f: float  # focal length, px
    width: int
    height: int
    k1: float = 0.0  # radial term, px of shift at the frame corner per unit; 0 for the estimator (MOCK mismatch only)

    @property
    def cx(self) -> float:
        return (self.width - 1) / 2.0

    @property
    def cy(self) -> float:
        return (self.height - 1) / 2.0

    def to_cam(self, X: np.ndarray) -> np.ndarray:
        return (np.asarray(X, float) - self.C) @ self.R.T

    def depth(self, X: np.ndarray) -> np.ndarray:
        return self.to_cam(np.atleast_2d(X))[:, 2]

    def project(self, X: np.ndarray) -> np.ndarray:
        """(n, 2) pixels of world points (n, 3); NaN behind the lens."""
        Xc = self.to_cam(np.atleast_2d(X))
        z = Xc[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            u = self.cx + self.f * Xc[:, 0] / z
            v = self.cy + self.f * Xc[:, 1] / z
        uv = np.column_stack([u, v])
        uv[z <= 1e-6] = np.nan
        if self.k1:
            uv = self.distort(uv)
        return uv

    def distort(self, uv: np.ndarray) -> np.ndarray:
        r0 = math.hypot(self.cx, self.cy)
        d = uv - [self.cx, self.cy]
        r2 = (d ** 2).sum(axis=1, keepdims=True) / r0 ** 2
        return np.array([self.cx, self.cy]) + d * (1.0 + self.k1 / r0 * r2)

    def ray(self, uv: np.ndarray) -> np.ndarray:
        """(n, 3) unit world directions through pixels (undistorted camera only)."""
        uv = np.atleast_2d(np.asarray(uv, float))
        d = np.column_stack([(uv[:, 0] - self.cx) / self.f, (uv[:, 1] - self.cy) / self.f, np.ones(len(uv))])
        w = d @ self.R
        return w / np.linalg.norm(w, axis=1, keepdims=True)

    def on_plane(self, uv: np.ndarray, height_m: float = 0.0) -> np.ndarray:
        """(n, 3) the point at height_m under each pixel; NaN where the ray does not come down to it in front."""
        r = self.ray(uv)
        with np.errstate(divide="ignore", invalid="ignore"):
            s = (height_m - self.C[2]) / r[:, 2]
        out = self.C + s[:, None] * r
        out[~(s > 0)] = np.nan
        return out

    def ball_px(self, X: np.ndarray, diameter_m: float = 2 * BALL_R_M) -> np.ndarray:
        """Ball width in pixels at each point (diameter x focal length / depth)."""
        return diameter_m * self.f / self.depth(X)

    def perturbed(self, p: np.ndarray) -> "Camera":
        """The camera moved by the 7 numbers p: small rotation (3), lens position (3), log focal length."""
        p = np.asarray(p, float)
        return Camera(rodrigues(p[:3]) @ self.R, self.C + p[3:6], self.f * math.exp(float(p[6])), self.width,
                      self.height, self.k1)

    def copy(self) -> "Camera":
        return Camera(self.R.copy(), self.C.copy(), float(self.f), self.width, self.height, self.k1)

    def to_dict(self) -> dict[str, Any]:
        return {"R": self.R.round(8).tolist(), "C_m": self.C.round(5).tolist(), "f_px": round(self.f, 3),
                "size": [self.width, self.height]}


def homography(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """DLT with normalisation: dst ~ H src (both (n, 2))."""
    def norm(p):
        m = p.mean(axis=0)
        s = math.sqrt(2) / max(np.sqrt(((p - m) ** 2).sum(axis=1)).mean(), 1e-12)
        return np.array([[s, 0, -s * m[0]], [0, s, -s * m[1]], [0, 0, 1]])
    Ts, Td = norm(src), norm(dst)
    a = np.c_[src, np.ones(len(src))] @ Ts.T
    b = np.c_[dst, np.ones(len(dst))] @ Td.T
    rows = []
    for (x, y, w), (u, v, s) in zip(a, b):
        rows.append([0, 0, 0, -s * x, -s * y, -s * w, v * x, v * y, v * w])
        rows.append([s * x, s * y, s * w, 0, 0, 0, -u * x, -u * y, -u * w])
    _, _, vt = np.linalg.svd(np.array(rows))
    H = vt[-1].reshape(3, 3)
    H = np.linalg.inv(Td) @ H @ Ts
    return H / H[2, 2]


def _jacobian(fun, p: np.ndarray, eps: np.ndarray | None = None) -> np.ndarray:
    eps = np.r_[[1e-5] * 3, [1e-4] * 3, [1e-5]] if eps is None else eps
    cols = []
    for k in range(len(p)):
        d = np.zeros(len(p))
        d[k] = eps[k]
        cols.append((fun(p + d) - fun(p - d)) / (2 * eps[k]))
    return np.column_stack(cols)


def plane_point_jacobian(cam: Camera, uv: np.ndarray, height_m: float = BALL_R_M) -> np.ndarray:
    """(n, 2, 7) d(court x, y under the fixed pixel) / d(7 camera numbers)."""
    uv = np.atleast_2d(uv)
    eps = np.r_[[1e-5] * 3, [1e-4] * 3, [1e-5]]
    out = np.zeros((len(uv), 2, 7))
    for k in range(7):
        d = np.zeros(7)
        d[k] = eps[k]
        a = cam.perturbed(d).on_plane(uv, height_m)[:, :2]
        b = cam.perturbed(-d).on_plane(uv, height_m)[:, :2]
        out[:, :, k] = (a - b) / (2 * eps[k])
    return out


def metres_per_px(cam: Camera, xy: np.ndarray, height_m: float = BALL_R_M) -> np.ndarray:
    """(n, 2, 2) d(court x, y) / d(u, v) at the court points xy (on the plane of ball centres)."""
    xy = np.atleast_2d(xy)
    uv = cam.project(np.c_[xy, np.full(len(xy), height_m)])
    e = 0.5
    out = np.zeros((len(xy), 2, 2))
    for k, d in enumerate(([e, 0.0], [0.0, e])):
        a = cam.on_plane(uv + d, height_m)[:, :2]
        b = cam.on_plane(uv - d, height_m)[:, :2]
        out[:, :, k] = (a - b) / (2 * e)
    return out


# ---- the pitch's own -------------------------------------------------------------------------------------------

def look_at(C: np.ndarray, target: np.ndarray) -> np.ndarray:
    """World to camera rotation for the left-handed pitch frame: rows right, down, forward (bowltarget's)."""
    fwd = np.asarray(target, float) - np.asarray(C, float)
    fwd /= np.linalg.norm(fwd)
    right = np.cross([0.0, 0.0, 1.0], fwd)
    right /= np.linalg.norm(right)
    down = np.cross(right, fwd)
    return np.vstack([right, down, fwd])


def camera_from_homography(H: np.ndarray, width: int, height: int, f_prior: float) -> Camera:
    """A camera whose pitch-plane homography is H (pitch (x, y) to pixels), principal point at the centre, for the
    left-handed pitch frame (rallytrack's construction with r3 = -(r1 x r2))."""
    cx, cy = (width - 1) / 2.0, (height - 1) / 2.0
    Hc = np.array([[1, 0, -cx], [0, 1, -cy], [0, 0, 1]]) @ H
    h1, h2 = Hc[:, 0], Hc[:, 1]
    cands = []
    den = h1[2] * h2[2]
    if abs(den) > 1e-12:
        cands.append(-(h1[0] * h2[0] + h1[1] * h2[1]) / den)
    den = h1[2] ** 2 - h2[2] ** 2
    if abs(den) > 1e-12:
        cands.append((h2[0] ** 2 + h2[1] ** 2 - h1[0] ** 2 - h1[1] ** 2) / den)
    good = [math.sqrt(c) for c in cands if c > 0 and 0.3 * f_prior < math.sqrt(c) < 3.0 * f_prior]
    f = float(np.median(good)) if good else f_prior
    Kinv = np.diag([1 / f, 1 / f, 1.0])
    a, b, t = Kinv @ Hc[:, 0], Kinv @ Hc[:, 1], Kinv @ Hc[:, 2]
    lam = 2.0 / (np.linalg.norm(a) + np.linalg.norm(b))
    if t[2] * lam < 0:
        lam = -lam
    r1, r2, t = a * lam, b * lam, t * lam
    R = np.column_stack([r1, r2, -np.cross(r1, r2)])
    u, _, vt = np.linalg.svd(R)
    R = u @ vt
    if np.linalg.det(R) > 0:
        R = u @ np.diag([1, 1, -1]) @ vt
    return Camera(R, -R.T @ t, f, width, height)


@dataclass
class Clicks:
    """One session's pitch clicks (pitch_clicks.yaml, rallytrack SPEC 4.1's format with bowltarget's names)."""

    points: dict[str, np.ndarray]
    size: tuple[int, int] = (1920, 1080)
    source: str = ""
    clicked_by: str = ""
    clip: str = ""
    frame: int | None = None

    @property
    def n_points(self) -> int:
        return len(self.points)


def _point3(name: str) -> np.ndarray:
    x, y = pt.POINTS[name]
    return np.array([x, y, 0.0])


def _general(P: np.ndarray) -> bool:
    """True when some 4 of the points have no 3 in a line."""
    def col(a, b, c):
        return abs((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])) < 1e-6

    for q in itertools.combinations(range(len(P)), 4):
        pts = P[list(q)]
        if not any(col(*pts[list(t)]) for t in itertools.combinations(range(4), 3)):
            return True
    return False


def check_clicks(clicks: Clicks) -> None:
    """Plain-word errors: unknown names, fewer than 4 points, or every point on too few lines."""
    for n in clicks.points:
        if n not in pt.POINTS:
            raise DeliveryError(f"pitch clicks: {n!r} is not a named point; use one of {', '.join(pt.POINT_ORDER)}")
    if clicks.n_points < MIN_POINTS:
        raise DeliveryError(f"pitch clicks: {clicks.n_points} named points; the camera needs at least {MIN_POINTS}, "
                            "no 3 of them in a line")
    P = np.array([pt.POINTS[n] for n in clicks.points])
    if not _general(P):
        raise DeliveryError("pitch clicks: the named points must include 4 with no 3 in a line; click a crease "
                            "corner at the other end")


def click_residuals_px(cam: Camera, clicks: Clicks) -> np.ndarray:
    names = list(clicks.points)
    X = np.array([_point3(n) for n in names])
    q = np.array([clicks.points[n] for n in names])
    pr = cam.project(X) - q
    pr[~np.isfinite(pr)] = 1e3
    return pr


def _residuals(p: np.ndarray, base: Camera, clicks: Clicks, sd: float, f0: float) -> np.ndarray:
    cam = base.perturbed(p)
    pr = click_residuals_px(cam, clicks)
    return np.concatenate([pr.ravel() / sd, [math.log(cam.f / f0) / FOV_REL_SD]])


@dataclass
class PitchMap:
    """The solved camera with its covariance and how it was made."""

    cam: Camera
    cov: np.ndarray  # 7 x 7
    click_sd_px: float
    click_sd_basis: str
    resid_px: np.ndarray
    n_points: int
    warnings: list[str] = field(default_factory=list)
    provenance: dict[str, Any] = field(default_factory=dict)

    @property
    def rms_px(self) -> float:
        return float(np.sqrt(np.mean(self.resid_px ** 2))) if self.resid_px.size else float("nan")


def solve(clicks: Clicks, hfov_deg: float = HFOV_DEG, click_sd_px: float | None = None) -> PitchMap:
    """The camera from one session's pitch clicks."""
    check_clicks(clicks)
    w, h = clicks.size
    f0 = focal_from_hfov(w, hfov_deg)
    names = list(clicks.points)
    src = np.array([pt.POINTS[n] for n in names])
    dst = np.array([clicks.points[n] for n in names])
    base = camera_from_homography(homography(src, dst), w, h, f0)
    if not np.all(np.isfinite(base.project(np.c_[src, np.zeros(len(src))]))):
        raise DeliveryError("pitch clicks: no camera puts every clicked point in front of the lens; check the names")
    sd = CLICK_SD_PX if click_sd_px is None else float(click_sd_px)
    basis = "ASSUMED 1.5 px (fewer than 6 named points)" if click_sd_px is None else "given"
    p = np.zeros(7)
    for _ in range(3):
        res = least_squares(_residuals, p, args=(base, clicks, sd, f0), method="lm",
                            x_scale=np.r_[[1e-3] * 3, [0.05] * 3, [0.01]])
        p = res.x
        if click_sd_px is None and len(names) >= MEASURED_POINTS:
            pr = click_residuals_px(base.perturbed(p), clicks)
            new = max(CLICK_SD_MIN_PX, math.sqrt(float((pr ** 2).sum()) / max(1, pr.size - 7)))
            basis = "from the residuals (6 or more named points), never below 0.5 px"
            if abs(new - sd) < 1e-3:
                sd = new
                break
            sd = new
        else:
            break
    cam = base.perturbed(p)
    J = _jacobian(lambda q: _residuals(q, cam, clicks, sd, f0), np.zeros(7))
    cov = np.linalg.pinv(J.T @ J)
    pr = click_residuals_px(cam, clicks)
    pm = PitchMap(cam=cam, cov=cov, click_sd_px=sd, click_sd_basis=basis, resid_px=pr, n_points=len(names),
                  provenance={"source": clicks.source, "clicked_by": clicks.clicked_by, "clip": clicks.clip,
                              "frame": clicks.frame})
    if pr.size and float(np.sqrt(np.mean(pr ** 2))) > RESID_WARN_PX:
        pm.warnings.append(f"the named clicks fit to {float(np.sqrt(np.mean(pr ** 2))):.1f} px, over "
                           f"{RESID_WARN_PX:.0f} px: check them")
    if not any(n.startswith("mark_") for n in names):
        pm.warnings.append("no tape marks clicked: the map is held by the creases at the two ends only")
    return pm


def map_cov_at(pm: PitchMap, xy: np.ndarray, height_m: float = BALL_R_M) -> np.ndarray:
    """(n, 2, 2) the pitch map's own covariance of the pitch point at height_m seen at each true (x, y)."""
    xy = np.atleast_2d(xy)
    X = np.c_[xy, np.full(len(xy), height_m)]
    uv = pm.cam.project(X)
    J = plane_point_jacobian(pm.cam, uv, height_m)
    return np.einsum("nik,kl,njl->nij", J, pm.cov, J)


def map_table(pm: PitchMap) -> list[dict[str, Any]]:
    """At each place on the middle-stump line: depth, ball px, cm per px along and across, how 1 cm of height reads
    along the pitch, and the map's own SD along and across (PREDICTED from the click SD)."""
    cam = pm.cam
    out = []
    for name, y in PLACES:
        X = np.array([[0.0, y, BALL_R_M]])
        depth = float(cam.depth(X)[0])
        J = metres_per_px(cam, X[:, :2], BALL_R_M)[0]
        along_px, across_px = abs(J[1, 1]), abs(J[0, 0])
        uv0, uv1 = cam.project(X)[0], cam.project(X + [0, 0, 0.01])[0]
        mc = map_cov_at(pm, X[:, :2], BALL_R_M)[0]
        out.append({"place": name, "y_m": round(y, 3), "depth_m": depth, "ball_px": 2 * BALL_R_M * cam.f / depth,
                    "along_cm_per_px": 100 * along_px, "across_cm_per_px": 100 * across_px,
                    "cm_height_reads_cm": 100 * abs(uv1[1] - uv0[1]) * along_px,
                    "map_sd_along_cm": 100 * math.sqrt(max(mc[1, 1], 0.0)),
                    "map_sd_across_cm": 100 * math.sqrt(max(mc[0, 0], 0.0))})
    return out


def mock_camera(width: int = 1920, height: int = 1080, hfov_deg: float = HFOV_DEG, x_m: float = 0.3,
                behind_m: float = 4.0, height_m: float = 3.0, look_at_y: float = 8.0) -> Camera:
    """bowltarget's MOCK phone: 4.0 m behind the bowler's stumps, 3.0 m up, 0.3 m right, looking at y = 8 m."""
    C = np.array([x_m, pt.PITCH_LENGTH_M + behind_m, height_m])
    return Camera(look_at(C, np.array([0.0, look_at_y, 0.0])), C, focal_from_hfov(width, hfov_deg), width, height)


def exact_clicks(cam: Camera, marks: bool = True, margin_px: float = 0.0) -> Clicks:
    """Noise-free clicks of every named point in frame (tape marks too when laid) under a camera."""
    pts = {}
    for n in pt.POINT_ORDER:
        if n.startswith("mark_") and not marks:
            continue
        uv = cam.project(_point3(n))[0]
        if np.all(np.isfinite(uv)) and margin_px <= uv[0] <= cam.width - 1 - margin_px and \
                margin_px <= uv[1] <= cam.height - 1 - margin_px:
            pts[n] = uv
    return Clicks(points=pts, size=(cam.width, cam.height), source="exact", clicked_by="design")
