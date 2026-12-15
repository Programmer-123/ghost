"""The phone's camera from the court clicks: the pinhole, the click solve, its covariance and the map table.
Owner: aryan.

Model: a pinhole with square pixels, principal point at the frame centre, no distortion (ASSUMED; the mismatch
world plants a radial term the estimator does not have). 7 numbers: a small rotation (3, radians, applied to the
base rotation), the lens position (3, m) and the log focal length. One pixel convention everywhere: integer
coordinates are pixel centres and the top left pixel's centre is (0, 0), so the frame centre is ((W-1)/2, (H-1)/2).
The renderer (synth.py), the detector (detect.py) and this camera all use it.

The solve (SPEC 4.1): least squares over named-point clicks (2 residuals each) and line clicks (1 each: the distance
to the projected line), with a weak prior on the field of view (SD 8%, as bounce does), started from a homography of
the named points. bounce/floor.py's approach written again for a tennis court; bounce is not imported. Click SD: from
the residuals when there are 6 named points or more (never below 0.5 px), else ASSUMED 1.5 px. Covariance: click SD
squared times the inverse normal matrix (7 x 7).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.optimize import least_squares

from rallytrack import court as ct
from rallytrack.core import RallyError

HFOV_DEG = 69.4  # ASSUMED: the iPhone main lens in 16:9 video, unstabilised
FOV_REL_SD = 0.08  # the prior's relative SD on the focal length, as bounce
CLICK_SD_PX = 1.5  # ASSUMED when fewer than 6 named points
CLICK_SD_MIN_PX = 0.5
MIN_POINTS = 4
MEASURED_POINTS = 6
BALL_R_M = 0.0335  # sport.TENNIS.radius_m, typed here so the camera has no sport import
RESID_WARN_PX = 3.0
# The 7 places of the map table (SPEC 2): on the centre line.
PLACES: tuple[tuple[str, float], ...] = (
    ("near court, y = 2 m", 2.0), ("near service line", ct.Y_NEAR_SERVICE), ("near court, y = 9 m", 9.0),
    ("far court, y = 14 m", 14.0), ("far service line", ct.Y_FAR_SERVICE), ("far court, y = 21 m", 21.0),
    ("far baseline", ct.LENGTH_M))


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


def look_at(C: np.ndarray, target: np.ndarray, roll_deg: float = 0.0) -> np.ndarray:
    """World to camera rotation: camera x right, y down, z forward."""
    fwd = np.asarray(target, float) - np.asarray(C, float)
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    R = np.vstack([right, down, fwd])
    if roll_deg:
        R = rodrigues(fwd * math.radians(roll_deg)).T @ R.T
        R = R.T
    return R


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


# ---- clicks -------------------------------------------------------------------------------------------------------

@dataclass
class Clicks:
    """One session's court clicks (court_clicks.yaml, SPEC 4.1)."""

    points: dict[str, np.ndarray]
    lines: dict[str, list[np.ndarray]] = field(default_factory=dict)
    net_tape: list[np.ndarray] = field(default_factory=list)
    size: tuple[int, int] = (1920, 1080)
    source: str = ""
    clicked_by: str = ""
    clip: str = ""
    frame: int | None = None

    @property
    def n_points(self) -> int:
        return len(self.points)

    @property
    def n_line_clicks(self) -> int:
        return sum(len(v) for v in self.lines.values())


def _point3(name: str) -> np.ndarray:
    x, y = ct.POINTS[name]
    return np.array([x, y, 0.0])


def check_clicks(clicks: Clicks) -> None:
    """Plain-word errors: unknown names, fewer than 4 points, or every point on one line."""
    for n in clicks.points:
        if n not in ct.POINTS:
            raise RallyError(f"court clicks: {n!r} is not a named point; use one of {', '.join(ct.POINT_ORDER)}")
    for n in clicks.lines:
        if n not in ct.LINES:
            raise RallyError(f"court clicks: {n!r} is not a named line; use one of {', '.join(ct.LINES)}")
    if clicks.n_points < MIN_POINTS:
        raise RallyError(f"court clicks: {clicks.n_points} named points; the camera needs at least {MIN_POINTS}, "
                         "no 3 of them in a line")
    P = np.array([ct.POINTS[n] for n in clicks.points])
    if not _general(P):
        raise RallyError("court clicks: the named points must include 4 with no 3 in a line (all the clicked points "
                         "lie on too few lines); click a corner off that line")


def _general(P: np.ndarray) -> bool:
    """True when some 4 of the points have no 3 in a line."""
    n = len(P)
    import itertools

    def col(a, b, c):
        return abs((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])) < 1e-6

    for q in itertools.combinations(range(n), 4):
        pts = P[list(q)]
        if not any(col(*pts[list(t)]) for t in itertools.combinations(range(4), 3)):
            return True
    return False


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


def camera_from_homography(H: np.ndarray, width: int, height: int, f_prior: float) -> Camera:
    """A camera whose court-plane homography is H (court (x, y) to pixels), principal point at the centre."""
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
    R = np.column_stack([r1, r2, np.cross(r1, r2)])
    u, _, vt = np.linalg.svd(R)
    R = u @ vt
    if np.linalg.det(R) < 0:
        R = u @ np.diag([1, 1, -1]) @ vt
    return Camera(R, -R.T @ t, f, width, height)


def _line_resid(cam: Camera, name: str, q: np.ndarray) -> float:
    x0, y0, x1, y1 = ct.LINES[name]
    a = cam.project(np.array([[x0, y0, 0.0], [x1, y1, 0.0]]))
    if not np.all(np.isfinite(a)):
        return 1e3
    d = a[1] - a[0]
    n = math.hypot(*d)
    return 0.0 if n < 1e-9 else float((d[0] * (q[1] - a[0][1]) - d[1] * (q[0] - a[0][0])) / n)


def click_residuals_px(cam: Camera, clicks: Clicks) -> tuple[np.ndarray, np.ndarray]:
    """(point residuals (n, 2) px, line residuals (m,) px) of the clicks under a camera."""
    names = list(clicks.points)
    if names:
        X = np.array([_point3(n) for n in names])
        q = np.array([clicks.points[n] for n in names])
        pr = cam.project(X) - q
        pr[~np.isfinite(pr)] = 1e3
    else:
        pr = np.zeros((0, 2))
    lr = np.array([_line_resid(cam, n, q) for n, qs in clicks.lines.items() for q in qs])
    return pr, lr


def _residuals(p: np.ndarray, base: Camera, clicks: Clicks, sd: float, f0: float) -> np.ndarray:
    cam = base.perturbed(p)
    pr, lr = click_residuals_px(cam, clicks)
    return np.concatenate([pr.ravel() / sd, lr / sd, [math.log(cam.f / f0) / FOV_REL_SD]])


@dataclass
class CourtMap:
    """The solved camera with its covariance and how it was made."""

    cam: Camera
    cov: np.ndarray  # 7 x 7
    click_sd_px: float
    click_sd_basis: str
    resid_px: np.ndarray  # point residuals (n, 2)
    line_resid_px: np.ndarray
    n_points: int
    n_line_clicks: int
    warnings: list[str] = field(default_factory=list)
    provenance: dict[str, Any] = field(default_factory=dict)

    @property
    def rms_px(self) -> float:
        r = np.concatenate([self.resid_px.ravel(), self.line_resid_px])
        return float(np.sqrt(np.mean(r ** 2))) if r.size else float("nan")

    def samples(self, n: int, rng: np.random.Generator) -> list[Camera]:
        d = rng.multivariate_normal(np.zeros(7), 0.5 * (self.cov + self.cov.T), size=n, method="svd")
        return [self.cam.perturbed(x) for x in d]


def solve(clicks: Clicks, hfov_deg: float = HFOV_DEG, click_sd_px: float | None = None) -> CourtMap:
    """The camera from one session's clicks (SPEC 4.1)."""
    check_clicks(clicks)
    w, h = clicks.size
    f0 = focal_from_hfov(w, hfov_deg)
    names = list(clicks.points)
    src = np.array([ct.POINTS[n] for n in names])
    dst = np.array([clicks.points[n] for n in names])
    base = camera_from_homography(homography(src, dst), w, h, f0)
    if not np.all(np.isfinite(base.project(np.c_[src, np.zeros(len(src))]))):
        raise RallyError("court clicks: no camera puts every clicked point in front of the lens; check the names")
    sd = CLICK_SD_PX if click_sd_px is None else float(click_sd_px)
    basis = "ASSUMED 1.5 px (fewer than 6 named points)" if click_sd_px is None else "given"
    p = np.zeros(7)
    for _ in range(2):
        res = least_squares(_residuals, p, args=(base, clicks, sd, f0), method="lm", x_scale=np.r_[[1e-3] * 3,
                                                                                                  [0.05] * 3, [0.01]])
        p = res.x
        if click_sd_px is None and len(names) >= MEASURED_POINTS:
            pr, lr = click_residuals_px(base.perturbed(p), clicks)
            n = pr.size + lr.size
            new = max(CLICK_SD_MIN_PX, math.sqrt(float((pr ** 2).sum() + (lr ** 2).sum()) / max(1, n - 7)))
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
    pr, lr = click_residuals_px(cam, clicks)
    cm = CourtMap(cam=cam, cov=cov, click_sd_px=sd, click_sd_basis=basis, resid_px=pr, line_resid_px=lr,
                  n_points=len(names), n_line_clicks=clicks.n_line_clicks,
                  provenance={"source": clicks.source, "clicked_by": clicks.clicked_by, "clip": clicks.clip,
                              "frame": clicks.frame})
    cm.warnings = map_warnings(cm, clicks)
    return cm


def _jacobian(fun, p: np.ndarray, eps: np.ndarray | None = None) -> np.ndarray:
    eps = np.r_[[1e-5] * 3, [1e-4] * 3, [1e-5]] if eps is None else eps
    cols = []
    for k in range(len(p)):
        d = np.zeros(len(p))
        d[k] = eps[k]
        cols.append((fun(p + d) - fun(p - d)) / (2 * eps[k]))
    return np.column_stack(cols)


def map_warnings(cm: CourtMap, clicks: Clicks) -> list[str]:
    out = []
    pr = cm.resid_px
    if pr.size:
        sd = float(np.sqrt(np.mean(pr ** 2)))
        if sd > RESID_WARN_PX:
            out.append(f"the named clicks fit to {sd:.1f} px, over {RESID_WARN_PX:.0f} px: check them")
        q = np.array([clicks.points[n] for n in clicks.points])
        r = np.hypot(q[:, 0] - cm.cam.cx, q[:, 1] - cm.cam.cy)
        e = np.hypot(pr[:, 0], pr[:, 1])
        if len(r) >= 6 and np.std(r) > 0 and np.corrcoef(r, e)[0, 1] > 0.7 and e.max() > 1.5:
            out.append("residuals grow with distance from the frame centre: a sign of lens distortion")
    return out


# ---- what the map says before any ball is tracked -------------------------------------------------------------------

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


def map_cov_at(cm: CourtMap, xy: np.ndarray, height_m: float = BALL_R_M) -> np.ndarray:
    """(n, 2, 2) the court map's own covariance of the court point at height_m seen at each true (x, y)."""
    xy = np.atleast_2d(xy)
    X = np.c_[xy, np.full(len(xy), height_m)]
    uv = cm.cam.project(X)
    J = plane_point_jacobian(cm.cam, uv, height_m)
    return np.einsum("nik,kl,njl->nij", J, cm.cov, J)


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


def map_table(cm: CourtMap, diameter_m: float = 2 * BALL_R_M) -> list[dict[str, Any]]:
    """SPEC 2's columns at the 7 places on the centre line: depth, ball px, cm per px along and across, how 1 cm of
    height reads along the court, and the map's own SD along and across."""
    cam = cm.cam
    out = []
    for name, y in PLACES:
        X = np.array([[0.0, y, diameter_m / 2]])
        depth = float(cam.depth(X)[0])
        J = metres_per_px(cam, X[:, :2], diameter_m / 2)[0]
        along_px = abs(J[1, 1])  # court metres per pixel of v
        across_px = abs(J[0, 0])  # per pixel of u
        uv0 = cam.project(X)[0]
        uv1 = cam.project(X + [0, 0, 0.01])[0]
        height_reads = abs(uv1[1] - uv0[1]) * along_px  # m along per cm of height
        mc = map_cov_at(cm, X[:, :2], diameter_m / 2)[0]
        out.append({"place": name, "y_m": round(y, 3), "depth_m": depth, "ball_px": diameter_m * cam.f / depth,
                    "along_cm_per_px": 100 * along_px, "across_cm_per_px": 100 * across_px,
                    "cm_height_reads_cm": 100 * height_reads, "map_sd_along_cm": 100 * math.sqrt(mc[1, 1]),
                    "map_sd_across_cm": 100 * math.sqrt(mc[0, 0])})
    return out


def tape_band(cam: Camera, x: float = 0.0, h_m: float = 0.0) -> tuple[float, float] | None:
    """The court y range (at height h_m, on the line x) the net tape hides: rays from the lens that pass through the
    tape's height band at the net plane come down on the far side between these two y values (SPEC 2, point 5c)."""
    top = float(ct.net_top(x))
    ys = []
    for z in (top - ct.TAPE_DEPTH_M, top):
        # the ray from C through (x, NET_Y, z) continued to height h_m
        dy = ct.NET_Y_M - cam.C[1]
        dz = z - cam.C[2]
        if dz >= 0:
            ys.append(float("inf"))
            continue
        s = (h_m - cam.C[2]) / dz
        ys.append(float(cam.C[1] + s * dy))
    lo, hi = sorted(ys)
    if not math.isfinite(lo):
        return None
    return lo, hi


def design_camera(width: int = 1920, height: int = 1080, hfov_deg: float = HFOV_DEG) -> Camera:
    """SPEC 2's planted camera (ASSUMED): 2.8 m up, 5.5 m behind the near baseline, 1.0 m right of the centre line,
    aimed at the centre line 15 m up the court."""
    C = np.array([1.0, -5.5, 2.8])
    return Camera(look_at(C, np.array([0.0, 15.0, 0.0])), C, focal_from_hfov(width, hfov_deg), width, height)


DESIGN_LINE_CLICKS: dict[str, list[tuple[float, float]]] = {
    "far_baseline": [(-2.0, ct.LENGTH_M), (2.0, ct.LENGTH_M)],
    "far_service_line": [(-2.0, ct.Y_FAR_SERVICE), (2.0, ct.Y_FAR_SERVICE)],
    "sgl_sideline_L": [(-ct.XS, 15.0), (-ct.XS, 21.0)], "sgl_sideline_R": [(ct.XS, 15.0), (ct.XS, 21.0)],
    "dbl_sideline_L": [(-ct.XD, 15.0), (-ct.XD, 21.0)], "dbl_sideline_R": [(ct.XD, 15.0), (ct.XD, 21.0)],
}


def exact_clicks(cam: Camera, line_clicks: bool = True, margin_px: float = 0.0) -> Clicks:
    """Noise-free clicks of every named point in frame (and the 12 design line clicks) under a camera."""
    pts = {}
    for n in ct.POINT_ORDER:
        uv = cam.project(_point3(n))[0]
        if np.all(np.isfinite(uv)) and margin_px <= uv[0] <= cam.width - 1 - margin_px and \
                margin_px <= uv[1] <= cam.height - 1 - margin_px:
            pts[n] = uv
    lines = {}
    if line_clicks:
        for n, xys in DESIGN_LINE_CLICKS.items():
            qs = [cam.project(np.array([x, y, 0.0]))[0] for x, y in xys]
            qs = [q for q in qs
                  if np.all(np.isfinite(q)) and 0 <= q[0] <= cam.width - 1 and 0 <= q[1] <= cam.height - 1]
            if qs:
                lines[n] = qs
    return Clicks(points=pts, lines=lines, size=(cam.width, cam.height), source="exact", clicked_by="design")


def design_map(width: int = 1920, height: int = 1080, line_clicks: bool = True, sd_px: float = 1.5) -> CourtMap:
    """The court map of SPEC 2: exact clicks of the design camera, the covariance at sd_px per click."""
    cam = design_camera(width, height)
    clicks = exact_clicks(cam, line_clicks)
    f0 = focal_from_hfov(width, HFOV_DEG)
    J = _jacobian(lambda q: _residuals(q, cam, clicks, sd_px, f0), np.zeros(7))
    cov = np.linalg.pinv(J.T @ J)
    return CourtMap(cam=cam, cov=cov, click_sd_px=sd_px, click_sd_basis="design", resid_px=np.zeros((0, 2)),
                    line_resid_px=np.zeros(0), n_points=clicks.n_points, n_line_clicks=clicks.n_line_clicks)
