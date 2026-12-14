"""The court's ground plane from clicked line corners: fit, errors, and what one pixel costs. Owner: aryan.

1. Fit. The homography H maps court (x, y, 1) to pixels. It starts from the normalised direct linear transform
   (Hartley and Zisserman, algorithm 4.2) and is then refined so the clicked pixels are matched as closely as
   possible (least squares on the reprojection error in pixels, the clicks being where the error is). Four points
   fix H exactly; more give a check.
2. Errors, all from the clicks themselves. The reprojection error (pixels) of each point; the click error
   sigma = sqrt(sum of squared residuals / (2n - 8)) when there are at least 6 points, else an ASSUMED 1.5 px;
   the leave-one-out error in metres (each point mapped through a fit that never saw it), the honest out-of-sample
   number.
3. Uncertainty of a mapped point. The clicks are jittered by sigma (seeded) and H refitted many times; a pixel
   mapped through every refit gives the homography's share of a landing's covariance. One more pixel of click error
   at a pixel p adds J J^T sigma_click^2, J being the 2x2 metres-per-pixel Jacobian of the inverse map at p.
4. What one pixel costs in the far service box: J at the box's middle, as metres of depth and of side per pixel.
   PREDICTED: it is a property of the solved geometry, not a measured landing.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import least_squares

from serve import court as ct
from serve.errors import NotEnoughDataError

MIN_POINTS = 4
MIN_POINTS_FOR_SIGMA = 6
ASSUMED_CLICK_SD_PX = 1.5  # ASSUMED click error for a court corner when too few points to measure it
N_DRAWS = 300
SEED = 20261213


def _normaliser(p: np.ndarray) -> np.ndarray:
    c = p.mean(axis=0)
    d = float(np.mean(np.linalg.norm(p - c, axis=1)))
    s = np.sqrt(2.0) / d if d > 0 else 1.0
    return np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1.0]])


def dlt(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """H with dst ~ H src (both (n, 2), n >= 4), normalised DLT."""
    src, dst = np.asarray(src, float), np.asarray(dst, float)
    Ts, Td = _normaliser(src), _normaliser(dst)
    a = np.c_[src, np.ones(len(src))] @ Ts.T
    b = np.c_[dst, np.ones(len(dst))] @ Td.T
    rows = []
    for (x, y, w), (u, v, q) in zip(a, b):
        rows.append([0, 0, 0, -q * x, -q * y, -q * w, v * x, v * y, v * w])
        rows.append([q * x, q * y, q * w, 0, 0, 0, -u * x, -u * y, -u * w])
    _, _, Vt = np.linalg.svd(np.asarray(rows))
    Hn = Vt[-1].reshape(3, 3)
    H = np.linalg.inv(Td) @ Hn @ Ts
    return H / H[2, 2]


def apply(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Points (n, 2) mapped through H."""
    p = np.atleast_2d(np.asarray(pts, float))
    q = np.c_[p, np.ones(len(p))] @ np.asarray(H, float).T
    return q[:, :2] / q[:, 2:3]


def refine(H0: np.ndarray, court_xy: np.ndarray, px: np.ndarray) -> np.ndarray:
    """H (court to pixels) refined to minimise the pixel reprojection error."""
    if len(px) <= MIN_POINTS:
        return H0
    h0 = (H0 / H0[2, 2]).ravel()[:8]

    def resid(h: np.ndarray) -> np.ndarray:
        return (apply(np.r_[h, 1.0].reshape(3, 3), court_xy) - px).ravel()

    sol = least_squares(resid, h0, method="lm", x_scale="jac")
    return np.r_[sol.x, 1.0].reshape(3, 3)


def fit(court_xy: np.ndarray, px: np.ndarray) -> np.ndarray:
    """H (court to pixels) from at least four court points and their clicked pixels."""
    court_xy, px = np.asarray(court_xy, float), np.asarray(px, float)
    if len(px) < MIN_POINTS:
        raise NotEnoughDataError(f"the court needs at least {MIN_POINTS} clicked corners, got {len(px)}: click more "
                                 "(spread over the near and the far end)")
    return refine(dlt(court_xy, px), court_xy, px)


def jacobian(H_inv: np.ndarray, uv: np.ndarray) -> np.ndarray:
    """2x2 metres per pixel of the pixel-to-court map at pixel uv (columns: d/du, d/dv)."""
    u, v = (float(x) for x in np.asarray(uv, float).ravel()[:2])
    e = 0.5
    a = apply(H_inv, [[u + e, v], [u - e, v], [u, v + e], [u, v - e]])
    return np.column_stack([(a[0] - a[1]) / (2 * e), (a[2] - a[3]) / (2 * e)])


@dataclass
class Calibration:
    names: list[str]
    court_xy: np.ndarray  # (n, 2) metres
    px: np.ndarray  # (n, 2) clicked pixels
    size: tuple[int, int]
    H: np.ndarray  # court to pixels
    H_inv: np.ndarray  # pixels to court
    resid_px: np.ndarray  # (n,) reprojection error per point
    click_sd_px: float
    click_sd_basis: str
    loo_m: np.ndarray  # (n,) leave-one-out error per point, nan when n < 5
    draws: np.ndarray = field(repr=False, default_factory=lambda: np.zeros((0, 3, 3)))  # pixel-to-court refits

    def to_court(self, uv: np.ndarray) -> np.ndarray:
        return apply(self.H_inv, uv)

    def to_pixels(self, xy: np.ndarray) -> np.ndarray:
        return apply(self.H, xy)

    def h_cov(self, uv: np.ndarray) -> np.ndarray:
        """2x2 covariance (m^2) of the court point at pixel uv from the homography's own uncertainty."""
        if not len(self.draws):
            return np.zeros((2, 2))
        p = np.r_[np.asarray(uv, float).ravel()[:2], 1.0]
        q = self.draws @ p
        xy = q[:, :2] / q[:, 2:3]
        return np.cov(xy.T)

    def point_cov(self, uv: np.ndarray, click_sd_px: float) -> np.ndarray:
        """2x2 covariance (m^2) of a clicked point: the homography's share plus the click's own."""
        J = jacobian(self.H_inv, uv)
        return self.h_cov(uv) + (click_sd_px ** 2) * (J @ J.T)


def calibrate(points: dict[str, list[float] | None], size: tuple[int, int], seed: int = SEED,
              n_draws: int = N_DRAWS) -> Calibration:
    """Fit the court from named clicks (None = could not see it), with its errors and its jittered refits."""
    unknown = [k for k in points if k not in ct.POINTS]
    if unknown:
        raise ValueError(f"unknown court point names {unknown}: use the names in serve/court.py POINTS")
    names = [k for k in ct.POINT_ORDER if points.get(k) is not None]
    court_xy = np.array([ct.POINTS[k] for k in names], float).reshape(-1, 2)
    px = np.array([points[k] for k in names], float).reshape(-1, 2)
    if not np.isfinite(px).all():
        raise ValueError("a clicked court point is not a finite pixel: re-click it")
    H = fit(court_xy, px)
    H_inv = np.linalg.inv(H)
    H_inv /= H_inv[2, 2]
    resid = np.linalg.norm(apply(H, court_xy) - px, axis=1)
    n = len(names)
    if n >= MIN_POINTS_FOR_SIGMA:
        sd, basis = float(np.sqrt(np.sum(resid ** 2) / (2 * n - 8))), "MEASURED from the reprojection residuals"
    else:
        sd, basis = ASSUMED_CLICK_SD_PX, f"ASSUMED (fewer than {MIN_POINTS_FOR_SIGMA} points)"
    loo = np.full(n, np.nan)
    if n >= MIN_POINTS + 1:
        for i in range(n):
            keep = np.arange(n) != i
            Hi = dlt(court_xy[keep], px[keep])
            loo[i] = float(np.linalg.norm(apply(np.linalg.inv(Hi), px[i:i + 1])[0] - court_xy[i]))
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_draws if sd > 0 else 0):
        Hd = dlt(court_xy, px + rng.normal(0.0, sd, px.shape))
        Hi = np.linalg.inv(Hd)
        draws.append(Hi / Hi[2, 2])
    return Calibration(names=names, court_xy=court_xy, px=px, size=(int(size[0]), int(size[1])), H=H, H_inv=H_inv,
                       resid_px=resid, click_sd_px=sd, click_sd_basis=basis, loo_m=loo,
                       draws=np.asarray(draws).reshape(-1, 3, 3))


def per_pixel(cal: Calibration, side: str = "deuce") -> dict[str, float]:
    """Metres of depth (y) and of side (x) one pixel of click error moves a bounce, at the middle of the far
    service box for a serve from `side`. PREDICTED."""
    x0, x1, y0, y1 = ct.box(side)
    mid = np.array([[(x0 + x1) / 2.0, (y0 + y1) / 2.0]])
    uv = cal.to_pixels(mid)[0]
    J = jacobian(cal.H_inv, uv)
    return {"at_x_m": float(mid[0, 0]), "at_y_m": float(mid[0, 1]), "at_px": [float(uv[0]), float(uv[1])],
            "depth_m_per_px": float(np.hypot(J[1, 0], J[1, 1])), "side_m_per_px": float(np.hypot(J[0, 0], J[0, 1]))}
