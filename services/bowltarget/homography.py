"""The pitch's ground plane from clicked crease corners: fit, errors, and a pitching point's uncertainty. Owner: aryan.

Copied from services/serve/homography.py (the tennis serve table, aryan, 13 Dec 2026) with credit, because nothing
outside serve may import it (serve/tests/test_isolation.py). Only the named points changed: the crease corners of
pitch.py instead of the tennis court's line corners. tests/test_homography.py checks the copy still gives serve's
answer on the same numbers. The method, as serve states it:

1. Fit. H maps pitch (x, y, 1) to pixels: the normalised direct linear transform (Hartley and Zisserman, algorithm
   4.2), then refined so the clicked pixels are matched as closely as possible (least squares on the reprojection
   error in pixels). Four points fix H exactly; more give a check. Four of them must have no three on one line.
2. Errors, all from the clicks themselves: the reprojection error of each point; the click error sigma =
   sqrt(sum of squared residuals / (2n - 8)) when there are at least 6 points, else an ASSUMED 1.5 px; the
   leave-one-out error in metres (each point mapped through a fit that never saw it).
3. Uncertainty of a mapped point. The clicks are jittered by sigma (seeded) and H refitted many times; a pixel
   mapped through every refit gives the homography's share of a pitching point's covariance. One more pixel of
   click error at a pixel p adds J J^T sigma_click^2, J being the 2x2 metres-per-pixel Jacobian of the inverse map.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import least_squares

from bowltarget import pitch as pt

MIN_POINTS = 4
MIN_POINTS_FOR_SIGMA = 6
ASSUMED_CLICK_SD_PX = 1.5  # ASSUMED click error for a crease corner when too few points to measure it
N_DRAWS = 300
SEED = 20261215


class CalibrationError(ValueError):
    """Too few, or badly placed, crease corners to fix the pitch."""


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


def refine(H0: np.ndarray, pitch_xy: np.ndarray, px: np.ndarray) -> np.ndarray:
    """H (pitch to pixels) refined to minimise the pixel reprojection error."""
    if len(px) <= MIN_POINTS:
        return H0
    h0 = (H0 / H0[2, 2]).ravel()[:8]

    def resid(h: np.ndarray) -> np.ndarray:
        return (apply(np.r_[h, 1.0].reshape(3, 3), pitch_xy) - px).ravel()

    sol = least_squares(resid, h0, method="lm", x_scale="jac")
    return np.r_[sol.x, 1.0].reshape(3, 3)


def fit(pitch_xy: np.ndarray, px: np.ndarray) -> np.ndarray:
    """H (pitch to pixels) from at least four pitch points and their clicked pixels."""
    pitch_xy, px = np.asarray(pitch_xy, float), np.asarray(px, float)
    if len(px) < MIN_POINTS:
        raise CalibrationError(f"the pitch needs at least {MIN_POINTS} clicked crease corners, got {len(px)}: click "
                               "more (both creases at the batter's end, and the bowler's popping crease if you can)")
    return refine(dlt(pitch_xy, px), pitch_xy, px)


def jacobian(H_inv: np.ndarray, uv: np.ndarray) -> np.ndarray:
    """2x2 metres per pixel of the pixel-to-pitch map at pixel uv (columns: d/du, d/dv)."""
    u, v = (float(x) for x in np.asarray(uv, float).ravel()[:2])
    e = 0.5
    a = apply(H_inv, [[u + e, v], [u - e, v], [u, v + e], [u, v - e]])
    return np.column_stack([(a[0] - a[1]) / (2 * e), (a[2] - a[3]) / (2 * e)])


@dataclass
class Calibration:
    names: list[str]
    pitch_xy: np.ndarray  # (n, 2) metres
    px: np.ndarray  # (n, 2) clicked pixels
    size: tuple[int, int]
    H: np.ndarray  # pitch to pixels
    H_inv: np.ndarray  # pixels to pitch
    resid_px: np.ndarray  # (n,) reprojection error per point
    click_sd_px: float
    click_sd_basis: str
    loo_m: np.ndarray  # (n,) leave-one-out error per point, nan when n < 5
    draws: np.ndarray = field(repr=False, default_factory=lambda: np.zeros((0, 3, 3)))  # pixel-to-pitch refits

    def to_pitch(self, uv: np.ndarray) -> np.ndarray:
        return apply(self.H_inv, uv)

    def to_pixels(self, xy: np.ndarray) -> np.ndarray:
        return apply(self.H, xy)

    def h_cov(self, uv: np.ndarray) -> np.ndarray:
        """2x2 covariance (m^2) of the pitch point at pixel uv from the homography's own uncertainty."""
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

    def summary(self) -> dict[str, object]:
        return {"n_points": len(self.names), "names": list(self.names),
                "rms_px": float(np.sqrt(np.mean(self.resid_px ** 2))), "click_sd_px": self.click_sd_px,
                "click_sd_basis": self.click_sd_basis,
                "loo_max_m": None if not np.isfinite(self.loo_m).any() else float(np.nanmax(self.loo_m))}


def calibrate(points: dict[str, list[float] | None], size: tuple[int, int], seed: int = SEED,
              n_draws: int = N_DRAWS, known: dict[str, tuple[float, float]] | None = None) -> Calibration:
    """Fit the pitch from named clicks (None = could not see it), with its errors and its jittered refits.
    `known` is the name-to-metres table (pitch.POINTS unless a test gives another)."""
    table = known or pt.POINTS
    unknown = [k for k in points if k not in table]
    if unknown:
        raise CalibrationError(f"unknown pitch point names {unknown}: use the names in bowltarget/pitch.py POINTS")
    names = [k for k in table if points.get(k) is not None]
    if known is None and len(names) >= MIN_POINTS and not pt.spread_ok(names):
        raise CalibrationError("the clicked corners lie on too few lines to fix the pitch: click corners on both "
                               "the bowling crease and the popping crease (and the far end if you can see it)")
    pitch_xy = np.array([table[k] for k in names], float).reshape(-1, 2)
    px = np.array([points[k] for k in names], float).reshape(-1, 2)
    if not np.isfinite(px).all():
        raise CalibrationError("a clicked pitch point is not a finite pixel: re-click it")
    H = fit(pitch_xy, px)
    H_inv = np.linalg.inv(H)
    H_inv /= H_inv[2, 2]
    resid = np.linalg.norm(apply(H, pitch_xy) - px, axis=1)
    n = len(names)
    if n >= MIN_POINTS_FOR_SIGMA:
        sd, basis = float(np.sqrt(np.sum(resid ** 2) / (2 * n - 8))), "MEASURED from the reprojection residuals"
    else:
        sd, basis = ASSUMED_CLICK_SD_PX, f"ASSUMED (fewer than {MIN_POINTS_FOR_SIGMA} points)"
    loo = np.full(n, np.nan)
    if n >= MIN_POINTS + 1:
        for i in range(n):
            keep = np.arange(n) != i
            Hi = dlt(pitch_xy[keep], px[keep])
            loo[i] = float(np.linalg.norm(apply(np.linalg.inv(Hi), px[i:i + 1])[0] - pitch_xy[i]))
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_draws if sd > 0 else 0):
        Hd = dlt(pitch_xy, px + rng.normal(0.0, sd, px.shape))
        Hi = np.linalg.inv(Hd)
        draws.append(Hi / Hi[2, 2])
    return Calibration(names=names, pitch_xy=pitch_xy, px=px, size=(int(size[0]), int(size[1])), H=H, H_inv=H_inv,
                       resid_px=resid, click_sd_px=sd, click_sd_basis=basis, loo_m=loo,
                       draws=np.asarray(draws).reshape(-1, 3, 3))


__all__ = ["Calibration", "CalibrationError", "apply", "calibrate", "dlt", "fit", "jacobian"]
