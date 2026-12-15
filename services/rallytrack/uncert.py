"""Considered covariance, inflation, and the in / out / unsure call (SPEC 4.7). Owner: aryan.

1. Fit part: P = (J' W J)^-1 at the solution.
2. Considered part: numbers held fixed but not known exactly. With Jc = d residuals / d considered and
   S = -(J' W J)^-1 J' W Jc, P_total = P + S Sigma_c S'. Considered: the camera's 7 numbers (click covariance), the
   common pixel shift (2, 1/sqrt(12) px each), kD (12%), tc (1 ms), the clock numbers (3), the watch tie.
   `landing_cov_track` is the same sum without the camera block.
3. Inflation: landing_cov = COVER_K^2 P_total for "cusp" rows; the other methods get EXTRAP_K^2 more. Both set once
   on development seeds by BARS.md 3's rule, then frozen.
4. A real session's calibration.json can only widen: scale = max(1, median(|error| / SD) / 0.6745) per axis.
5. The call per axis, as serve/zone.py does it: "out" when mx <= -2 sd_x or my <= -2 sd_y; "in" when mx >= 2 sd_x
   and my >= 2 sd_y; else "unsure". in_out_point is in when mx >= 0 and my >= 0; line_margin_m = min(mx, my).
"""

from __future__ import annotations

import numpy as np

from . import court as ct

# Set on development seeds by BARS.md 3's rule (the smallest on a 0.05 grid from 1.00), then frozen: 404 "cusp" rows
# of 40 development verdict sessions (all on) put 93.8% inside at 1.00; the other 121 rows needed 1.60 (93.4%).
COVER_K = 1.00
EXTRAP_K = 1.60
CALL_K = 2.0
PIXEL_SHIFT_SD = 1.0 / np.sqrt(12.0)

CONSIDERED = ("cam0", "cam1", "cam2", "cam3", "cam4", "cam5", "cam6", "shift_u", "shift_v", "kd", "tc", "d_clip",
              "t_ro", "invc", "watch")
CAM_ROWS = slice(0, 7)


def sigma_c(cam_cov: np.ndarray, kd: float, kd_rel_sd: float, tc_sd: float, clock_cov: np.ndarray,
            watch_tie_sd: float) -> np.ndarray:
    S = np.zeros((15, 15))
    S[0:7, 0:7] = 0.5 * (cam_cov + cam_cov.T)
    S[7, 7] = S[8, 8] = PIXEL_SHIFT_SD ** 2
    S[9, 9] = (kd * kd_rel_sd) ** 2
    S[10, 10] = tc_sd ** 2
    S[11:14, 11:14] = clock_cov
    S[14, 14] = watch_tie_sd ** 2
    return S


def total(P: np.ndarray, Jw: np.ndarray, Jc: np.ndarray, Sc: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(P_total, P_track): the fit covariance plus the considered part, with and without the camera block."""
    S = -P @ (Jw.T @ Jc)
    Pt = P + S @ Sc @ S.T
    Sc2 = Sc.copy()
    Sc2[CAM_ROWS, :] = 0.0
    Sc2[:, CAM_ROWS] = 0.0
    Ptr = P + S @ Sc2 @ S.T
    return Pt, Ptr


def inflate(cov: np.ndarray, method: str, cover_k: float = COVER_K, extrap_k: float = EXTRAP_K) -> np.ndarray:
    k = cover_k if method == "cusp" else cover_k * extrap_k
    return cov * k * k


def widen(cov: np.ndarray, scale_xy: tuple[float, float] | None) -> np.ndarray:
    """calibration.json's per-axis scales; never below 1."""
    if scale_xy is None:
        return cov
    s = np.diag([max(1.0, float(scale_xy[0])), max(1.0, float(scale_xy[1]))])
    return s @ cov @ s


def call(xy: np.ndarray, cov: np.ndarray, area: ct.Area) -> dict[str, object]:
    """in_out, in_out_point, close_call, line_margin_m for one point and its 2 x 2 covariance."""
    m = ct.margins(np.asarray(xy, float)[None, :], area)[0]
    mx, my = float(m[0]), float(m[1])
    sx, sy = float(np.sqrt(max(cov[0, 0], 0.0))), float(np.sqrt(max(cov[1, 1], 0.0)))
    if mx <= -CALL_K * sx or my <= -CALL_K * sy:
        res = "out"
    elif mx >= CALL_K * sx and my >= CALL_K * sy:
        res = "in"
    else:
        res = "unsure"
    return {"in_out": res, "in_out_point": "in" if (mx >= 0 and my >= 0) else "out", "close_call": res == "unsure",
            "line_margin_m": min(mx, my)}


def inside_ellipse(err: np.ndarray, cov: np.ndarray, k2: float = 4.0) -> bool:
    try:
        q = float(err @ np.linalg.solve(cov, err))
    except np.linalg.LinAlgError:
        return False
    return q <= k2
