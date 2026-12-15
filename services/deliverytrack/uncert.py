"""Considered covariance, inflation, the good length call and the ellipse test. Owner: aryan.

sigma_c, total and inside_ellipse are copied from services/rallytrack/uncert.py (rallytrack's isolation test forbids
importing it; a test compares them with that file's text). As there:

1. Fit part: P = (J' W J)^-1 at the solution.
2. Considered part: numbers held fixed but not known exactly. With Jc = d residuals / d considered and
   S = -(J' W J)^-1 J' W Jc, P_total = P + S Sigma_c S'. Considered: the camera's 7 numbers (click covariance), the
   common pixel shift (2, 1/sqrt(12) px each), kD (sport.py's cd SD), tc (0.5 ms), the clock numbers (3), the watch
   tie. pitch_cov_track is the same sum without the camera block.
3. Inflation: pitch_cov = COVER_K^2 P_total for "cusp" rows; the other methods get EXTRAP_K^2 more; the release
   speed's SD is SPEED_K times its total. The three are set once on development seeds by rallytrack's BARS.md 3 rule
   (the smallest on a 0.05 grid from 1.00 that puts at least 90% inside on development deliveries), then frozen.
4. The good length call (bowltarget's zone rule on the length axis): margin m = min(y - 6.00, 8.00 - y), + inside.
   "in" when m >= 2 sd_y, "out" when m <= -2 sd_y, else "unsure" (too close to call, never counted in).
"""

from __future__ import annotations

import numpy as np

from . import pitch as pt

# Set on development seeds (40 verdict sessions, settings all on) by rallytrack's rule, then frozen: COVER_K 1.20 put
# 90.0% of 201 "cusp" rows inside (84.1% at 1.00); EXTRAP_K 2.65 on top of it put 90% of the 14 other rows inside
# (71.4% at 1.00; a small sample); SPEED_K 1.15 put 90% inside the speed interval (87.4% at 1.00).
COVER_K = 1.20
EXTRAP_K = 2.65
SPEED_K = 1.15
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


def zone_call(length_m: float, sd_y: float, k: float = CALL_K) -> str:
    m = pt.length_margin(length_m)
    if m >= k * sd_y:
        return "in"
    if m <= -k * sd_y:
        return "out"
    return "unsure"


def inside_ellipse(err: np.ndarray, cov: np.ndarray, k2: float = 4.0) -> bool:
    try:
        q = float(err @ np.linalg.solve(cov, err))
    except np.linalg.LinAlgError:
        return False
    return q <= k2
