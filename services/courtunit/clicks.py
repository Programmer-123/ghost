"""The --clicks fallback: fit the camera to court points a person clicked (mapclick's page), not to found lines.
Owner: aryan.

The camera (lens position, yaw, pitch, roll, focal length) is fitted by robust least squares to the clicked pixels of
the named court points, from the best of a grid of starts (fit.py's grid). Clicked points are MEASURED (a person's
clicks; courtunit cannot check that a click is on the right mark). Points not clicked are placed by the fitted
camera: PREDICTED, with the ASSUMED standard court sizes.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
from scipy.optimize import least_squares

from courtunit import court as ct
from courtunit import fit as ft
from courtunit.camera import NOMINAL_FOV_DEG, focal_from_fov, fov_from_focal

CLICK_RMS_MAX_PX = 6.0  # 3 click sds of 2 px at 1080p, mapclick's flag bar. ASSUMED
PLAUSIBLE_RMS_PX = 3.0  # other starts that fit the clicks this well count as plausible cameras. ASSUMED


def _residuals(p: np.ndarray, P: np.ndarray, uv: np.ndarray, w: int, h: int, f0: float, f_sd: float) -> np.ndarray:
    pr = ft._project_many(P, p[None, :], w, h)[0]
    r = np.where(np.isfinite(pr), pr - uv, 500.0).ravel()
    return np.concatenate([r, [(p[6] - np.log(f0)) / f_sd, p[5] / ft.ROLL_SD_DEG]])


def fit_clicks(clicked: dict[str, list[float]], width: int, height: int, camera: str,
               fov_deg: float | None = None) -> ft.Fit:
    names = [n for n in clicked if n in ct.POINTS]
    if len(names) < 4:
        return ft.Fit(False, None, f"{len(names)} clicked court points; the camera needs 4 or more (better 6)")
    P = np.array([ct.POINTS[n] for n in names], float)
    uv = np.array([clicked[n] for n in names], float)
    lv = SimpleNamespace(w=width, h=height)
    fovs = (float(fov_deg),) if fov_deg else ft.FOVS_NO_SIDECAR
    f0 = focal_from_fov(width, height, fov_deg or NOMINAL_FOV_DEG)
    f_sd = ft.FOCAL_SD["given" if fov_deg else "free"]
    poses = ft._grid(camera, fovs, lv)
    pr = ft._project_many(P, poses, width, height)
    rms = np.sqrt(np.nanmean(np.where(np.isfinite(pr), (pr - uv) ** 2, 1e8), axis=(1, 2)))
    starts = ft._distinct(poses, np.argsort(rms), 6)
    lo, hi = ft._bounds(camera, lv)
    results = []
    for p0 in starts:
        p0 = np.clip(p0, lo + 1e-6, hi - 1e-6)
        res = least_squares(_residuals, p0, args=(P, uv, width, height, f0, f_sd if fov_deg else 0.6),
                            loss="soft_l1", f_scale=3.0, bounds=(lo, hi), max_nfev=200,
                            x_scale=np.array([0.3, 0.3, 0.3, 1.0, 1.0, 1.0, 0.05]))
        e = ft._project_many(P, res.x[None, :], width, height)[0] - uv
        err = np.hypot(e[:, 0], e[:, 1])
        results.append((float(np.sqrt(np.nanmean(err ** 2))) if np.all(np.isfinite(err)) else np.inf, res.x, err))
    results.sort(key=lambda r: r[0])
    best_rms, p, err = results[0]
    cam = ft._cam(p, width, height)
    if not np.isfinite(best_rms) or best_rms > CLICK_RMS_MAX_PX:
        worst = names[int(np.nanargmax(err))] if np.any(np.isfinite(err)) else names[0]
        return ft.Fit(False, cam, f"the clicks do not agree with one camera and the standard court (rms "
                                  f"{best_rms:.1f} px, allowed {CLICK_RMS_MAX_PX:.0f}; worst {worst}): a mis-click "
                                  "or a wrong name?")
    plausible = [cam] + [ft._cam(r[1], width, height) for r in results[1:]
                         if r[0] <= max(PLAUSIBLE_RMS_PX, 1.5 * best_rms)
                         and (np.linalg.norm(r[1][:3] - p[:3]) > 0.3 or np.max(np.abs(r[1][3:5] - p[3:5])) > 2.0)]
    why = (f"{len(names)} clicked court points fit one camera to {best_rms:.1f} px rms (allowed "
           f"{CLICK_RMS_MAX_PX:.0f}): {', '.join(names)}")
    if len(names) < 6:
        why += "; fewer than 6 clicks leave the camera loose"
    out = ft.Fit(True, cam, why, 0.0, 1.0, {}, 0.0, fov_from_focal(width, height, cam.f), plausible)
    return out
