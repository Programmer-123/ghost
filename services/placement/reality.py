"""The 11 Dec check: a behind-the-player 1x placement that reproduces what that frame showed. Owner: aryan.

aryan's 11 Dec 2026 session (IMG_2557.MOV, 1920 x 1080 at 60 fps, iPhone behind him) could not be mapped. What its
frame showed (OBSERVED, relayed by the lead and the bounce and wall point reports; the clip is no longer here):
  O1  the front-left floor corner sat about 17 px outside the left edge;
  O2  the front wall out line was above the top of the picture;
  O3  the floor was seen only to about 3.8 m from the front wall (3.79 m by bounce's PREDICTED floor map);
  O4  the front-right corner's tin and service points at (1148.8, 722.8) and (1151.6, 479.6) px: where the fitted
      tin and service lines meet the fitted corner line (wallpoint60_real_report.md, a line fit, not clicks);
  O5  the ball about 7.4 px across where it stops at the front wall, 0.54 to 0.80 m up (the same report, by eye).
The fit: position (x, z, height) and aim (yaw, pitch) of a pinhole 1x lens with no roll, least squares on O1, O3 and
O4 (each over its sd), with O2 as a one-sided penalty. O5 and the left corner's tin and service pixels are not in
the fit: they are the check. It is a sanity check of the model, not proof: the frame cannot fix the lens's field of
view (every preset fits as well, at a different distance and height), and O3 itself came from a PREDICTED map.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from placement import court
from placement.camera import camera
from placement.evaluate import Placement, evaluate

FRAME = (1920, 1080)
O1_U_PX, O1_SD = -17.0, 10.0
O3_Z_M, O3_SD = 3.8, 0.1
O4 = {"tin_right": (1148.8, 722.8), "service_right": (1151.6, 479.6)}
O4_SD = 5.0
O5_BALL_PX = 7.4
O5_STRIKE = (court.W - 1.0, 0.67, 0.0)  # 11 Dec strikes: 0.2 to 1.8 m from the corner, 0.54 to 0.80 m up
SCRATCH_LEFT = {"tin_left": (-48.0, 712.8), "service_left": (-45.2, 462.9)}  # square-pixel extrapolation, +-5%
SCRATCH_TOL_PX = 0.05 * 6.40 * 182.0  # the report's +-5% of the distance from the corner, in px at the wall
HFOV_TRIES = (69.0, 64.0)  # the 1x preset, and bounce's note for a stabilised crop
BOUNCE_SAYS = {"height_m": 1.6, "pitch_deg": 0.0}  # the bounce report: "the phone level at 1.6 m" (PREDICTED map)


def _cam(p: np.ndarray, hfov: float):
    x, z, h, yaw, pitch = (float(v) for v in p)
    return camera(np.array([x, h, z]), yaw, pitch, hfov, *FRAME)


def residuals(p: np.ndarray, hfov: float) -> np.ndarray:
    c = _cam(p, hfov)
    fl = c.project(court.FLOOR_POINTS["front_left"])[0]
    seen = c.floor_seen_to_z()
    r = [(fl[0] - O1_U_PX) / O1_SD if np.isfinite(fl[0]) else 1e3,
         ((seen if seen is not None else 50.0) - O3_Z_M) / O3_SD]
    for n in ("out_left", "out_right"):
        v = c.project(court.WALL_POINTS[n])[0][1]
        r.append(max(0.0, (v if np.isfinite(v) else 1e3) + 5.0) / 5.0)  # O2: above the top, by 5 px or more
    for n, (u, v) in O4.items():
        q = c.project(court.WALL_POINTS[n])[0]
        r += [(q[0] - u) / O4_SD, (q[1] - v) / O4_SD]
    return np.nan_to_num(np.array(r, float), nan=1e3)


def fit(hfov: float) -> dict[str, Any]:
    from scipy.optimize import least_squares

    best = None
    for z0 in (7.0, 8.5, 10.0):
        for x0 in (4.0, 5.5):
            sol = least_squares(residuals, np.array([x0, z0, 1.5, 0.0, 0.0]), args=(hfov,),
                                bounds=([0.0, 3.0, 0.2, -45.0, -30.0], [court.W, 14.0, 3.0, 45.0, 30.0]))
            if best is None or sol.cost < best.cost:
                best = sol
    assert best is not None
    x, z, h, yaw, pitch = (float(v) for v in best.x)
    c = _cam(best.x, hfov)
    fl = c.project(court.FLOOR_POINTS["front_left"])[0]
    outs = {n: float(c.project(court.WALL_POINTS[n])[0][1]) for n in ("out_left", "out_right")}
    ball = c.f * court.BALL_D_M / float(c.depth(np.array([O5_STRIKE]))[0])
    left = {n: [round(float(v), 1) for v in c.project(court.WALL_POINTS[n])[0]] for n in SCRATCH_LEFT}
    left_gap = max(abs(left[n][0] - SCRATCH_LEFT[n][0]) for n in SCRATCH_LEFT)
    pl = Placement("1x", hfov, x, z, h, yaw, pitch, *FRAME)
    rep = evaluate(pl)
    seen = c.floor_seen_to_z()
    checks = [
        {"id": "O1", "what": "front-left floor corner just outside the left edge (about -17 px)",
         "model": round(float(fl[0]), 1), "observed": O1_U_PX, "bar": "-60 to 0 px", "ok": bool(-60.0 <= fl[0] < 0.0)},
        {"id": "O2", "what": "the out line above the top of the picture (v < 0)",
         "model": round(max(outs.values()), 1), "observed": "above the top", "bar": "v < 0",
         "ok": bool(max(outs.values()) < 0.0)},
        {"id": "O3", "what": "floor seen only to about 3.8 m from the front wall",
         "model": None if seen is None else round(seen, 2), "observed": O3_Z_M, "bar": "3.8 +- 0.2 m",
         "ok": bool(seen is not None and abs(seen - O3_Z_M) <= 0.2)},
        {"id": "O4", "what": "front-right corner's tin and service pixels (line fit), worst error in px",
         "model": round(max(float(np.hypot(*(c.project(court.WALL_POINTS[n])[0] - np.array(uv))))
                            for n, uv in O4.items()), 2), "observed": "0 (within 5 px sd)", "bar": "<= 10 px",
         "ok": bool(max(float(np.hypot(*(c.project(court.WALL_POINTS[n])[0] - np.array(uv))))
                        for n, uv in O4.items()) <= 10.0)},
        {"id": "O5", "what": "OUT OF FIT: the ball's width at an 11 Dec strike (0.67 m up, 1 m from the corner)",
         "model": round(ball, 2), "observed": O5_BALL_PX, "bar": "7.4 +- 1.0 px",
         "ok": bool(abs(ball - O5_BALL_PX) <= 1.0)},
        {"id": "O6", "what": "OUT OF FIT: the left corner's tin and service u against the report's square-pixel "
                             "extrapolation (stated good to +-5%, about 58 px)",
         "model": left, "observed": {k: list(v) for k, v in SCRATCH_LEFT.items()}, "bar": "u within 58 px",
         "ok": bool(left_gap <= SCRATCH_TOL_PX)},
    ]
    return {"hfov_deg": hfov, "cost": round(float(best.cost), 4), "rms_sd": round(float(np.sqrt(np.mean(
            best.fun ** 2))), 3), "placement_court_xyz_m": [round(x, 2), round(h, 2), round(z, 2)],
            "from_forehand_wall_m": round(court.W - x, 2), "from_front_wall_m": round(z, 2), "height_m": round(h, 2),
            "yaw_deg": round(yaw, 1), "pitch_deg": round(pitch, 1), "checks": checks,
            "all_ok": all(ch["ok"] for ch in checks), "planner_verdict": _verdict(rep), "report": rep}


def _verdict(rep: dict[str, Any]) -> dict[str, Any]:
    return {"passes_all": rep["passes_all"], "wall_solvable": rep["wall"]["solvable"],
            "wall_missing": rep["wall"]["missing"], "floor_solvable": rep["floor"]["solvable"],
            "floor_missing": rep["floor"]["missing"], "zone_in_view": f"{rep['zone']['n_in_view']} of "
            f"{rep['zone']['n_points']}", "body_in_view": rep["body"]["all_in_view"],
            "ball_px": rep["ball"]["px_at_target"]}


def check() -> dict[str, Any]:
    """The 11 Dec reality check for each 1x field of view tried (PREDICTED fits of OBSERVED numbers)."""
    fits = [fit(h) for h in HFOV_TRIES]
    return {"label": "PREDICTED", "report_only": True, "observed_basis": __doc__.split("\n\n")[1].strip(),
            "bounce_report_says": BOUNCE_SAYS, "fits": fits, "all_ok": all(f["all_ok"] for f in fits),
            "note": "a sanity check of the model, not proof: every field of view fits about as well, at a different "
                    "distance and height, and O3 came from a PREDICTED floor map"}
