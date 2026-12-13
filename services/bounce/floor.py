"""The floor map: the phone's camera, and so the floor plane's homography, with its error per pixel. Owner: aryan.

Two sources, never mixed:

1. Clicked court points (pilot_eye.yaml `floor_px`, or a file given with --floor-file). The camera (rotation 3,
   lens position 3, focal length 1, square pixels, principal point at the frame's centre, no distortion) is the
   least-squares fit of the clicks: each named point's projection should land on its click, each point clicked on
   a named line should sit on that line's projection. Click error CLICK_SD_PX (ASSUMED). The focal length has a
   weak prior (the nominal iPhone lens, FOCAL_REL_SD), which matters only when the clicks cannot fix it (all on one
   plane seen face on, as the front wall from behind). Four or more clicked FLOOR points from the session's own
   pilot_eye.yaml make a clicked floor map, the only map whose bounce numbers may be called MEASURED.
2. An autocal report (suggested.json from `python -m autocal.place`), only when asked for with --autocal. autocal
   is read as a file, never imported. Its camera is PREDICTED, so every number made with it is PREDICTED.

The map's covariance (from the fit, scaled up when the clicks fit worse than CLICK_SD_PX) gives each pixel's floor
error by sampling cameras: `pixel_sd_m`. `zone_report` says, for the bounce zone 5 to 9 m from the front wall,
how many centimetres one pixel is along the court and across it, and how far the map itself may be off there.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from bounce import court
from bounce.camera import Camera, focal_from_fov, look_at, rodrigues

CLICK_SD_PX = 2.0  # a click on a 1080p frame is good to about 2 px. ASSUMED
NOMINAL_FOV_DEG = 66.0  # the iPhone main lens in 16:9 video: 69.4 deg unstabilised, about 63 to 64 stabilised. ASSUMED
FOCAL_REL_SD = 0.08  # the prior's relative sd: covers 60 to 72 deg at 2 sd. ASSUMED
BALL_R_M = 0.020  # physics/ball.py BALL_DIAMETER_M / 2
MIN_FLOOR_CLICKS = 4
N_SAMPLES = 200
AUTOCAL_ANGLE_SD_DEG = 0.5  # autocal reports no rotation sd. ASSUMED
LOOK_TARGET = (3.2, 0.8, 0.0)


class FloorMapError(ValueError):
    """Clicks or a report that cannot make a floor map."""


@dataclass
class FloorMap:
    cam: Camera
    cov: np.ndarray  # 7 x 7 over [small rotation (3, rad), lens position (3, m), log focal length]
    source: str  # "clicks" or "autocal"
    label: str  # MEASURED_OK (clicked floor map from the session) or PREDICTED
    basis: str
    n_floor_points: int = 0
    rms_px: float = float("nan")
    details: dict[str, Any] = field(default_factory=dict)

    def perturbed(self, p: np.ndarray) -> Camera:
        R = rodrigues(p[:3]) @ self.cam.R
        return Camera(self.cam.f * math.exp(float(p[6])), self.cam.cx, self.cam.cy, R, self.cam.C + p[3:6],
                      self.cam.width, self.cam.height)

    def samples(self, n: int = N_SAMPLES, seed: int = 0) -> list[Camera]:
        rng = np.random.default_rng(seed)
        cov = 0.5 * (self.cov + self.cov.T)
        draws = rng.multivariate_normal(np.zeros(7), cov, size=n, method="svd")
        return [self.perturbed(d) for d in draws]

    def pixel_sd_m(self, uv: np.ndarray, height_m: float = BALL_R_M, cams: list[Camera] | None = None) -> np.ndarray:
        """(n, 2) sd in metres of the floor point (x across, z along) under each pixel, from the map alone."""
        cams = cams if cams is not None else self.samples()
        pts = np.stack([c.on_plane(uv, height_m)[:, [0, 2]] for c in cams])
        return np.nanstd(pts, axis=0)


MEASURED_OK = "clicked floor map"


def metres_per_px(cam: Camera, uv: np.ndarray, height_m: float = BALL_R_M) -> np.ndarray:
    """(n, 2, 2) Jacobian of the floor point (x, z) by the pixel (u, v)."""
    uv = np.atleast_2d(np.asarray(uv, float))
    e = 0.5
    out = np.zeros((len(uv), 2, 2))
    for k, d in enumerate(([e, 0.0], [0.0, e])):
        a = cam.on_plane(uv + d, height_m)[:, [0, 2]]
        b = cam.on_plane(uv - d, height_m)[:, [0, 2]]
        out[:, :, k] = (a - b) / (2 * e)
    return out


def _line_ends(cam: Camera, a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """The part of the 3D segment a-b in front of the lens, as two pixels."""
    s = np.linspace(0.0, 1.0, 41)
    X = a[None, :] + s[:, None] * (b - a)[None, :]
    ok = cam.depth(X) > 0.3
    if ok.sum() < 2:
        return None
    uv = cam.project(X[ok])
    return uv[0], uv[-1]


def _residuals(p: np.ndarray, base: Camera, pts: list[tuple[np.ndarray, np.ndarray]],
               lines: list[tuple[np.ndarray, np.ndarray, np.ndarray]], f0: float, f_rel_sd: float,
               click_sd: float) -> np.ndarray:
    R = rodrigues(p[:3]) @ base.R
    cam = Camera(base.f * math.exp(float(p[6])), base.cx, base.cy, R, base.C + p[3:6], base.width, base.height)
    out: list[float] = []
    for X, q in pts:
        uv = cam.project(X)[0]
        if not np.all(np.isfinite(uv)):
            out += [1e3, 1e3]
        else:
            out += list((uv - q) / click_sd)
    for a, b, q in lines:
        ends = _line_ends(cam, a, b)
        if ends is None:
            out.append(1e3)
            continue
        u0, u1 = ends
        d = u1 - u0
        n = float(np.hypot(*d))
        out.append(0.0 if n < 1e-9 else float((d[0] * (q[1] - u0[1]) - d[1] * (q[0] - u0[0])) / n) / click_sd)
    out.append(math.log(cam.f / f0) / f_rel_sd)
    return np.array(out)


def parse_clicks(block: Any) -> tuple[dict[str, np.ndarray], dict[str, list[np.ndarray]]]:
    """A floor_px block for one phone spot: named points [u, v] and an optional `lines:` mapping of line name to a
    list of [u, v] clicks along it. Unknown names are refused with the list of known ones."""
    if not isinstance(block, dict):
        raise FloorMapError("floor_px for this spot must be a mapping of point names to [u, v] pixels")
    points: dict[str, np.ndarray] = {}
    lines: dict[str, list[np.ndarray]] = {}
    for name, val in block.items():
        key = str(name).strip()
        if key in ("source", "note", "clicked_by", "frame"):
            continue
        if key == "lines":
            if not isinstance(val, dict):
                raise FloorMapError("floor_px lines: must map line names to lists of [u, v] clicks")
            for ln, clicks in val.items():
                if str(ln) not in court.LINES:
                    raise FloorMapError(f"floor_px lines: unknown line {ln!r}; known: {', '.join(court.LINES)}")
                lines[str(ln)] = [_pixel(c, f"lines {ln}") for c in (clicks or [])]
            continue
        if key not in court.POINTS:
            raise FloorMapError(f"floor_px: unknown point {key!r}; known: {', '.join(court.POINTS)}")
        points[key] = _pixel(val, key)
    return points, lines


PROVENANCE_KEYS = ("source", "clicked_by", "note", "frame")
# A floor_px block that says it came from a machine is not a person's clicks: its map is PREDICTED (after review).
MACHINE_WORDS = ("autocal", "agent", "claude", "suggest", "mock", "synthetic", "auto", "predicted", "script", "machine")


def provenance(block: Any) -> dict[str, str]:
    """The block's own words on where the clicks came from (source, clicked_by, note, frame), as text."""
    if not isinstance(block, dict):
        return {}
    return {k: str(block[k]) for k in PROVENANCE_KEYS if k in block and block[k] is not None}


def machine_made(prov: dict[str, str]) -> str:
    """Why the clicks are not a person's ('' when nothing says so): source or clicked_by names autocal, an agent,
    Claude, a suggestion, a mock or another machine."""
    for k in ("source", "clicked_by"):
        text = f" {prov.get(k, '').lower()} "
        hit = next((w for w in MACHINE_WORDS if w in text), None)
        if hit:
            return f"floor_px {k} says {prov[k]!r} (not a person's clicks)"
    return ""


def _pixel(val: Any, where: str) -> np.ndarray:
    try:
        p = np.asarray(val, float).reshape(2)
    except (TypeError, ValueError) as exc:
        raise FloorMapError(f"floor_px {where}: expected [u, v] pixels, got {val!r}") from exc
    if not np.all(np.isfinite(p)):
        raise FloorMapError(f"floor_px {where}: pixels must be finite numbers")
    return p


def solve_clicks(points: dict[str, np.ndarray], lines: dict[str, list[np.ndarray]], width: int, height: int, *,
                 fov_deg: float | None = None, f_rel_sd: float = FOCAL_REL_SD, start_c: np.ndarray | None = None,
                 click_sd: float = CLICK_SD_PX, from_session: bool = True, basis: str = "",
                 prov: dict[str, str] | None = None) -> FloorMap:
    """The camera that best explains the clicks (module doc, source 1). prov: the block's provenance words; a
    machine's clicks (machine_made) never make a clicked floor map."""
    from scipy.optimize import least_squares

    n_cons = 2 * len(points) + sum(len(v) for v in lines.values())
    if n_cons < 7:
        raise FloorMapError(f"floor_px has {n_cons} constraints (2 per point, 1 per line click); at least 7 are "
                            "needed: click more court points")
    f0 = focal_from_fov(width, height, fov_deg if fov_deg is not None else NOMINAL_FOV_DEG)
    rel = f_rel_sd if fov_deg is None else min(f_rel_sd, 0.03)
    pts = [(np.asarray(court.POINTS[k], float), v) for k, v in points.items()]
    lns = [(np.asarray(court.LINES[k][0], float), np.asarray(court.LINES[k][1], float), q)
           for k, qs in lines.items() for q in qs]
    starts = [np.asarray(start_c, float)] if start_c is not None else []
    starts += [np.array(c) for c in ((3.2, 1.4, 9.4), (5.4, 1.3, 9.0), (1.0, 1.3, 9.0), (3.2, 1.3, 7.5),
                                     (3.2, 2.0, 9.6))]
    best = None
    for c0 in starts:
        for tgt in (LOOK_TARGET, (3.2, 0.0, 4.0)):
            base = Camera(f0, (width - 1) / 2.0, (height - 1) / 2.0, look_at(c0, np.array(tgt)), c0, width, height)
            try:
                sol = least_squares(_residuals, np.zeros(7), args=(base, pts, lns, f0, rel, click_sd), method="trf",
                                    x_scale=np.array([0.05, 0.05, 0.05, 0.5, 0.5, 0.5, 0.1]), max_nfev=400)
            except (ValueError, np.linalg.LinAlgError):
                continue
            if best is None or sol.cost < best[0].cost:
                best = (sol, base)
    if best is None:
        raise FloorMapError("the camera fit to the floor clicks failed")
    sol, base = best
    p = sol.x
    cam = Camera(base.f * math.exp(float(p[6])), base.cx, base.cy, rodrigues(p[:3]) @ base.R, base.C + p[3:6],
                 width, height)
    J = sol.jac
    m = len(sol.fun) - 1  # the prior row is not a click
    resid_px = sol.fun[:-1] * click_sd
    rms = float(np.sqrt(np.mean(resid_px ** 2))) if m else float("nan")
    dof = m - 7
    scale = max(1.0, float((sol.fun[:-1] ** 2).sum()) / dof) if dof > 0 else 1.0
    try:
        cov = np.linalg.pinv(J.T @ J) * scale
    except np.linalg.LinAlgError as exc:
        raise FloorMapError("the floor clicks do not fix the camera (singular fit)") from exc
    if float(rms) > 6 * click_sd:
        raise FloorMapError(f"the floor clicks do not fit one camera (rms {rms:.1f} px): check the point names")
    n_floor = sum(court.is_floor(k) for k in points)
    prov = dict(prov or {})
    machine = machine_made(prov)
    clicked = from_session and n_floor >= MIN_FLOOR_CLICKS and not machine
    label = MEASURED_OK if clicked else "PREDICTED"
    why = (f"{n_floor} clicked floor points from the session's pilot_eye.yaml" if clicked else
           f"{machine}: PREDICTED" if machine else
           f"{n_floor} clicked floor points{'' if from_session else ' from a file outside the session'}"
           f" (a clicked floor map needs {MIN_FLOOR_CLICKS} from the session): PREDICTED")
    return FloorMap(cam, cov, "clicks", label, basis or why, n_floor, rms,
                    {"focal_px": cam.f, "focal_prior_px": f0, "focal_prior_rel_sd": rel, "lens_court_xyz": cam.C,
                     "constraints": n_cons, "scale": scale, "why_label": why, "provenance": prov})


def from_autocal(report: dict[str, Any], hand: str = "right", width: int | None = None,
                 height: int | None = None) -> FloorMap:
    """The camera in an autocal suggested.json (module doc, source 2). Always PREDICTED."""
    if not isinstance(report, dict) or not report.get("found"):
        why = report.get("why") if isinstance(report, dict) else "not a report"
        raise FloorMapError(f"autocal found no camera for this clip ({why}); click floor_px instead")
    cam_b, phone = report.get("camera") or {}, report.get("phone") or {}
    try:
        f, cx, cy = float(cam_b["focal_px"]), float(cam_b["cx"]), float(cam_b["cy"])
        yaw, pitch, roll = float(cam_b["yaw_deg"]), float(cam_b["pitch_deg"]), float(cam_b["roll_deg"])
        z, fh, y = float(phone["from_front_wall_m"]), float(phone["from_forehand_wall_m"]), float(phone["height_m"])
    except (KeyError, TypeError, ValueError) as exc:
        raise FloorMapError(f"the autocal report lacks the camera's {exc}") from exc
    from bounce.camera import aim

    x = court.W - fh if hand == "right" else fh
    w = int(width or round(2 * cx + 1))
    h = int(height or round(2 * cy + 1))
    cam = Camera(f, cx, cy, aim(yaw, pitch, roll), np.array([x, y, z]), w, h)
    sd = phone.get("sd_m") or {}
    pos_sd = [float(sd.get("from_forehand_wall_m", 0.2)), float(sd.get("height_m", 0.2)),
              float(sd.get("from_front_wall_m", 0.2))]
    rel = float((report.get("focal_prior") or {}).get("rel_sd", 0.15))
    a = math.radians(AUTOCAL_ANGLE_SD_DEG)
    cov = np.diag([a * a] * 3 + [s * s for s in pos_sd] + [rel * rel])
    return FloorMap(cam, cov, "autocal", "PREDICTED", "autocal court-line solve (opted in with --autocal): PREDICTED",
                    0, float((report.get("fit") or {}).get("rms_px", float("nan"))),
                    {"focal_px": f, "lens_court_xyz": cam.C, "k1_ignored": cam_b.get("k1")})


def zone_report(fm: FloorMap, seed: int = 0) -> dict[str, Any]:
    """The map's error per pixel in the bounce zone (5 to 9 m from the front wall), where the zone is in view."""
    pts = court.zone_points()
    pts[:, 1] = BALL_R_M
    ok = fm.cam.in_frame(pts, margin_px=2.0)
    nearest = _nearest_floor_seen(fm.cam)
    out: dict[str, Any] = {"zone_points": int(len(pts)), "zone_points_in_view": int(ok.sum()),
                           "floor_seen_from_z_m": nearest,
                           "note": "z from the front wall; floor deeper than floor_seen_from_z_m is below the frame"}
    if not ok.any():
        out["why"] = "no part of the bounce zone (5 to 9 m from the front wall) is in view"
        return out
    uv = fm.cam.project(pts[ok])
    J = metres_per_px(fm.cam, uv)
    along = np.abs(J[:, 1, :]).max(axis=1)  # metres along the court per pixel (worst image direction)
    across = np.abs(J[:, 0, :]).max(axis=1)
    sd = fm.pixel_sd_m(uv, cams=fm.samples(seed=seed))
    out.update({
        "cm_per_px_along": {"median": round(100 * float(np.median(along)), 2),
                            "max": round(100 * float(along.max()), 2)},
        "cm_per_px_across": {"median": round(100 * float(np.median(across)), 2),
                             "max": round(100 * float(across.max()), 2)},
        "map_sd_cm_along": {"median": round(100 * float(np.nanmedian(sd[:, 1])), 2),
                            "max": round(100 * float(np.nanmax(sd[:, 1])), 2)},
        "map_sd_cm_across": {"median": round(100 * float(np.nanmedian(sd[:, 0])), 2),
                             "max": round(100 * float(np.nanmax(sd[:, 0])), 2)},
    })
    return out


def _nearest_floor_seen(cam: Camera) -> float | None:
    """The largest z (from the front wall) of floor seen at the bottom row's middle, or None."""
    p = cam.on_plane(np.array([[cam.cx, cam.height - 1.0]]), 0.0)[0]
    return None if not np.all(np.isfinite(p)) else round(float(p[2]), 2)


def describe(fm: FloorMap) -> dict[str, Any]:
    c = fm.cam
    return {"source": fm.source, "label": fm.label, "basis": fm.basis, "n_floor_points": fm.n_floor_points,
            "rms_px": None if not math.isfinite(fm.rms_px) else round(fm.rms_px, 2), "focal_px": round(c.f, 1),
            "lens_court_xyz_m": [round(float(v), 3) for v in c.C],
            "floor_homography_xz_to_px": [[round(float(v), 6) for v in row] for row in c.floor_homography(0.0)],
            "image_size": [c.width, c.height], "why_label": fm.details.get("why_label", ""),
            "provenance": fm.details.get("provenance", {})}
