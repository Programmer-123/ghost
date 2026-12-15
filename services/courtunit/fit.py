"""Fit the phone's camera to the court lines found in one frame, with no clicks. Owner: aryan.

The method follows autocal (services/autocal/solve.py) in a smaller form, written here (autocal refuses outside
importers): 1. a grid of poses near where camera A or B stands (lens position, yaw, pitch, field of view) projects
points every 0.3 m along the court's lines into the half-size picture; a point scores 1 - d / tau when a found line
of its direction is d px away (tau = 8) and -0.25 when none is that close, times the pixel length of line it
stands for (so a far-away camera that squeezes the whole court onto two lines does not win); 2. the 8 best
distinct poses are moved by robust least squares (scipy, inside BOUNDS) to bring the model's points onto found
lines, coarse then fine; 3. a pose is believable only if it passes the gate below (including: at most 40% of the
found line pixels lie off its court lines); the best believable one is the answer, and every other believable
pose scoring within 10% of it is kept as "plausible", so a view the lines cannot pin down shows up as a spread,
not one confident answer. It is PREDICTED: a camera fitted to MEASURED line pixels with the ASSUMED standard court
sizes. Every number in the grid and the gate is ASSUMED.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy.optimize import least_squares

from courtunit import court as ct
from courtunit.camera import NOMINAL_FOV_DEG, Camera, aim, angles, focal_from_fov, fov_from_focal
from courtunit.lines import Features, Level, direction_bin, distance

GRID = {
    "A": {"x": (2.2, 3.2, 4.2), "y": (1.0, 1.6, 2.2, 2.8), "z": (7.0, 8.5, 10.0, 11.5, 13.0, 14.5),
          "yaw": tuple(np.arange(-15.0, 15.1, 3.0)), "pitch": tuple(np.arange(-30.0, 6.1, 3.0))},
    "B": {"x": (1.0, 2.0, 3.0, 4.4, 5.4), "y": (0.6, 1.2, 1.8), "z": (0.3, 1.0, 2.0),
          "yaw": tuple(np.arange(150.0, 210.1, 4.0)), "pitch": tuple(np.arange(-30.0, 6.1, 3.0))},
}
# Where each camera can stand and point (x, height, z, yaw, pitch, roll): the fit never leaves these. ASSUMED
BOUNDS = {"A": ((-0.5, 0.3, 5.0, -40.0, -45.0, -20.0), (6.9, 3.5, 16.0, 40.0, 20.0, 20.0)),
          "B": ((0.0, 0.1, 0.0, 130.0, -45.0, -20.0), (6.4, 3.0, 4.0, 230.0, 20.0, 20.0))}
FOV_RANGE = (30.0, 120.0)
FOVS_NO_SIDECAR = (60.0, NOMINAL_FOV_DEG, 82.0, 100.0)  # 1x lens near 69 deg; 0.5x lens wider. ASSUMED
TAU_COARSE, MISS = 8.0, -0.25
LEN_CAP_PX = 20.0  # a point's score is weighted by its line's pixel length here, up to this. ASSUMED
COARSE_SPACING, FINE_SPACING = 0.3, 0.1
N_STARTS = 8
EXPLAIN_PX = 7  # a found line pixel this close (fine px, line thickness) to a court line is explained. ASSUMED
MATCH_PX = 1.5  # a model point counts as on a found line within this many fine-level px (3 px at 1920). ASSUMED
# runner_up: the plausible set's share of the best score. ASSUMED
GATE = {"lines": 3, "axes": 2, "share": 0.5, "unexplained": 0.4, "runner_up": 0.9}
FOCAL_SD = {"given": 0.03, "free": 0.15}  # field-of-view prior, as autocal / twoview. ASSUMED
ROLL_SD_DEG = 10.0  # a clamped phone is near level. ASSUMED


@dataclass
class Fit:
    ok: bool
    camera: Camera | None
    why: str
    score: float = 0.0
    matched_share: float = 0.0
    lines: dict[str, dict] = field(default_factory=dict)  # per line: in_view, matched
    runner_up_ratio: float = 0.0
    fov_deg: float = 0.0
    plausible: list[Camera] = field(default_factory=list)  # every refined camera within 10% of the best score


def _cam(p: np.ndarray, w: int, h: int) -> Camera:
    return Camera(float(np.exp(p[6])), (w - 1) / 2.0, (h - 1) / 2.0, aim(p[3], p[4], p[5]), np.asarray(p[:3], float),
                  w, h)


def _project_many(P: np.ndarray, poses: np.ndarray, w: int, h: int) -> np.ndarray:
    """Pixels (m, n, 2) of court points P (n, 3) for m poses (m, 7) in a w x h picture."""
    yaw, pitch, roll = np.radians(poses[:, 3]), np.radians(poses[:, 4]), np.radians(poses[:, 5])
    fwd = np.stack([np.sin(yaw) * np.cos(pitch), np.sin(pitch), -np.cos(yaw) * np.cos(pitch)], 1)
    right = np.cross(fwd, ct_up())
    right /= np.linalg.norm(right, axis=1, keepdims=True)
    down = np.cross(fwd, right)
    c, s = np.cos(roll)[:, None], np.sin(roll)[:, None]
    r0, r1 = c * right + s * down, -s * right + c * down
    d = P[None, :, :] - poses[:, None, :3]
    xc, yc, zc = (np.einsum("mnk,mk->mn", d, r) for r in (r0, r1, fwd))
    f = np.exp(poses[:, 6])[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        u = np.where(zc > 0.2, f * xc / zc + (w - 1) / 2.0, np.nan)
        v = np.where(zc > 0.2, f * yc / zc + (h - 1) / 2.0, np.nan)
    return np.stack([u, v], -1)


def ct_up() -> np.ndarray:
    return np.array([0.0, 1.0, 0.0])


def _bins(P: np.ndarray, D: np.ndarray, uv: np.ndarray, poses: np.ndarray, lv: Level,
          spacing: float = 0.05) -> tuple[np.ndarray, np.ndarray]:
    """Each projected point's direction bin, and the pixel length of `spacing` metres of its line there."""
    uv2 = _project_many(P + 0.05 * D, poses, lv.w, lv.h)
    du, dv = uv2[..., 0] - uv[..., 0], uv2[..., 1] - uv[..., 1]
    return direction_bin(du, dv), np.minimum(np.nan_to_num(np.hypot(du, dv)) * spacing / 0.05, LEN_CAP_PX)


def _grid(camera: str, fovs: tuple[float, ...], lv: Level) -> np.ndarray:
    g = GRID[camera]
    out = [(x, y, z, yw, pt, 0.0, np.log(focal_from_fov(lv.w, lv.h, fv)))
           for x in g["x"] for y in g["y"] for z in g["z"] for yw in g["yaw"] for pt in g["pitch"] for fv in fovs]
    return np.array(out, float)


def _score_grid(poses: np.ndarray, S: ct.Samples, lv: Level, chunk: int = 1500) -> np.ndarray:
    scores = np.empty(len(poses))
    for i in range(0, len(poses), chunk):
        ps = poses[i:i + chunk]
        uv = _project_many(S.P, ps, lv.w, lv.h)
        b, ln = _bins(S.P, S.D, uv, ps, lv, COARSE_SPACING)
        d = distance(lv, np.broadcast_to(S.kind, b.shape), b, uv)
        sc = ln * np.where(np.isnan(d), 0.0, np.where(d < TAU_COARSE, 1.0 - d / TAU_COARSE, MISS))
        scores[i:i + chunk] = sc.sum(1)
    return scores


def _distinct(poses: np.ndarray, order: np.ndarray, n: int) -> list[np.ndarray]:
    picked: list[np.ndarray] = []
    for i in order:
        p = poses[i]
        if all(np.linalg.norm(p[:3] - q[:3]) > 0.8 or np.max(np.abs(p[3:5] - q[3:5])) > 5.0 for q in picked):
            picked.append(p)
        if len(picked) == n:
            break
    return picked


def _residuals(p: np.ndarray, S: ct.Samples, lv: Level, cap: float, f0: float, f_sd: float) -> np.ndarray:
    poses = p[None, :]
    uv = _project_many(S.P, poses, lv.w, lv.h)[0]
    b = _bins(S.P, S.D, uv[None], poses, lv)[0][0]
    u, v = uv[:, 0], uv[:, 1]
    finite = np.isfinite(u) & np.isfinite(v)
    uc, vc = np.clip(np.nan_to_num(u), 0, lv.w - 1), np.clip(np.nan_to_num(v), 0, lv.h - 1)
    outside = np.hypot(np.nan_to_num(u) - uc, np.nan_to_num(v) - vc)
    d = distance(lv, S.kind, b, np.stack([uc, vc], 1), bilinear=True) + outside
    r = np.where(finite, np.minimum(d, cap), cap)
    prior = [(p[6] - np.log(f0 * lv.scale)) / f_sd, p[5] / ROLL_SD_DEG]
    return np.concatenate([r, prior])


def _bounds(camera: str, lv: Level) -> tuple[np.ndarray, np.ndarray]:
    lo, hi = BOUNDS[camera]
    f_lo = np.log(focal_from_fov(lv.w, lv.h, FOV_RANGE[1]))
    f_hi = np.log(focal_from_fov(lv.w, lv.h, FOV_RANGE[0]))
    return np.array([*lo, f_lo]), np.array([*hi, f_hi])


def _refine(p0: np.ndarray, S: ct.Samples, lv_from: Level, lv: Level, caps: tuple[float, ...], f0: float,
            f_sd: float, camera: str) -> np.ndarray:
    p = p0.copy()
    p[6] += np.log(lv.scale / lv_from.scale)
    lo, hi = _bounds(camera, lv)
    p = np.clip(p, lo + 1e-6, hi - 1e-6)
    for cap in caps:
        res = least_squares(_residuals, p, args=(S, lv, cap, f0, f_sd), loss="soft_l1", f_scale=1.0, max_nfev=40,
                            x_scale=np.array([0.3, 0.3, 0.3, 1.0, 1.0, 1.0, 0.05]), diff_step=1e-3,
                            bounds=(lo, hi))
        p = res.x
    return p


def evaluate(cam_lv: Camera, S: ct.Samples, lines: tuple[ct.Line, ...], lv: Level) -> tuple[float, float, dict]:
    """Score, matched share and per-line counts of a camera at the fine level."""
    uv = cam_lv.project(S.P)
    uv2 = cam_lv.project(S.P + 0.05 * S.D)
    b = direction_bin(uv2[:, 0] - uv[:, 0], uv2[:, 1] - uv[:, 1])
    plen = np.minimum(np.nan_to_num(np.hypot(uv2[:, 0] - uv[:, 0], uv2[:, 1] - uv[:, 1])) * FINE_SPACING / 0.05,
                    LEN_CAP_PX)
    d = distance(lv, S.kind, b, uv, bilinear=True)
    view = np.isfinite(d)
    hit = view & (d <= MATCH_PX)
    per = {}
    for i, ln in enumerate(lines):
        m = S.line == i
        per[ln.name] = {"in_view": int(view[m].sum()), "matched": int(hit[m].sum()), "axis": ln.axis}
    score = float((plen * np.where(view, np.where(d < 4.0, 1.0 - d / 4.0, MISS), 0.0)).sum())
    return score, float(hit.sum() / max(1, view.sum())), per


def matched_lines(per: dict) -> list[str]:
    return [k for k, v in per.items() if v["in_view"] >= 5 and v["matched"] >= 0.5 * v["in_view"]]


def fit(feat: Features, camera: str, fov_deg: float | None = None) -> Fit:
    """The camera for camera A or B from a frame's features, or a Fit with ok False and the reason."""
    lines = ct.lines_for(camera)
    Sc, Sf = ct.samples(lines, COARSE_SPACING), ct.samples(lines, FINE_SPACING)
    fovs = (float(fov_deg),) if fov_deg else FOVS_NO_SIDECAR
    f_sd = FOCAL_SD["given" if fov_deg else "free"]
    f0_full = focal_from_fov(feat.width, feat.height, fovs[0] if fov_deg else NOMINAL_FOV_DEG)
    poses = _grid(camera, fovs, feat.coarse)
    scores = _score_grid(poses, Sc, feat.coarse)
    starts = _distinct(poses, np.argsort(-scores), N_STARTS)
    results = []
    for p0 in starts:
        f_sd_start = f_sd if fov_deg else 0.6  # with no sidecar the start's own field of view leads
        f0 = f0_full if fov_deg else float(np.exp(p0[6]) / feat.coarse.scale)
        p = _refine(p0, Sc, feat.coarse, feat.coarse, (8.0, 4.0), f0, f_sd_start, camera)
        p = _refine(p, Sf, feat.coarse, feat.fine, (5.0, 3.0, 2.0), f0, f_sd_start, camera)
        cam_lv = _cam(p, feat.fine.w, feat.fine.h)
        sc, share, per = evaluate(cam_lv, Sf, lines, feat.fine)
        results.append((sc, share, per, p))
    gated = [(r, gate(r[2], r[1], unexplained(_cam(r[3], feat.fine.w, feat.fine.h), lines, feat.fine)))
             for r in results]
    passing = sorted([g for g in gated if g[1][0]], key=lambda g: -g[0][0])
    to_full = 1.0 / feat.fine.scale
    if not passing:
        best = max(gated, key=lambda g: g[0][0])
        sc, share, per, p = best[0]
        return Fit(False, _cam(p, feat.fine.w, feat.fine.h).scaled(to_full), best[1][1], sc, share, per)
    (sc, share, per, p), (_, why) = passing[0]
    cam_full = _cam(p, feat.fine.w, feat.fine.h).scaled(to_full)
    plausible = [cam_full] + [_cam(g[0][3], feat.fine.w, feat.fine.h).scaled(to_full) for g in passing[1:]
                              if g[0][0] >= GATE["runner_up"] * sc]
    runner = max([g[0][0] / max(sc, 1e-9) for g in passing[1:]] or [0.0])
    out = Fit(True, cam_full, why, sc, share, per, runner, fov_from_focal(feat.width, feat.height, cam_full.f),
              plausible)
    if len(plausible) > 1:
        out.why += (f"; {len(plausible) - 1} other camera position(s) fit within "
                    f"{100 - 100 * GATE['runner_up']:.0f}% of the best score, so every place below is checked against "
                    "each of them")
    return out


def unexplained(cam_lv: Camera, lines: tuple[ct.Line, ...], lv: Level) -> float:
    """Share of the found painted-line pixels that lie off every painted court line of this camera (fine level)."""
    found = lv.ridge_mask > 0
    if not found.any():
        return 1.0
    model = np.zeros((lv.h, lv.w), np.uint8)
    for ln in lines:
        if ln.kind != ct.RIDGE:
            continue
        S = ct.samples((ln,), 0.05)
        uv = cam_lv.project(S.P)
        ok = np.all(np.isfinite(uv), axis=1) & (np.abs(uv).max(axis=1) < 1e5)
        if ok.sum() >= 2:
            pts = np.round(uv[ok]).astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(model, [pts], False, 1, EXPLAIN_PX)
    return float(np.mean(model[found] == 0))


def gate(per: dict, share: float, off: float) -> tuple[bool, str]:
    """Is this camera believable? (ok, plain words why or why not)."""
    good = matched_lines(per)
    axes = {per[k]["axis"] for k in good}
    if len(good) < GATE["lines"]:
        return False, f"only {len(good)} court lines matched (needs {GATE['lines']}): {', '.join(good) or 'none'}"
    if len(axes) < GATE["axes"]:
        return False, f"the matched lines run in only one court direction ({', '.join(good)})"
    if share < GATE["share"]:
        return False, (f"only {100 * share:.0f}% of the court lines the fit puts in view were found there "
                       f"(needs {100 * GATE['share']:.0f}%)")
    if off > GATE["unexplained"]:
        return False, (f"{100 * off:.0f}% of the painted lines found lie off every court line of the best fit "
                       f"(allowed {100 * GATE['unexplained']:.0f}%): it is not this court as the standard sizes say")
    return True, (f"{len(good)} court lines matched ({', '.join(good)}), {100 * share:.0f}% of in-view line found, "
                  f"{100 * off:.0f}% of found line pixels unexplained")


def describe(cam: Camera) -> dict:
    yaw, pitch, roll = angles(cam.R)
    return {"lens_m": [round(float(v), 2) for v in cam.C], "yaw_deg": round(yaw, 1), "pitch_deg": round(pitch, 1),
            "roll_deg": round(roll, 1), "fov_deg": round(float(np.degrees(2 * np.arctan(
                0.5 * max(cam.width, cam.height) / cam.f))), 1), "label": "PREDICTED"}
