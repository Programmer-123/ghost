"""Match the found lines to the standard court with no clicks, then solve the phone's pose with an honest error.
Owner: aryan.

Three stages, each started from the one before:

1. Search. Every pose on a grid (7 spots across x 5 along z x 3 heights, yaw -48..48 deg and pitch -36..12 deg
   in 4 deg steps, roll 0; three focal lengths without a sidecar, one with) projects points every 0.45 m along
   the court model's lines into the quarter-size frame. A point scores 1 - d / tau (tau = 12 px), d being its
   distance to the nearest found line pixel (bands) or edge pixel (corners) running the same way in the picture
   (within 30 deg), or -0.25 when none is that close. The six best poses that differ by 0.8 m or 8 deg are kept.
   This is the automatic matching: no point is ever named.
2. Chamfer. Each kept pose is moved by least squares (scipy) to bring points every 0.10 m onto found lines of
   their direction, on the quarter-size and then (the best three) the half-size distance transforms (residual
   min(d, tau), so a line hidden by the player cannot pull it). The best two go on.
3. Fine. In the full-size frame, every 0.05 m along each line in view, the line finder looks along the line's
   image normal for the band's centre or the corner's step (autocal/lines.py). Gauss-Newton with Huber weights
   then moves 21 numbers [rotation (3), lens position (3), log focal length, k1, principal point (2), one offset
   across each of the 11 painted bands] to put each model point on its found point, measured across the line
   only (a point-to-line distance). The search narrows from 30 px to 2 px over eight rounds. Priors: the focal
   length from the GhostCapture sidecar's field of view (3% sd) or the nominal iPhone one (15% sd), k1 0 +- 0.02
   and the principal point the frame's middle +- 25 px (twoview/calibrate.py's CalibPrior numbers, copied),
   each band's offset 0 +- 1 cm (ASSUMED).

The uncertainty. Points along one line are not independent errors (the blur, the paint's edge and any lens
error the model leaves out move neighbours together). So the covariance is the cluster-robust "sandwich"
H^-1 (sum_c g_c g_c' + P) H^-1, with H = J'WJ + P, P the priors' information, and g_c = sum over the points of
one 50 px stretch of line of w J' r. It grows with the actual misfit, unlike the textbook s^2 (J'WJ)^-1. Each
painted band also has its own unknown offset across itself (prior sd 1 cm), so paint off its plan widens the
error instead of hiding in it. The sandwich alone still came out too small on simulated views, so the stated
sd is multiplied by 1.5 (Settings.uncertainty_scale: how it was set is written there).

When it says "not found". All of: three or more lines matched (a line counts when 6 or more of its points, and
30% of those in view, land within 2 px), two or more of them painted bands, lines in two or more of the court's
three directions, the lens position's largest sd at most 0.20 m, 40% or more of the in-view points matched, no
painted line in view seen a steady 4 px or more off the fit ("displaced"), at most 40% of the clearly found line
pixels lying off every court band in the answer ("unexplained"), the lens inside the court's neighbourhood, and
the runner-up pose from another start scoring under 85% of the best (two poses that explain the picture about
equally well are not an answer). Every setting is ASSUMED and was fixed before seed sets 0 and 1 were run; the
development seeds they were set on are named in docs/frontier/AUTOCAL.md.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
from scipy.optimize import least_squares

from autocal import court as ct
from autocal.camera import Camera, aim, angles, rodrigues, rotation_gap_deg
from autocal.lines import MAX_LINE_SHARE, Features, direction_bin, level_distance, search

SURFACE_NORMAL = {"front": np.array([0.0, 0.0, 1.0]), "side": np.array([1.0, 0.0, 0.0]),
                  "floor": np.array([0.0, 1.0, 0.0]), "corner": np.array([0.0, 0.0, 0.0])}
DIRECTION_GROUP = {"tin": "x", "service": "x", "front_out": "x", "short": "x", "left_box_back": "x",
                   "right_box_back": "x", "front_floor": "x", "front_left_corner": "y", "front_right_corner": "y",
                   "left_out": "z", "right_out": "z", "half_court": "z", "left_box_side": "z", "right_box_side": "z",
                   "left_floor": "z", "right_floor": "z"}
DEFAULT_MISS = 0.25


@dataclass(frozen=True)
class Settings:
    """Every setting of the solve. All ASSUMED, fixed before any check was run."""

    focal_rel_sd_sidecar: float = 0.03  # twoview/calibrate.py SIDECAR_PRIOR
    focal_rel_sd_nominal: float = 0.15  # twoview/calibrate.py CalibPrior default
    k1_sd: float = 0.02  # twoview/calibrate.py CalibPrior
    centre_sd_px: float = 25.0  # twoview/calibrate.py CalibPrior
    paint_sd_m: float = 0.01  # how far a painted band may sit from where the plan says
    # The cluster-robust covariance alone was too small on simulated views: on 40 development views (seeds
    # 992000..992039, never used by validate) the found views' position z-scores had sd 1.50. So the stated sd is
    # multiplied by 1.5, fixed before seed sets 0 and 1 were run. Calibrated on simulation only: ASSUMED for a real
    # court. validate's A4 prints the sd with and without it.
    uncertainty_scale: float = 1.5
    grid_x: tuple[float, ...] = (0.4, 1.33, 2.27, 3.2, 4.13, 5.07, 6.0)
    grid_z: tuple[float, ...] = (6.0, 7.2, 8.4, 9.6, 10.8)
    grid_h: tuple[float, ...] = (0.8, 1.3, 1.8)
    yaw_deg: tuple[float, ...] = tuple(float(v) for v in range(-48, 49, 4))
    pitch_deg: tuple[float, ...] = tuple(float(v) for v in range(-36, 13, 4))
    focal_steps_nominal: tuple[float, ...] = (0.85, 1.0, 1.18)
    coarse_spacing_m: float = 0.45
    chamfer_spacing_m: float = 0.10
    fine_spacing_m: float = 0.05
    tau_coarse_px: float = 12.0  # truncation of the distance in the search (quarter-size pixels)
    tau_px: tuple[float, float] = (12.0, 8.0)  # in the chamfer, quarter-size then half-size pixels
    miss_cost: float = 0.25  # a point in view with no line near it costs this much in the search
    keep: int = 6  # poses kept from the search
    nms_m: float = 0.8
    nms_deg: float = 8.0
    radii_px: tuple[float, ...] = (30.0, 20.0, 12.0, 8.0, 5.0, 3.0, 3.0, 2.0)
    wide_px: float = 40.0  # a painted line in view that did not match is looked for this far away
    displaced_share: float = 0.6  # and called "seen but displaced" when this share of its points find a band
    displaced_px: float = 4.0  # at least this far from the fit, all at about the same distance (MAD under 2.5 px)
    huber_px: float = 1.5
    match_px: float = 2.0
    chunk_px: float = 50.0
    min_line_points: int = 6
    min_line_share: float = 0.30
    min_lines: int = 3
    min_groups: int = 2
    max_position_sd_m: float = 0.20
    min_match_share: float = 0.40
    ambiguity: float = 0.85
    same_pose_m: float = 0.30
    same_pose_deg: float = 3.0
    min_painted: int = 2  # at least this many of the matched lines are painted bands (corners alone are weak)
    max_unexplained: float = 0.40  # at most this share of the clearly found line pixels lie off every court band
    unexplained_margin_px: int = 4  # half-size pixels of slack round each band when counting them
    region_x: tuple[float, float] = (-0.3, 6.7)
    region_z: tuple[float, float] = (3.0, 12.0)
    region_h: tuple[float, float] = (0.1, 3.0)


DEFAULT = Settings()


@dataclass
class Pose:
    """A camera pose with the score that picked it."""

    R: np.ndarray
    C: np.ndarray
    f: float
    k1: float = 0.0
    score: float = -np.inf


@dataclass
class Solution:
    """What the solve found, and whether it is an answer."""

    found: bool
    why: str
    cam: Camera | None = None
    cov: np.ndarray | None = None  # over [rotation (3), position (3), log f, k1, cx, cy, band offsets]
    position_sd_m: np.ndarray | None = None
    rms_px: float = float("nan")
    lines_matched: tuple[str, ...] = ()
    groups: tuple[str, ...] = ()
    match_share: float = 0.0
    score: float = 0.0
    runner_up_score: float = 0.0
    runner_up_gap_m: float = float("nan")
    n_points: int = 0
    focal_prior_px: float = float("nan")
    focal_rel_sd: float = float("nan")
    details: dict = field(default_factory=dict)
    wall_px: dict = field(default_factory=dict)
    band_offsets_m: dict = field(default_factory=dict)


def _cam(width: int, height: int, R: np.ndarray, C: np.ndarray, f: float, k1: float = 0.0) -> Camera:
    return Camera(f=float(f), cx=(width - 1) / 2.0, cy=(height - 1) / 2.0, R=R, C=np.asarray(C, float), width=width,
                  height=height, k1=float(k1))


# ---- 1. search -------------------------------------------------------------------------------------------

def _score_points(lv, uv: np.ndarray, ahead: np.ndarray, z: np.ndarray, kind: np.ndarray, tau: float,
                  miss: float = DEFAULT_MISS) -> np.ndarray:
    """Score of each pose (..., m points): over points in view, 1 - d / tau, or -miss when d >= tau, d being the
    distance to the nearest found pixel of the point's kind running in the point's image direction."""
    dvec = ahead - uv
    b = direction_bin(dvec[..., 0], dvec[..., 1])
    d = level_distance(lv, kind, b, uv, bilinear=False)
    ok = (z > 0.3) & np.isfinite(d)
    d = np.nan_to_num(d, nan=tau)
    return np.where(ok, np.where(d < tau, 1.0 - d / tau, -miss), 0.0).sum(-1)


def _project_level(Xc: np.ndarray, fs: float, w: int, h: int) -> np.ndarray:
    zz = Xc[..., 2]
    zs = np.where(zz > 1e-6, zz, 1.0)
    uv = np.stack([fs * Xc[..., 0] / zs + (w - 1) / 2.0, fs * Xc[..., 1] / zs + (h - 1) / 2.0], -1)
    uv[zz <= 1e-6] = np.nan
    return uv


def coarse(feat: Features, focal_px: float, nominal: bool, st: Settings = DEFAULT) -> list[Pose]:
    """The search: the best distinct poses on the grid, by the quarter-size distance score."""
    lv = feat.levels[0]
    s = lv.scale
    S = ct.samples(st.coarse_spacing_m)
    h, w = lv.h, lv.w
    Rs = np.array([aim(np.zeros(3), y, p) for y in st.yaw_deg for p in st.pitch_deg])
    RsT = np.ascontiguousarray(Rs.transpose(0, 2, 1)).astype(np.float32)
    P0, P1 = S.P.astype(np.float32), (S.P + 0.1 * S.D).astype(np.float32)
    focals = [focal_px * k for k in (st.focal_steps_nominal if nominal else (1.0,))]
    rows = []
    for x in st.grid_x:
        for z in st.grid_z:
            for hh in st.grid_h:
                C = np.array([x, hh, z])
                C32 = C.astype(np.float32)
                Xc = (P0 - C32)[None] @ RsT
                Xa = (P1 - C32)[None] @ RsT
                for f in focals:
                    uv = _project_level(Xc, f * s, w, h)
                    ua = _project_level(Xa, f * s, w, h)
                    sc = _score_points(lv, uv, ua, Xc[..., 2], S.kind, st.tau_coarse_px, st.miss_cost)
                    for i in range(len(Rs)):
                        rows.append((float(sc[i]), i, C, f))
    rows.sort(key=lambda r: -r[0])
    kept: list[Pose] = []
    for sc, i, C, f in rows:
        if any(np.linalg.norm(C - k.C) < st.nms_m and rotation_gap_deg(Rs[i], k.R) < st.nms_deg for k in kept):
            continue
        kept.append(Pose(Rs[i].copy(), C.copy(), f, 0.0, sc))
        if len(kept) >= st.keep:
            break
    return kept


# ---- 2. chamfer ------------------------------------------------------------------------------------------

def _chamfer(feat: Features, pose: Pose, level: int, focal_px: float, rel_sd: float, st: Settings) -> Pose:
    lv = feat.levels[level]
    s = lv.scale
    S = ct.samples(st.chamfer_spacing_m)
    h, w = lv.h, lv.w
    tau = st.tau_px[level]

    def cam_of(p: np.ndarray) -> Camera:
        return _cam(w, h, rodrigues(p[:3]) @ pose.R, pose.C + p[3:6], pose.f * s * np.exp(p[6]))

    def resid(p: np.ndarray) -> np.ndarray:
        cam = cam_of(p)
        Xc = cam.to_cam(S.P)
        uv = cam.project_cam(Xc)
        ua = cam.project_cam(cam.to_cam(S.P + 0.1 * S.D))
        dv = ua - uv
        b = direction_bin(dv[:, 0], dv[:, 1])
        d = level_distance(lv, S.kind, b, uv, bilinear=True)
        d = np.where((Xc[:, 2] > 0.3) & np.isfinite(d), np.minimum(d, tau), 0.5 * tau)
        prior = (np.log(pose.f * np.exp(p[6]) / focal_px)) / rel_sd
        return np.concatenate([d, [prior]])

    x_scale = np.array([0.01, 0.01, 0.01, 0.1, 0.1, 0.1, 0.02])
    sol = least_squares(resid, np.zeros(7), method="trf", x_scale=x_scale, diff_step=1e-3, max_nfev=60)
    p = sol.x
    cam = cam_of(p)
    S2 = ct.samples(st.coarse_spacing_m)
    Xc = cam.to_cam(S2.P)
    sc = float(_score_points(lv, cam.project_cam(Xc), cam.project_cam(cam.to_cam(S2.P + 0.1 * S2.D)), Xc[:, 2],
                             S2.kind, tau, st.miss_cost))
    return Pose(rodrigues(p[:3]) @ pose.R, pose.C + p[3:6], pose.f * float(np.exp(p[6])), 0.0, sc)


# ---- 3. fine ---------------------------------------------------------------------------------------------

N_CAM = 10  # rotation (3), position (3), log focal length, k1, cx, cy
BAND_IDS = tuple(i for i, ln in enumerate(ct.LINES) if ln.kind == ct.RIDGE)
N_THETA = N_CAM + len(BAND_IDS)  # plus one offset (m) for each painted band: paint is not where the plan says


@dataclass(frozen=True)
class Model:
    """The court samples for the fine stage, with each one's across-the-band direction and band number."""

    S: ct.Samples
    side: np.ndarray  # unit vector across the band, in its surface (zero for a corner)
    band: np.ndarray  # index into BAND_IDS, or -1 for a corner


_MODELS: dict[float, Model] = {}


def model(spacing: float) -> Model:
    if spacing not in _MODELS:
        S = ct.samples(spacing)
        side = np.zeros_like(S.P)
        band = np.full(len(S.P), -1)
        for i, ln in enumerate(ct.LINES):
            m = S.line == i
            if ln.kind == ct.RIDGE:
                side[m] = np.cross(SURFACE_NORMAL[ln.family], S.D[m][0])
                band[m] = BAND_IDS.index(i)
        _MODELS[spacing] = Model(S, side, band)
    return _MODELS[spacing]


@dataclass
class Fine:
    cam: Camera
    theta_cov: np.ndarray  # over N_THETA numbers: camera (10) then band offsets
    band_offsets_m: np.ndarray
    rms_px: float
    score: float
    n_points: int
    match_share: float
    lines: tuple[str, ...]
    groups: tuple[str, ...]
    J_ok: bool
    displaced: tuple[tuple[str, float], ...] = ()


def _theta_cam(base: Camera, th: np.ndarray, f0: float) -> Camera:
    return replace(base, R=rodrigues(th[:3]) @ base.R, C=base.C + th[3:6], f=f0 * float(np.exp(th[6])), k1=th[7],
                   cx=base.cx + th[8], cy=base.cy + th[9])


def _points(md: Model, th: np.ndarray, rows: np.ndarray | slice = slice(None)) -> np.ndarray:
    off = np.where(md.band[rows] >= 0, th[N_CAM + np.maximum(md.band[rows], 0)], 0.0)
    return md.S.P[rows] + off[:, None] * md.side[rows]


def _geometry(cam: Camera, md: Model, th: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pixels, unit image normals, band half widths (px) and in-view flags of the samples."""
    P = _points(md, th)
    uv = cam.project(P)
    t = cam.project(P + 0.05 * md.S.D) - uv
    tn = np.linalg.norm(t, axis=1, keepdims=True)
    t = t / np.where(tn > 1e-9, tn, 1.0)
    normal = np.stack([-t[:, 1], t[:, 0]], axis=1)
    wid = cam.project(P + 0.5 * ct.LINE_M * md.side)
    hw = np.abs(np.einsum("ni,ni->n", wid - uv, normal))
    with np.errstate(invalid="ignore"):
        ok = (cam.depth(P) > 0.3) & np.all(np.isfinite(uv), axis=1) & (tn[:, 0] > 0.2)
        ok &= (uv[:, 0] >= 2) & (uv[:, 0] <= cam.width - 3) & (uv[:, 1] >= 2) & (uv[:, 1] <= cam.height - 3)
    return uv, normal, np.nan_to_num(hw), ok


CAM_EPS = np.array([1e-5, 1e-5, 1e-5, 1e-4, 1e-4, 1e-4, 1e-5, 1e-5, 1e-3, 1e-3])


def _jac(base: Camera, th: np.ndarray, f0: float, md: Model, rows: np.ndarray) -> np.ndarray:
    """d(pixels)/d(theta), (n, 2, N_THETA), by forward differences."""
    P = _points(md, th, rows)
    cam = _theta_cam(base, th, f0)
    uv0 = cam.project(P)
    J = np.zeros((len(rows), 2, N_THETA))
    for k in range(N_CAM):
        t = th.copy()
        t[k] += CAM_EPS[k]
        J[:, :, k] = (_theta_cam(base, t, f0).project(P) - uv0) / CAM_EPS[k]
    b = md.band[rows]
    has = b >= 0
    if has.any():
        d = (cam.project(P[has] + 1e-4 * md.side[rows][has]) - uv0[has]) / 1e-4
        J[np.nonzero(has)[0], :, N_CAM + b[has]] = d
    return J


def _priors(st: Settings, focal_px: float, f0: float, rel_sd: float) -> tuple[np.ndarray, np.ndarray]:
    mean = np.zeros(N_THETA)
    mean[6] = np.log(focal_px / f0)
    lam = np.zeros(N_THETA)
    lam[6], lam[7] = 1.0 / rel_sd ** 2, 1.0 / st.k1_sd ** 2
    lam[8] = lam[9] = 1.0 / st.centre_sd_px ** 2
    lam[N_CAM:] = 1.0 / st.paint_sd_m ** 2
    return mean, lam


def _chunks(line: np.ndarray, uv: np.ndarray, chunk_px: float) -> np.ndarray:
    """A cluster number for each point: 50 px stretches of each line."""
    out = np.empty(len(line), np.int64)
    cid = -1
    for li in np.unique(line):
        m = np.nonzero(line == li)[0]
        run = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(uv[m], axis=0), axis=1))])
        k = np.floor(run / chunk_px).astype(np.int64)
        out[m] = cid + 1 + k
        cid = int(out[m].max())
    return out


def fine(feat: Features, pose: Pose, focal_px: float, rel_sd: float, st: Settings = DEFAULT) -> Fine:
    """Gauss-Newton on point-to-line distances in the full-size frame, with the cluster-robust covariance."""
    md = model(st.fine_spacing_m)
    S = md.S
    base = _cam(feat.width, feat.height, pose.R, pose.C, pose.f, 0.0)
    f0 = pose.f
    th = np.zeros(N_THETA)
    mean, lam = _priors(st, focal_px, f0, rel_sd)
    bad = Fine(base, np.full((N_THETA, N_THETA), np.inf), np.zeros(len(BAND_IDS)), np.inf, -np.inf, 0, 0.0, (), (),
               False)
    for radius in st.radii_px:
        cam = _theta_cam(base, th, f0)
        uv, nrm, hw, vis = _geometry(cam, md, th)
        idx = np.nonzero(vis)[0]
        if len(idx) < 8:
            return bad
        got = search(feat, uv[idx], nrm[idx], S.kind[idx], hw[idx], radius)
        sel = idx[got.ok]
        if len(sel) < 8:
            return bad
        q = uv[sel] + got.offset[got.ok][:, None] * nrm[sel]
        n_sel = nrm[sel]
        for _ in range(2):
            J = np.einsum("ni,nik->nk", n_sel, _jac(base, th, f0, md, sel))
            r = np.einsum("ni,ni->n", _theta_cam(base, th, f0).project(_points(md, th, sel)) - q, n_sel)
            fin = np.isfinite(r) & np.all(np.isfinite(J), axis=1)
            if fin.sum() < 8:
                return bad
            J, r = J[fin], r[fin]
            a = np.abs(r)
            w = np.where(a <= st.huber_px, 1.0, st.huber_px / np.maximum(a, 1e-9))
            H = J.T @ (w[:, None] * J) + np.diag(lam)
            g = J.T @ (w * r) + lam * (th - mean)
            try:
                step = -np.linalg.lstsq(H, g, rcond=None)[0]
            except np.linalg.LinAlgError:
                return bad
            step[:3] = np.clip(step[:3], -0.05, 0.05)
            step[3:6] = np.clip(step[3:6], -0.5, 0.5)
            step[8:10] = np.clip(step[8:10], -20.0, 20.0)
            th = th + step
    cam = _theta_cam(base, th, f0)
    uv, nrm, hw, vis = _geometry(cam, md, th)
    idx = np.nonzero(vis)[0]
    if len(idx) < 8:
        return bad
    got = search(feat, uv[idx], nrm[idx], S.kind[idx], hw[idx], st.match_px + 1.0)
    matched = got.ok & (np.abs(np.nan_to_num(got.offset, nan=99.0)) <= st.match_px)
    sel = idx[matched]
    score = float(matched.sum() - 0.5 * (~matched).sum())
    lines, groups = [], set()
    for i, ln in enumerate(ct.LINES):
        n_in = int((S.line[idx] == i).sum())
        n_m = int((S.line[sel] == i).sum())
        if n_m >= st.min_line_points and n_m >= st.min_line_share * max(n_in, 1):
            lines.append(ln.name)
            groups.add(DIRECTION_GROUP[ln.name])
    displaced = []
    for i, ln in enumerate(ct.LINES):
        rows = idx[S.line[idx] == i]
        if ln.kind != ct.RIDGE or ln.name in lines or len(rows) < 20:
            continue
        wide = search(feat, uv[rows], nrm[rows], S.kind[rows], hw[rows], st.wide_px)
        o = wide.offset[wide.ok]
        if len(o) >= st.displaced_share * len(rows):
            med = float(np.median(o))
            if abs(med) > st.displaced_px and float(np.median(np.abs(o - med))) < 2.5:
                displaced.append((ln.name, med))
    share = len(sel) / max(len(idx), 1)
    if len(sel) < N_CAM + 2:
        return Fine(cam, bad.theta_cov, th[N_CAM:], np.inf, score, len(sel), share, tuple(lines),
                    tuple(sorted(groups)), False)
    q = uv[sel] + got.offset[matched][:, None] * nrm[sel]
    r = np.einsum("ni,ni->n", uv[sel] - q, nrm[sel])
    J = np.einsum("ni,nik->nk", nrm[sel], _jac(base, th, f0, md, sel))
    fin = np.isfinite(r) & np.all(np.isfinite(J), axis=1)
    sel, r, J = sel[fin], r[fin], J[fin]
    a = np.abs(r)
    w = np.where(a <= st.huber_px, 1.0, st.huber_px / np.maximum(a, 1e-9))
    H = J.T @ (w[:, None] * J) + np.diag(lam)
    chunk = _chunks(S.line[sel], uv[sel], st.chunk_px)
    G = int(chunk.max()) + 1
    gsum = np.zeros((G, N_THETA))
    np.add.at(gsum, chunk, J * (w * r)[:, None])
    meat = gsum.T @ gsum
    n = len(sel)
    corr = (G / max(G - 1, 1)) * ((n - 1) / max(n - N_CAM, 1))
    try:
        Hi = np.linalg.inv(H)
        cov = (st.uncertainty_scale ** 2) * (Hi @ (corr * meat + np.diag(lam)) @ Hi)
        ok = bool(np.all(np.isfinite(cov)))
    except np.linalg.LinAlgError:
        cov, ok = bad.theta_cov, False
    return Fine(cam, cov, th[N_CAM:].copy(), float(np.sqrt(np.mean(r ** 2))), score, n, share, tuple(lines),
                tuple(sorted(groups)), ok, tuple(displaced))


def position_cov(fn: Fine) -> np.ndarray:
    return fn.theta_cov[3:6, 3:6]


WALL_BAND = {"tin": "tin", "service": "service", "out": "front_out"}


def wall_pixels(fn: Fine, names: tuple[str, ...] = ct.FOUR_WALL_POINTS) -> dict[str, dict]:
    """Each wall point's pixel through the solved camera (its band moved by the solved paint offset), its sd (px)
    and whether it is in the frame."""
    cam = fn.cam
    X = ct.wall_points(names).copy()
    bands = [BAND_IDS.index(ct.LINE_NAMES.index(WALL_BAND[n.split("_")[0]])) for n in names]
    X[:, 1] += fn.band_offsets_m[bands]
    uv = cam.project(X)
    inside = cam.in_frame(X)
    sds = np.full((len(names), 2), np.nan)
    if np.all(np.isfinite(fn.theta_cov)):
        base = replace(cam, k1=0.0)
        th0 = np.zeros(N_THETA)
        th0[7] = cam.k1
        uv0 = _theta_cam(base, th0, cam.f).project(X)
        J = np.zeros((len(names), 2, N_THETA))
        for k in range(N_CAM):
            t = th0.copy()
            t[k] += CAM_EPS[k]
            J[:, :, k] = (_theta_cam(base, t, cam.f).project(X) - uv0) / CAM_EPS[k]
        up = (cam.project(X + np.array([0.0, 1e-4, 0.0])) - uv0) / 1e-4
        for i, b in enumerate(bands):
            J[i, :, N_CAM + b] = up[i]
        for i in range(len(names)):
            sds[i] = np.sqrt(np.clip(np.diag(J[i] @ fn.theta_cov @ J[i].T), 0, None))
    return {n: {"px": [float(uv[i, 0]), float(uv[i, 1])], "sd_px": [float(sds[i, 0]), float(sds[i, 1])],
                "in_frame": bool(inside[i])} for i, n in enumerate(names)}


def unexplained_share(feat: Features, cam: Camera, st: Settings = DEFAULT) -> float:
    """The share of clearly found line pixels (black-hat over 1.5 x the threshold, half size) that lie off every
    court band as the solved camera draws them: line the answer cannot explain. 0 when too few are found."""
    import cv2

    from autocal.render import project_polygon

    lv = feat.levels[1]
    strong = cv2.resize(feat.ridge, (lv.w, lv.h), interpolation=cv2.INTER_AREA) > 1.5 * feat.ridge_thr
    if strong.sum() < 50:
        return 0.0
    camq = cam.scaled(lv.scale)
    raster = np.zeros((lv.h, lv.w), np.uint8)
    for X in ct.BANDS.values():
        uv = project_polygon(camq, X)
        if uv is not None:
            pts = np.clip(np.round(uv * 16), -(1 << 28), 1 << 28).astype(np.int32).reshape(-1, 1, 2)
            cv2.fillPoly(raster, [pts], 1, lineType=cv2.LINE_8, shift=4)
    k = 2 * st.unexplained_margin_px + 1
    raster = cv2.dilate(raster, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    return float((strong & (raster == 0)).sum() / strong.sum())


def solve(feat: Features, focal_px: float, from_sidecar: bool, st: Settings = DEFAULT) -> Solution:
    """Find the phone from one frame's features. focal_px: from the sidecar's field of view, or nominal."""
    rel_sd = st.focal_rel_sd_sidecar if from_sidecar else st.focal_rel_sd_nominal
    if feat.line_share < 1e-4:
        return Solution(False, "not found: no court lines were found in the frame", focal_prior_px=focal_px,
                        focal_rel_sd=rel_sd)
    if feat.line_share > MAX_LINE_SHARE:
        return Solution(False, f"not found: {100 * feat.line_share:.0f}% of the frame looks like line, so the lines "
                        "cannot be told from noise", focal_prior_px=focal_px, focal_rel_sd=rel_sd)
    starts = coarse(feat, focal_px, not from_sidecar, st)
    refined = []
    for p in starts:
        q = _chamfer(feat, p, 0, focal_px, rel_sd, st)
        refined.append(q)
    refined.sort(key=lambda p: -p.score)
    best2: list[Pose] = []
    for p in refined[:3]:
        q = _chamfer(feat, p, 1, focal_px, rel_sd, st)
        best2.append(q)
    best2.sort(key=lambda p: -p.score)
    fines = []
    for p in best2[:2]:
        fines.append((fine(feat, p, focal_px, rel_sd, st), p))
    fines.sort(key=lambda t: -t[0].score)
    top, _ = fines[0]
    runner, gap = None, float("nan")
    for fn, _p in fines[1:]:
        d_m = float(np.linalg.norm(fn.cam.C - top.cam.C))
        d_deg = rotation_gap_deg(fn.cam.R, top.cam.R)
        if d_m > st.same_pose_m or d_deg > st.same_pose_deg:
            runner, gap = fn, d_m
    pos_sd = np.sqrt(np.clip(np.diag(position_cov(top)), 0, None)) if top.J_ok else np.full(3, np.inf)
    big_var = float(np.max(np.linalg.eigvalsh(position_cov(top)))) if top.J_ok else float("inf")
    degenerate = top.J_ok and not (np.isfinite(big_var) and big_var >= 0.0)  # same refusals as sqrt(NaN) gave
    big_sd = float(np.sqrt(big_var)) if not degenerate else float("nan")
    C = top.cam.C
    why = []
    if not top.J_ok:
        why.append("the fit did not settle")
    if degenerate:
        why.append("the fit is degenerate (its position covariance is not positive)")
    if len(top.lines) < st.min_lines:
        why.append(f"{len(top.lines)} court lines matched, {st.min_lines} needed")
    if len(top.groups) < st.min_groups:
        why.append(f"lines in {len(top.groups)} of the court's directions, {st.min_groups} needed")
    if not degenerate and not big_sd <= st.max_position_sd_m:
        why.append(f"the lens position's sd is {big_sd:.2f} m, over {st.max_position_sd_m:.2f} m")
    painted = [n for n in top.lines if ct.LINES[ct.LINE_NAMES.index(n)].kind == ct.RIDGE]
    if len(painted) < st.min_painted:
        why.append(f"{len(painted)} painted lines matched, {st.min_painted} needed")
    unexplained = unexplained_share(feat, top.cam, st) if top.J_ok else 1.0
    if unexplained > st.max_unexplained:
        why.append(f"{100 * unexplained:.0f}% of the clearly seen line lies off every court line in this answer "
                   f"(at most {100 * st.max_unexplained:.0f}%)")
    if top.displaced:
        why.append("a painted line in view does not fit: " + ", ".join(f"{n} is {abs(o):.0f} px off"
                                                                       for n, o in top.displaced))
    if top.match_share < st.min_match_share:
        why.append(f"{100 * top.match_share:.0f}% of the lines in view matched, {100 * st.min_match_share:.0f}% needed")
    if not (st.region_x[0] <= C[0] <= st.region_x[1] and st.region_z[0] <= C[2] <= st.region_z[1]
            and st.region_h[0] <= C[1] <= st.region_h[1]):
        why.append("the lens came out outside the court's neighbourhood")
    ru = runner.score if runner is not None else 0.0
    if runner is not None and top.score > 0 and ru >= st.ambiguity * top.score:
        why.append(f"another pose {gap:.1f} m away explains the lines almost as well ({ru:.0f} against "
                   f"{top.score:.0f}): ambiguous")
    found = not why
    yaw, pitch, roll = angles(top.cam.R)
    return Solution(found, "found" if found else "not found: " + "; ".join(why), top.cam, top.theta_cov, pos_sd,
                    top.rms_px, top.lines, top.groups, top.match_share, top.score, ru, gap, top.n_points, focal_px,
                    rel_sd, {"yaw_deg": yaw, "pitch_deg": pitch, "roll_deg": roll, "largest_position_sd_m": big_sd,
                             "unexplained_share": unexplained,
                             "starts": len(starts)},
                    wall_pixels(top), {ct.LINES[i].name: float(v) for i, v in zip(BAND_IDS, top.band_offsets_m)})
