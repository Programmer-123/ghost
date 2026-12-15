"""The bounce fit: two ballistic arcs that meet on the floor, fitted to one ball track in the image. Owner: aryan.

Model. Around the bounce time t0 the ball's centre is X(t) = B + V1 tau + g tau^2 / 2 before (tau = t - t0 < 0)
and X(t) = B + V2 tau + g tau^2 / 2 after, with B = (bx, r, bz) on the floor (r = the ball's radius, so B is the
centre at touch-down; bx, bz are the floor point under it) and g = (0, -9.81, 0). Unknowns: bx, bz, V1, V2 (8).
Drag (about 3 m/s^2 at 15 m/s) and spin are left out: over the fit's FIT_HALF_S either side they move the ball
under a centimetre. The camera is the floor map's, so the depth along the court is fixed twice over: by gravity
(the arcs' curvature in metres) and by the floor (B is where the ray through the kink meets the floor).

For a given t0 the pixel equations are linear in the unknowns once multiplied out by the depth:
(M_1 - u M_3) . X + (m_1 - u m_3) = 0 (and the same with v), where [M | m] = K [R | -R C]. Dividing each row by the
point's depth makes it a pixel residual; the depths come from the previous solve (three passes, as iteratively
reweighted least squares). The same for one arc through all the points (6 unknowns: no bounce).

Search. t0 is tried every half frame along the track. At each, the points within FIT_HALF_S are fitted both ways;
the bounce must be physical (falling before, rising after, horizontal speed not gained, its direction kept, the
floor point inside the court) and must beat one arc by F >= F_MIN: (SSR_one - SSR_bounce) / 3 / sigma^2. The
earliest such kink is the first bounce. Then t0 is searched every tenth of a frame on that kink's own points
(a fixed set, so the profile compares like with like), with the floor sound as a soft prior when there is one.

Uncertainty of the floor point, per axis: the fit's covariance (sigma^2 (J^T J)^-1, sigma at least PX_FLOOR px),
plus the bounce time's share, plus the floor map's own error at that pixel (floor.py), added in quadrature and
multiplied by COVER_K. The time share is the larger of how far B moves over the t0 values the profile allows
(chi^2 within 1 of the best) and a frame-interval floor: the bounce falls somewhere between two frames, so t0 is
not known better than dt / sqrt(12) (a uniform spread over one frame), times how fast B moves with t0 (dB/dt0 from
the profile's neighbours). The floor was added after review (post hoc): the profile's sigma^2 sits on the PX_FLOOR
floor while the misfit is systematic, so its chi^2 <= 1 band was narrower than the 0.1-frame grid and the time
share came out 0 on most bounces.

A fourth part, the pixel registration (added in the second review round, post hoc): the ball's centroid and the
floor map's pixels agree only to the pixel grid's convention (a pixel's centre at j or at j + 1/2, which the click
tool and the detector need not share) and a thresholded blob's sub-pixel bias. Both move the whole track at once, so
they do not average away over its points and the residuals cannot show them (the fit absorbs a common shift). The
whole track is taken as known to one pixel, uniformly: REG_PX = 1 / sqrt(12) px per image axis (ASSUMED), carried to
the floor point by the fit itself (refits with the track moved half a pixel either way). It never moves the bounce.
It is an allowance for a real bias of unknown size, not measured on any real clip; the MOCK shortfall that led to it
was the MOCK renderer's own half-pixel offset (docs/frontier/BOUNCE.md, section 3).

The incoming arc must come off the front wall (`from_the_wall`, also post hoc): it must move away from the front
wall; traced back with its velocity at the bounce, the ball's centre must not reach the front wall plane after the
wall moment (drag and a side wall only slow the ball along the court, so the true ball reached the wall plane
earlier, never later); and it must be above the floor at the wall moment (between the wall and its first bounce the
ball is in the air). Slack: COVER_K sds of the fit, plus the wall moment's own error (the sound's travel from
anywhere on the front wall, WALL_TIME_SLACK_S). A ball that strikes the back wall on the full before the floor fails
the first test: such a bounce is not measured (BOUNCE.md, limits). Third round (bounce240, post hoc): the first test
asks that the arc be SHOWN to move away from the front wall, its speed along the court above COVER_K of its own sds
(AWAY_SHOWN). A ball off the front wall moves away from it until it bounces (drag and a side wall slow it along the
court but never turn it round), so a true bounce is refused only when the fit cannot tell the arc's direction to
COVER_K sds, as on a short, still or faint track, and on some 60 fps arcs, which fix the speed along the line of sight
badly: that is its cost (BOUNCE.md).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from bounce.camera import Camera
from bounce.floor import metres_per_px
from physics.ball import COURT_LENGTH_M, COURT_WIDTH_M, FLOOR_COR, GRAVITY, TANGENT_KEEP

G = np.array([0.0, -GRAVITY, 0.0])
BALL_R_M = 0.020
FIT_HALF_S = 0.10  # points within this of t0 enter the fit (6 frames at 60 fps, 24 at 240)
MIN_SIDE = 3  # tracked frames needed on each side of the bounce
F_MIN = 20.0  # the bounce must fit this much better than one arc (F ratio), as wall_point's TURN_F_MIN
PX_FLOOR = 0.5  # the smallest pixel error claimed for a ball centre
COVER_K = 2.5  # stated uncertainty = COVER_K x the combined sd, per axis. Pre-registered before any run
COURT_MARGIN_M = 0.30  # a floor point this far outside the court is not a bounce on it
SPEED_GAIN_MAX = 1.10  # friction cannot speed the ball up along the floor (10% slack for noise)
SPEED_KEEP_MIN = 0.40  # nor take more than 60% of it away (physics/ball.py keeps 75%). ASSUMED
# A ball that struck the front wall above the tin (0.48 m) lands at sqrt(2 g 0.46) = 3.0 m/s downwards or faster
# (drag takes a little off): a kink falling slower than MIN_FALL_MPS is not a drive's floor bounce (a player's edge,
# a shadow). It rises at FLOOR_COR (about 0.4) of that. ASSUMED margins.
MIN_FALL_MPS = 2.5
MIN_RISE_MPS = 0.5
OUTLIER_K = 4.0  # a point this many robust sds off the fit is dropped once
# A soft bounce law: the speed along the line of sight is barely fixed by the image on the short arc after the
# bounce, and without help the fit can make it absurd while the floor point stays right. Added after seed 0's run.
BOUNCE_PRIOR = True
PRIOR_V_SD = 3.0  # m/s per component: wide enough for e 0.2 to 0.6 and keep 0.5 to 1.0 at drive speeds. ASSUMED
PHYS_K = 0.0  # sds of slack in the physics tests. 3.0 was tried after seed 0 and let false kinks through: see the doc
TIME_FLOOR = True  # the frame-interval floor on the time share (module doc). Added after review (post hoc)
REGISTRATION = True  # the pixel registration part (module doc). Added in the second review round (post hoc)
REG_PX = 1.0 / math.sqrt(12.0)  # the track's common pixel shift: uniform over one pixel, per image axis. ASSUMED
REG_STEP_PX = 0.5  # the refits move the whole track this far either way (the fit is linear in it to well under 1%)
WALL_RULE = True  # the incoming arc must come off the front wall (module doc, from_the_wall). Post hoc
# bounce240 (post hoc): the first test asks that the arc be SHOWN to move away from the front wall (its speed along
# the court above COVER_K sds), not only that it be not shown to move towards it. A short, still or faint track
# fixes that speed so loosely that the old test could not refuse it (BOUNCE.md, third round).
AWAY_SHOWN = True
# The wall moment is the wall sound's arrival less its travel from the session's target, but the ball may strike
# anywhere on the front wall below the out line: by the triangle inequality the travel is then off by at most the
# wall's diagonal (6.4 m by 4.57 m) over the speed of sound.
WALL_TIME_SLACK_S = math.hypot(COURT_WIDTH_M, 4.57) / 343.0


@dataclass
class Arcs:
    t0: float
    theta: np.ndarray  # bx, bz, V1 (3), V2 (3)
    ssr: float
    n_before: int
    n_after: int
    cov_unit: np.ndarray  # (J^T J)^-1 in pixel units
    resid: np.ndarray  # (n, 2) pixels

    @property
    def B(self) -> np.ndarray:
        return np.array([self.theta[0], BALL_R_M, self.theta[1]])

    @property
    def v1(self) -> np.ndarray:
        return self.theta[2:5]

    @property
    def v2(self) -> np.ndarray:
        return self.theta[5:8]


def _algebra(cam: Camera, uv: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per point: a_u, a_v (n, 3) and their constants (n, 2)."""
    M = cam.M
    m = -M @ cam.C
    a_u = M[0][None, :] - uv[:, :1] * M[2][None, :]
    a_v = M[1][None, :] - uv[:, 1:] * M[2][None, :]
    k = np.c_[m[0] - uv[:, 0] * m[2], m[1] - uv[:, 1] * m[2]]
    return a_u, a_v, k


def _solve(cam: Camera, uv: np.ndarray, design: np.ndarray, const: np.ndarray, X_of, strict: bool = True,
           prior: tuple[np.ndarray, np.ndarray] | None = None
           ) -> tuple[np.ndarray, float, np.ndarray, np.ndarray] | None:
    """IRLS for X_i = design_i theta + const_i. design: (n, 3, k); const: (n, 3). Returns (theta, ssr, cov, resid).
    strict: None when a point lands behind the lens; else the residuals at clamped depths (one arc's misfit)."""
    a_u, a_v, kk = _algebra(cam, uv)
    Au = np.einsum("nj,njk->nk", a_u, design)
    Av = np.einsum("nj,njk->nk", a_v, design)
    bu = -(np.einsum("nj,nj->n", a_u, const) + kk[:, 0])
    bv = -(np.einsum("nj,nj->n", a_v, const) + kk[:, 1])
    w = np.ones(len(uv))
    theta = None
    P, pb = prior if prior is not None else (np.zeros((0, Au.shape[1])), np.zeros(0))
    for _ in range(4):
        A = np.r_[Au * w[:, None], Av * w[:, None], P]
        b = np.r_[bu * w, bv * w, pb]
        sol, _, rank, _ = np.linalg.lstsq(A, b, rcond=None)
        if rank < A.shape[1]:
            return None
        theta = sol
        d = cam.depth(X_of(theta))
        w = 1.0 / np.maximum(d, 0.2)
    assert theta is not None
    A = np.r_[Au * w[:, None], Av * w[:, None]]
    pred = cam.project(X_of(theta))
    if not np.all(d > 0.2) or not np.all(np.isfinite(pred)):
        if strict:
            return None
        alg = (A @ theta - np.r_[bu * w, bv * w]).reshape(2, -1).T  # pixel-like residuals at clamped depths
        return theta, float((alg ** 2).sum()), np.eye(A.shape[1]), alg
    resid = uv - pred
    try:
        cov = np.linalg.inv(A.T @ A + P.T @ P)
    except np.linalg.LinAlgError:
        return None
    return theta, float((resid ** 2).sum()), cov, resid


def fit_bounce(cam: Camera, t: np.ndarray, uv: np.ndarray, t0: float) -> Arcs | None:
    tau = t - t0
    pre = tau < 0
    n = len(t)
    design = np.zeros((n, 3, 8))
    design[:, 0, 0] = 1.0
    design[:, 2, 1] = 1.0
    for j in range(3):
        design[:, j, 2 + j] = np.where(pre, tau, 0.0)
        design[:, j, 5 + j] = np.where(pre, 0.0, tau)
    const = np.zeros((n, 3))
    const[:, 1] = BALL_R_M
    const += 0.5 * G[None, :] * (tau ** 2)[:, None]

    def X_of(th: np.ndarray) -> np.ndarray:
        return np.einsum("njk,k->nj", design, th) + const

    got = _solve(cam, uv, design, const, X_of, prior=_bounce_prior() if BOUNCE_PRIOR else None)
    if got is None:
        return None
    theta, ssr, cov, resid = got
    return Arcs(t0, theta, ssr, int(pre.sum()), int((~pre).sum()), cov, resid)


def _bounce_prior() -> tuple[np.ndarray, np.ndarray]:
    """Soft rows V2 ~ (k V1x, -e V1y, k V1z) with physics/ball.py's TANGENT_KEEP and FLOOR_COR, sd PRIOR_V_SD m/s
    per component, in the fit's pixel units (one pixel of residual per PRIOR_V_SD)."""
    w = 1.0 / PRIOR_V_SD
    P = np.zeros((3, 8))
    P[0, 2], P[0, 5] = -TANGENT_KEEP, 1.0
    P[1, 3], P[1, 6] = FLOOR_COR, 1.0
    P[2, 4], P[2, 7] = -TANGENT_KEEP, 1.0
    return P * w, np.zeros(3)


def fit_one_arc(cam: Camera, t: np.ndarray, uv: np.ndarray) -> float:
    """Pixel SSR of one ballistic arc through all the points (no bounce); inf when it cannot be fitted."""
    tau = t - t.mean()
    n = len(t)
    design = np.zeros((n, 3, 6))
    for j in range(3):
        design[:, j, j] = 1.0
        design[:, j, 3 + j] = tau
    const = 0.5 * G[None, :] * (tau ** 2)[:, None]

    def X_of(th: np.ndarray) -> np.ndarray:
        return np.einsum("njk,k->nj", design, th) + const

    got = _solve(cam, uv, design, const, X_of, strict=False)
    return math.inf if got is None else got[1]


def physical(a: Arcs, sigma2: float = PX_FLOOR ** 2) -> str:
    """'' when the kink is a floor bounce a ball can make, else why not. The velocities are tested within their own
    uncertainty (PHYS_K sds of the fit at sigma2): a ball coming straight at the lens has a speed along the line of
    sight the image barely fixes, while the floor point stays well fixed, and noise must not throw a bounce out."""
    sd = np.sqrt(np.maximum(np.diag(a.cov_unit) * sigma2, 0.0))
    v1, v2 = a.v1, a.v2
    s1, s2 = sd[2:5], sd[5:8]
    if v1[1] > -MIN_FALL_MPS + PHYS_K * s1[1] or v2[1] < MIN_RISE_MPS - PHYS_K * s2[1]:
        return "not falling fast enough before and rising after"
    h1, h2 = float(np.hypot(v1[0], v1[2])), float(np.hypot(v2[0], v2[2]))
    sh1 = float(np.hypot(v1[0] * s1[0], v1[2] * s1[2])) / max(h1, 1e-6)
    sh2 = float(np.hypot(v2[0] * s2[0], v2[2] * s2[2])) / max(h2, 1e-6)
    slack = PHYS_K * float(np.hypot(sh1, sh2))
    if h2 > SPEED_GAIN_MAX * h1 + 0.3 + slack:
        return "faster along the floor after the kink"
    if h2 < SPEED_KEEP_MIN * h1 - slack:
        return "lost too much speed along the floor"
    if h1 > 0.5 + PHYS_K * sh1 and h2 > 0.5 + PHYS_K * sh2 and (v1[0] * v2[0] + v1[2] * v2[2]) < 0:
        return "direction along the floor turned back"
    bx, bz = a.theta[0], a.theta[1]
    if not (-COURT_MARGIN_M <= bx <= COURT_WIDTH_M + COURT_MARGIN_M and -COURT_MARGIN_M <= bz
            <= COURT_LENGTH_M + COURT_MARGIN_M):
        return "floor point outside the court"
    return ""


@dataclass
class Kink:
    t0: float
    F: float
    arcs: Arcs
    t: np.ndarray  # the fixed point set used for the fine search
    uv: np.ndarray
    sigma2: float


def coarse_kinks(cam: Camera, t: np.ndarray, uv: np.ndarray, dt: float, t_lo: float, t_hi: float) -> list[Kink]:
    """The physical kinks with F >= F_MIN on a half-frame grid between t_lo and t_hi, at least FIT_HALF_S apart
    (strongest first), returned in time order."""
    if len(t) < 2 * MIN_SIDE:
        return []
    grid = np.arange(max(t_lo, t[0]), min(t_hi, t[-1]) + 1e-9, 0.5 * dt)
    rows: list[Kink | None] = []
    for g in grid:
        sel = np.abs(t - g) <= FIT_HALF_S + 1e-9
        ts, us = t[sel], uv[sel]
        nb, na = int((ts < g).sum()), int((ts >= g).sum())
        if nb < MIN_SIDE or na < MIN_SIDE:
            rows.append(None)
            continue
        a = fit_bounce(cam, ts, us, float(g))
        dof = max(1, 2 * len(ts) - 9)
        s2 = max(PX_FLOOR ** 2, a.ssr / dof) if a is not None else 0.0
        if a is None or physical(a, s2):
            rows.append(None)
            continue
        one = fit_one_arc(cam, ts, us)
        F = (one - a.ssr) / 3.0 / s2 if math.isfinite(one) else 0.0
        rows.append(Kink(float(g), float(F), a, ts, us, s2) if F >= F_MIN else None)
    # A kink's fit window reaches FIT_HALF_S either side, so a window that holds the real bounce off its centre
    # also beats one arc. Keep the strongest kink and drop every other within FIT_HALF_S of it, then the next.
    left = sorted((k for k in rows if k is not None), key=lambda k: -k.F)
    out: list[Kink] = []
    for k in left:
        if all(abs(k.t0 - o.t0) > FIT_HALF_S for o in out):
            out.append(k)
    return sorted(out, key=lambda k: k.t0)


@dataclass
class Fine:
    arcs: Arcs
    t_free: float  # best t0 without the prior
    t_half_s: float  # profile half-width (chi^2 <= 1), s
    b_spread: np.ndarray  # the time share of (bx, bz)'s sd, m: max(profile half-range, frame floor)
    sigma2: float
    fit_sd: np.ndarray  # sd of (bx, bz) from the fit at the chosen t0, m
    prior_used: bool
    n_dropped: int = 0
    profile: list[tuple[float, float]] = field(default_factory=list)
    band_spread: np.ndarray = field(default_factory=lambda: np.zeros(2))  # half-range over the chi^2 <= 1 band, m
    frame_floor: np.ndarray = field(default_factory=lambda: np.zeros(2))  # |dB/dt0| dt / sqrt(12), m
    band_points: int = 0  # grid points inside the band (fewer than 3: unresolved, the floor carries the time share)
    reg_sd: np.ndarray = field(default_factory=lambda: np.zeros(2))  # the pixel registration part of (bx, bz), m


def fine_fit(cam: Camera, k: Kink, dt: float, prior: tuple[float, float] | None = None) -> Fine | None:
    """The tenth-of-a-frame search on the kink's own points, one outlier pass, the profile and the sds."""
    t, uv = k.t, k.uv
    dropped = 0
    for _ in range(2):
        grid = k.t0 + np.arange(-15, 16) * dt / 10.0
        fits: list[Arcs | None] = []
        for g in grid:
            nb, na = int((t < g).sum()), int((t >= g).sum())
            a = fit_bounce(cam, t, uv, float(g)) if nb >= MIN_SIDE and na >= MIN_SIDE else None
            fits.append(a if a is not None and not physical(a, k.sigma2) else None)
        ssr = np.array([np.inf if a is None else a.ssr for a in fits])
        if not np.isfinite(ssr).any():
            return None
        i_free = int(np.argmin(ssr))
        dof = max(1, 2 * len(t) - 9)
        s2 = max(PX_FLOOR ** 2, ssr[i_free] / dof)
        best = fits[i_free]
        assert best is not None
        r = np.hypot(best.resid[:, 0], best.resid[:, 1])
        mad = 1.4826 * float(np.median(np.abs(r - np.median(r))))
        bad = r > max(3.0, OUTLIER_K * max(mad, PX_FLOOR))
        if dropped or not bad.any() or len(t) - int(bad.sum()) < 2 * MIN_SIDE + 1:
            break
        dropped = int(bad.sum())
        t, uv = t[~bad], uv[~bad]
    chi = (ssr - ssr[i_free]) / s2
    cost = chi.copy()
    if prior is not None:
        cost = cost + ((grid - prior[0]) / prior[1]) ** 2
    i_use = int(np.argmin(cost))
    a = fits[i_use]
    assert a is not None
    inside = [j for j in range(len(grid)) if np.isfinite(chi[j]) and chi[j] <= 1.0 and fits[j] is not None]
    bs = np.array([[fits[j].theta[0], fits[j].theta[1]] for j in inside])  # type: ignore[union-attr]
    band = 0.5 * (bs.max(axis=0) - bs.min(axis=0)) if len(bs) else np.zeros(2)
    half = 0.5 * float(grid[inside].max() - grid[inside].min()) if inside else math.inf
    floor = _b_rate(fits, grid, i_use, a) * dt / math.sqrt(12.0) if TIME_FLOOR else np.zeros(2)
    spread = np.maximum(band, floor)
    sd = np.sqrt(np.maximum(np.diag(a.cov_unit)[:2] * s2, 0.0))
    reg = registration_sd(cam, t, uv, a) if REGISTRATION else np.zeros(2)
    return Fine(a, float(grid[i_free]), half, spread, s2, sd, prior is not None, dropped,
                [(float(g), float(c)) for g, c in zip(grid, chi) if np.isfinite(c)], band, floor, len(inside), reg)


def registration_sd(cam: Camera, t: np.ndarray, uv: np.ndarray, a: Arcs) -> np.ndarray:
    """The pixel registration part of (bx, bz)'s sd, m (module doc): the floor point's shift per pixel of common
    shift of the whole track (central differences of refits at the same t0, REG_STEP_PX either way in u, then in
    v), times REG_PX, the two image axes in quadrature. A refit that fails gives the ball's floor scale instead."""
    cols = []
    for d in (np.array([1.0, 0.0]), np.array([0.0, 1.0])):
        hi = fit_bounce(cam, t, uv + REG_STEP_PX * d, a.t0)
        lo = fit_bounce(cam, t, uv - REG_STEP_PX * d, a.t0)
        if hi is None or lo is None:
            return REG_PX * np.sqrt((metres_per_px(cam, cam.project(a.B))[0] ** 2).sum(axis=1))
        cols.append((hi.theta[:2] - lo.theta[:2]) / (2.0 * REG_STEP_PX))
    J = np.stack(cols, axis=1)  # rows bx, bz; columns u, v: metres per pixel of common shift
    return REG_PX * np.sqrt((J ** 2).sum(axis=1))


def from_the_wall(a: Arcs, t_wall: float, sigma2: float) -> str:
    """'' when the incoming arc can have come off the front wall at the wall moment t_wall (module doc), else why
    not. z is from the front wall, so the ball's centre there is at z = BALL_R_M; tau = t_wall - t0 < 0."""
    tau = float(t_wall) - a.t0
    if tau >= 0:
        return ""
    cov = a.cov_unit * sigma2
    v1 = a.v1
    sd_vz = math.sqrt(max(float(cov[4, 4]), 0.0))
    if float(v1[2]) < -COVER_K * sd_vz:
        return "the incoming arc moves towards the front wall (it did not come off it)"
    if AWAY_SHOWN and float(v1[2]) <= COVER_K * sd_vz:
        return (f"the incoming arc is not shown to move away from the front wall ({float(v1[2]):.1f} +- {sd_vz:.1f} "
                "m/s along the court)")
    z_w = float(a.theta[1]) + float(v1[2]) * tau
    gz = np.zeros(8)
    gz[1], gz[4] = 1.0, tau
    sd_z = math.sqrt(max(float(gz @ cov @ gz), 0.0))
    if z_w < BALL_R_M - abs(float(v1[2])) * WALL_TIME_SLACK_S - COVER_K * sd_z:
        return (f"the incoming arc is still {BALL_R_M - z_w:.1f} m beyond the front wall at the wall moment "
                "(a ball off the wall cannot be that fast)")
    y_w = BALL_R_M + float(v1[1]) * tau + 0.5 * float(G[1]) * tau ** 2
    vy_w = float(v1[1]) + float(G[1]) * tau
    gy = np.zeros(8)
    gy[3] = tau
    sd_y = math.sqrt(max(float(gy @ cov @ gy), 0.0))
    if y_w < BALL_R_M - abs(vy_w) * WALL_TIME_SLACK_S - COVER_K * sd_y:
        return f"the incoming arc is {BALL_R_M - y_w:.1f} m below the floor at the wall moment (not the first bounce)"
    return ""


def _b_rate(fits: list[Arcs | None], grid: np.ndarray, i: int, a: Arcs) -> np.ndarray:
    """|d(bx, bz)/dt0| at grid point i, from its nearest fitted neighbours on the profile; with none, the ball's
    mean horizontal speed at the bounce (the floor point slides along the ball's path as t0 moves)."""
    lo = next((j for j in range(i - 1, -1, -1) if fits[j] is not None), None)
    hi = next((j for j in range(i + 1, len(grid)) if fits[j] is not None), None)
    j0, j1 = (lo if lo is not None else i), (hi if hi is not None else i)
    if j1 > j0:
        f0, f1 = fits[j0], fits[j1]
        assert f0 is not None and f1 is not None
        return np.abs((f1.theta[:2] - f0.theta[:2]) / (grid[j1] - grid[j0]))
    return 0.5 * np.abs(a.v1[[0, 2]] + a.v2[[0, 2]])
