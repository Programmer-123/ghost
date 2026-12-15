"""Start values and the joint solve of one delivery: release, flight, pitch, flight after the pitch. Owner: aryan.

1. Start values at the pitch: rallytrack's linear trick (_q_rows, _drag_h, Start, _bounce_ls, start_bounce,
   start_flight, lift_from_acc, copied from services/rallytrack/fit.py; a test compares them with that file's text).
   For a trial touch-down instant tb, two short arcs leave the anchor (bx, by, r) with an unknown velocity and one
   unknown vertical acceleration each; multiplied by its depth each pixel residual is linear; tb is scanned in
   half-frame steps across the junction, then in tenths of a frame.
2. The joint solve (new, written for a delivery): Levenberg-Marquardt over 14 numbers, the pitching point and
   instant (bx, by, tb), the velocity just before the pitch, the incoming flight's vertical and lateral lift numbers
   (c1, c2), the velocity just after, the outgoing flight's lift numbers, and the release instant tr. The incoming
   flight is integrated backwards from the anchor to the release, the outgoing one forwards from the lift-off tc
   later (flight.py). Residuals: pixels (Huber, corner 2.5 SDs, each sample's SD from its blob, never below 0.3 px),
   the soft turf law, the lift priors, the release priors (the flight's own position at tr is near the bowler's
   popping crease and at a bowler's height, both ASSUMED), the watch's release prior on tr and the pitch sound's
   prior on tb when matched. Samples over 4 SDs are dropped and the delivery solved once more.
3. Uncertainty (rallytrack SPEC 4.7's method): P = (J' J)^-1 of the scaled residuals at the solution, plus the
   considered part S Sigma_c S' with S = -(J' J)^-1 J' Jc over the camera's 7 numbers, a common pixel shift, kD, tc,
   the clock (d_clip, T_ro, 1/c) and the watch tie. The release speed's SD comes from the same total covariance and
   kD's direct pull on the flight. Inflation constants (set on development seeds, then frozen) are in uncert.py.
4. The method of the pitching point from what the picture gave (cusp, one_side(+sound), sound+arc, arc).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from . import flight as fl
from .camera import Camera
from .sport import Sport, Surface

G = 9.81
ACC_PRIOR_SD = 4.0  # m/s2: the start values' prior on each arc's vertical acceleration about -g (ASSUMED)
ARC_S = 0.12  # each start arc uses this long of samples next to the junction ...
ARC_REACH_S = 0.45  # ... at most this far from the trial touch-down
ARC_ACC_ERR = 3.0  # m/s2: an arc's model error (drag and lift not constant), as an extra SD growing with time
CONTACT_SD_X = 3.0  # samples within half a seen frame of the contact: 3 times their SD
HUBER = 2.5
DROP_SD = 4.0
SIDE_S = 0.05  # a side of the pitch is seen when it has a sample within this of tb (ASSUMED, rallytrack's)
SD_MIN_PX = 0.3
MAX_STEPS = 40
REL_TOL = 1e-5
RELEASE_Y = (18.9, 0.35)  # ASSUMED: the release is near the bowler's popping crease (bowltarget's RELEASE_Y_M)
RELEASE_Z = (2.1, 0.40)  # ASSUMED: a bowler's release height
FIRST_SAMPLE_SD_S = 0.003  # the release cannot come after the first sample (a one-sided prior)
NP = 14
NAMES = ("bx", "by", "tb", "vin_x", "vin_y", "vin_z", "c1_in", "c2_in", "vout_x", "vout_y", "vout_z", "c1_out",
         "c2_out", "tr")
EPS = np.array([1e-4, 1e-4, 1e-5, 1e-3, 1e-3, 1e-3, 1e-4, 1e-4, 1e-3, 1e-3, 1e-3, 1e-4, 1e-4, 1e-5])
STEP_MAX = np.array([0.3, 0.3, 0.01, 3.0, 3.0, 3.0, 0.05, 0.1, 3.0, 3.0, 3.0, 0.05, 0.1, 0.03])


def _q_rows(cam: Camera, uv: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per sample the two rows q with q . X = q . C (the pixel equations times depth)."""
    Rm = cam.R
    du = uv[:, 0] - cam.cx
    dv = uv[:, 1] - cam.cy
    qu = du[:, None] * Rm[2][None, :] - cam.f * Rm[0][None, :]
    qv = dv[:, None] * Rm[2][None, :] - cam.f * Rm[1][None, :]
    return qu, qv


def _huber_rows(r: np.ndarray) -> np.ndarray:
    """Pixel residual pairs (..., 2) in SDs carried so that their squares sum to the Huber cost (at HUBER SDs):
    the cost the LM sees is the robust one itself, with no weights to refresh between steps."""
    n = np.hypot(r[..., 0], r[..., 1])
    with np.errstate(invalid="ignore", divide="ignore"):
        k = np.where(n > HUBER, np.sqrt(np.maximum(2.0 * HUBER * n - HUBER ** 2, 0.0)) / n, 1.0)
    return r * k[..., None]


def _drag_h(v: np.ndarray, kd: float) -> np.ndarray:
    return -kd * float(np.linalg.norm(v)) * v[:2]


@dataclass
class Start:
    """A bounce's start values."""

    bxy: np.ndarray
    tb: float
    vin: np.ndarray
    vout: np.ndarray
    ain: float
    aout: float
    cost: float
    rms_px: float
    n_in: int
    n_out: int


def _bounce_ls(cam: Camera, t_in, uv_in, sd_in, t_out, uv_out, sd_out, tb: float, r: float, tc: float, kd: float,
               surf: Surface, iters: int = 3) -> tuple[np.ndarray, float, float] | None:
    """One trial tb: theta = (bx, by, vin3, ain, vout3, aout); cost (pixels and priors) and pixel RMS."""
    n_in, n_out = len(t_in), len(t_out)
    if n_in + n_out < 3:
        return None
    theta = np.zeros(10)
    theta[5] = theta[9] = -G
    depth_in = np.full(n_in, 15.0)
    depth_out = np.full(n_out, 15.0)
    vin_prev = np.array([0.0, 15.0, -5.0])
    vout_prev = np.array([0.0, 10.0, 4.0])
    qi = _q_rows(cam, uv_in) if n_in else None
    qo = _q_rows(cam, uv_out) if n_out else None
    for _ in range(iters):
        rows, rhs, wts = [], [], []
        dxi = _drag_h(vin_prev, kd)
        dxo = _drag_h(vout_prev, kd)
        if n_in:
            tau = t_in - tb
            for q in qi:
                A = np.zeros((n_in, 10))
                A[:, 0] = q[:, 0]
                A[:, 1] = q[:, 1]
                A[:, 2] = q[:, 0] * tau
                A[:, 3] = q[:, 1] * tau
                A[:, 4] = q[:, 2] * tau
                A[:, 5] = q[:, 2] * 0.5 * tau ** 2
                c = np.column_stack([0.5 * dxi[0] * tau ** 2, 0.5 * dxi[1] * tau ** 2, np.full(n_in, r)])
                b = (q * (cam.C[None, :] - c)).sum(1)
                rows.append(A)
                rhs.append(b)
                wts.append(1.0 / (depth_in * sd_in))
        if n_out:
            tau = t_out - tb - tc
            for q in qo:
                A = np.zeros((n_out, 10))
                A[:, 0] = q[:, 0]
                A[:, 1] = q[:, 1]
                A[:, 2] = q[:, 0] * 0.5 * tc
                A[:, 3] = q[:, 1] * 0.5 * tc
                A[:, 6] = q[:, 0] * (0.5 * tc + tau)
                A[:, 7] = q[:, 1] * (0.5 * tc + tau)
                A[:, 8] = q[:, 2] * tau
                A[:, 9] = q[:, 2] * 0.5 * tau ** 2
                c = np.column_stack([0.5 * dxo[0] * tau ** 2, 0.5 * dxo[1] * tau ** 2, np.full(n_out, r)])
                b = (q * (cam.C[None, :] - c)).sum(1)
                rows.append(A)
                rhs.append(b)
                wts.append(1.0 / (depth_out * sd_out))
        # soft law and acceleration priors
        P = np.zeros((5, 10))
        pb = np.zeros(5)
        pw = np.zeros(5)
        P[0, 8], P[0, 4] = 1.0, surf.e
        pw[0] = 1.0 / max(surf.e_sd * abs(vin_prev[2]), 0.05)
        sk = surf.k_sd * float(np.hypot(*vin_prev[:2])) + 1.0
        P[1, 6], P[1, 2] = 1.0, -surf.k
        P[2, 7], P[2, 3] = 1.0, -surf.k
        pw[1] = pw[2] = 1.0 / sk
        P[3, 5] = 1.0
        pb[3] = -G
        P[4, 9] = 1.0
        pb[4] = -G
        pw[3] = pw[4] = 1.0 / ACC_PRIOR_SD
        A = np.vstack(rows + [P])
        b = np.concatenate(rhs + [pb])
        w = np.concatenate(wts + [pw])
        sol, *_ = np.linalg.lstsq(A * w[:, None], b * w, rcond=None)
        theta = sol
        vin_prev = theta[2:5].copy()
        vout_prev = theta[6:9].copy()
        if n_in:
            tau = t_in - tb
            X = np.column_stack([theta[0] + theta[2] * tau, theta[1] + theta[3] * tau,
                                 r + theta[4] * tau + 0.5 * theta[5] * tau ** 2])
            depth_in = np.maximum(cam.depth(X), 1.0)
        if n_out:
            tau = t_out - tb - tc
            X = np.column_stack([theta[0] + 0.5 * tc * (theta[2] + theta[6]) + theta[6] * tau,
                                 theta[1] + 0.5 * tc * (theta[3] + theta[7]) + theta[7] * tau,
                                 r + theta[8] * tau + 0.5 * theta[9] * tau ** 2])
            depth_out = np.maximum(cam.depth(X), 1.0)
    # the cost in pixels with the real projection
    res = []
    dxi, dxo = _drag_h(theta[2:5], kd), _drag_h(theta[6:9], kd)
    if n_in:
        tau = t_in - tb
        X = np.column_stack([theta[0] + theta[2] * tau + 0.5 * dxi[0] * tau ** 2,
                             theta[1] + theta[3] * tau + 0.5 * dxi[1] * tau ** 2,
                             r + theta[4] * tau + 0.5 * theta[5] * tau ** 2])
        res.append(((cam.project(X) - uv_in) / sd_in[:, None]).ravel())
    if n_out:
        tau = t_out - tb - tc
        X = np.column_stack([theta[0] + 0.5 * tc * (theta[2] + theta[6]) + theta[6] * tau + 0.5 * dxo[0] * tau ** 2,
                             theta[1] + 0.5 * tc * (theta[3] + theta[7]) + theta[7] * tau + 0.5 * dxo[1] * tau ** 2,
                             r + theta[8] * tau + 0.5 * theta[9] * tau ** 2])
        res.append(((cam.project(X) - uv_out) / sd_out[:, None]).ravel())
    rp = np.concatenate(res)
    if not np.all(np.isfinite(rp)):
        return None
    pri = (P @ theta - pb) * pw
    return theta, float((rp ** 2).sum() + (pri ** 2).sum()), float(np.sqrt(np.mean(rp ** 2)))


def start_bounce(cam: Camera, t: np.ndarray, uv: np.ndarray, sd: np.ndarray, lo: float, hi: float, fdt: float,
                 sport: Sport, surf: Surface, arc_s: float = ARC_S) -> Start | None:
    """Scan tb over [lo, hi] (half-frame steps, then tenths round the best); samples (t, uv, sd) on both sides."""
    r = sport.radius_m
    kd = sport.k_drag
    tc = surf.tc_s

    def trial(tb: float):
        sel_in = np.flatnonzero(t < tb)
        sel_out = np.flatnonzero(t > tb + tc)
        ii = sel_in[t[sel_in] >= t[sel_in].max() - arc_s] if len(sel_in) else sel_in
        oo = sel_out[t[sel_out] <= t[sel_out].min() + arc_s] if len(sel_out) else sel_out
        ii = ii[np.abs(t[ii] - tb) <= ARC_REACH_S]
        oo = oo[np.abs(t[oo] - tb) <= ARC_REACH_S]
        # contact-near samples get 3 times their SD; far ones carry the arc's own model error
        ppm = 1.0 / np.maximum(mpp, 1e-6)
        sdi = sd[ii] * np.where(np.abs(t[ii] - tb) < 0.5 * fdt, CONTACT_SD_X, 1.0)
        sdi = np.hypot(sdi, 0.5 * ARC_ACC_ERR * (t[ii] - tb) ** 2 * ppm[ii])
        sdo = sd[oo] * np.where(np.abs(t[oo] - tb - tc) < 0.5 * fdt, CONTACT_SD_X, 1.0)
        sdo = np.hypot(sdo, 0.5 * ARC_ACC_ERR * (t[oo] - tb - tc) ** 2 * ppm[oo])
        out = _bounce_ls(cam, t[ii], uv[ii], sdi, t[oo], uv[oo], sdo, tb, r, tc, kd, surf)
        return out, len(ii), len(oo)

    X = cam.on_plane(uv, r)
    mpp = np.where(np.isfinite(X[:, 0]), cam.depth(np.nan_to_num(X, nan=0.0)) / cam.f, 0.05)
    best = None
    grid = np.arange(lo, hi + 1e-9, 0.5 * fdt)
    if len(grid) == 0:
        grid = np.array([0.5 * (lo + hi)])
    for tb in grid:
        out, ni, no = trial(float(tb))
        if out is not None and (best is None or out[1] < best[1]):
            best = (float(tb), out[1], out, ni, no)
    if best is None:
        return None
    t0 = best[0]
    for tb in t0 + np.arange(-5, 6) * 0.1 * fdt:
        out, ni, no = trial(float(tb))
        if out is not None and out[1] < best[1]:
            best = (float(tb), out[1], out, ni, no)
    tb, cost, (theta, _, rms), ni, no = best
    return Start(bxy=theta[0:2].copy(), tb=tb, vin=theta[2:5].copy(), vout=theta[6:9].copy(), ain=float(theta[5]),
                 aout=float(theta[9]), cost=cost, rms_px=rms, n_in=ni, n_out=no)


def start_flight(s: Start, t: np.ndarray, side: str, sport: Sport, surf: Surface) -> np.ndarray:
    """(n, 3) one side of a bounce's start values carried by the flight equation to times t (exact drag; lift from
    the arc's vertical acceleration)."""
    t = np.asarray(t, float)
    r = sport.radius_m
    if side == "in":
        p0 = np.array([s.bxy[0], s.bxy[1], r])
        v0, a0, t0 = s.vin, s.ain, s.tb
        span = min(float(t.min()) - t0, -1e-3)
    else:
        tc = surf.tc_s
        p0 = np.array([s.bxy[0] + 0.5 * tc * (s.vin[0] + s.vout[0]), s.bxy[1] + 0.5 * tc * (s.vin[1] + s.vout[1]), r])
        v0, a0, t0 = s.vout, s.aout, s.tb + tc
        span = max(float(t.max()) - t0, 1e-3)
    c = lift_from_acc(v0, a0, sport)
    b = fl.integrate(p0[None], v0[None], c[None], np.array([t0]), np.array([span]), sport.k_drag, sport.k_lift)
    return b.pos(np.zeros(len(t), int), t)


def lift_from_acc(v: np.ndarray, a_z: float, sport: Sport) -> np.ndarray:
    """Start lift numbers (c1, 0) from a fitted vertical acceleration."""
    s = float(np.linalg.norm(v))
    if s < 1.0:
        return np.zeros(2)
    drag_z = -sport.k_drag * s * v[2]
    c1 = (a_z + G - drag_z) / (sport.k_lift * s * s)
    return np.array([float(np.clip(c1, -0.4, 0.4)), 0.0])


# ---- the joint model of one delivery -------------------------------------------------------------------------------

@dataclass
class Samples:
    """Ball samples of one side of the pitch: video-clock stamps, the row term (v / H - 1/2), pixels and SDs."""

    stamp: np.ndarray
    row: np.ndarray
    uv: np.ndarray
    sd: np.ndarray
    idx: np.ndarray  # candidate indices

    def __len__(self) -> int:
        return len(self.stamp)

    def take(self, keep: np.ndarray) -> "Samples":
        return Samples(self.stamp[keep], self.row[keep], self.uv[keep], self.sd[keep], self.idx[keep])


@dataclass
class Priors:
    """Soft priors of one setting (video clock): (value, SD) or None."""

    watch_tr: tuple[float, float] | None = None
    sound_tb: tuple[float, float] | None = None
    sound_dist_m: float = 0.0  # the pitch's distance to the lens (the 1/c term)
    release_y: tuple[float, float] = RELEASE_Y
    release_z: tuple[float, float] = RELEASE_Z


@dataclass
class Fixed:
    """Numbers held fixed in the solve (and considered in the covariance)."""

    cam: Camera
    t_ro: float
    kd: float
    kl: float
    tc: float
    r: float
    surf: Surface
    lift_sd: tuple[float, float]  # vertical, lateral
    shift: np.ndarray = field(default_factory=lambda: np.zeros(2))


H_SOLVE = 1.0 / 30.0  # RK4 steps of the delivery solve (a cricket ball's drag is small; checked against 1/240 s: under
# 0.001 mm over 1 s on two development flights, seam and spin)


class DeliveryModel:
    """Residuals of one delivery for N parameter vectors at once (rows of TH)."""

    def __init__(self, s_in: Samples, s_out: Samples, fx: Fixed, pri: Priors):
        self.s_in, self.s_out, self.fx, self.pri = s_in, s_out, fx, pri

    def times(self, s: Samples, t_ro: float | None = None) -> np.ndarray:
        return s.stamp + (self.fx.t_ro if t_ro is None else t_ro) * s.row

    def integrate(self, TH: np.ndarray, kd: float | None = None, tc: float | None = None, t_ro: float | None = None
                  ) -> tuple[fl.Batch, fl.Batch]:
        fx = self.fx
        kd = fx.kd if kd is None else kd
        tc = fx.tc if tc is None else tc
        N = len(TH)
        t_in = self.times(self.s_in, t_ro)
        t_out = self.times(self.s_out, t_ro)
        tb, tr = TH[:, 2], TH[:, 13]
        lo = np.minimum(tr, t_in.min() if len(t_in) else tr) - 0.01
        D_in = np.minimum(lo - tb, -1e-3)
        p0 = np.column_stack([TH[:, 0], TH[:, 1], np.full(N, fx.r)])
        b_in = fl.integrate(p0, TH[:, 3:6], TH[:, 6:8], tb, D_in, kd, fx.kl, H_SOLVE)
        t1 = tb + tc
        hi = (t_out.max() if len(t_out) else t1) + 0.01
        D_out = np.maximum(hi - t1, 1e-3)
        p1 = fl.lift_off(TH[:, 0:2], fx.r, TH[:, 3:6], TH[:, 8:11], tc)
        b_out = fl.integrate(p1, TH[:, 8:11], TH[:, 11:13], t1, D_out, kd, fx.kl, H_SOLVE)
        return b_in, b_out

    def _pix(self, b: fl.Batch, s: Samples, N: int, cam: Camera, t_ro: float | None, shift: np.ndarray
             ) -> np.ndarray:
        n = len(s)
        if not n:
            return np.zeros((N, 0))
        t = self.times(s, t_ro)
        fi = np.repeat(np.arange(N), n)
        X = b.pos(fi, np.tile(t, N))
        uv = cam.project(X).reshape(N, n, 2)
        r = (uv - (s.uv + shift)[None]) / s.sd[None, :, None]
        r = np.where(np.isfinite(r), r, 1.0e3)
        return _huber_rows(r).reshape(N, 2 * n)

    def residuals(self, TH: np.ndarray, cam: Camera | None = None, kd: float | None = None, tc: float | None = None,
                  t_ro: float | None = None, shift: np.ndarray | None = None, prior_shift: np.ndarray | None = None,
                  flights: tuple[fl.Batch, fl.Batch] | None = None) -> np.ndarray:
        """(N, m) scaled residuals. prior_shift: (d_watch, d_sound) added to the watch and sound prior values.
        flights: the integrated flights of TH, when only the camera, the pixel shift or a prior moved."""
        fx, pri = self.fx, self.pri
        cam = fx.cam if cam is None else cam
        shift = fx.shift if shift is None else shift
        TH = np.atleast_2d(TH)
        N = len(TH)
        b_in, b_out = self.integrate(TH, kd, tc, t_ro) if flights is None else flights
        parts = [self._pix(b_in, self.s_in, N, cam, t_ro, shift), self._pix(b_out, self.s_out, N, cam, t_ro, shift)]
        vin, vout = TH[:, 3:6], TH[:, 8:11]
        s = fx.surf
        parts.append(((vout[:, 2] + s.e * vin[:, 2]) / np.maximum(s.e_sd * np.abs(vin[:, 2]), 0.05))[:, None])
        sk = s.k_sd * np.hypot(vin[:, 0], vin[:, 1]) + 1.0
        parts.append((vout[:, :2] - s.k * vin[:, :2]) / sk[:, None])
        parts.append(TH[:, [6, 11]] / fx.lift_sd[0])
        parts.append(TH[:, [7, 12]] / fx.lift_sd[1])
        tr = TH[:, 13]
        Xr = b_in.pos(np.arange(N), tr)
        parts.append(((Xr[:, 1] - pri.release_y[0]) / pri.release_y[1])[:, None])
        parts.append(((Xr[:, 2] - pri.release_z[0]) / pri.release_z[1])[:, None])
        if len(self.s_in):
            first = float(self.times(self.s_in, t_ro).min())
            parts.append((np.maximum(tr - first, 0.0) / FIRST_SAMPLE_SD_S)[:, None])
        ps = np.zeros(2) if prior_shift is None else prior_shift
        if pri.watch_tr is not None:
            parts.append(((tr - (pri.watch_tr[0] + ps[0])) / pri.watch_tr[1])[:, None])
        if pri.sound_tb is not None:
            parts.append(((TH[:, 2] - (pri.sound_tb[0] + ps[1])) / pri.sound_tb[1])[:, None])
        return np.concatenate(parts, axis=1)

    def jacobian(self, th: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(r at th, J) by central differences, all 2 x 14 + 1 copies integrated together."""
        TH = np.vstack([th, th + np.diag(EPS), th - np.diag(EPS)])
        R = self.residuals(TH)
        J = (R[1:NP + 1] - R[NP + 1:]).T / (2 * EPS[None, :])
        return R[0], J

    def release_speed(self, TH: np.ndarray, kd: float | None = None) -> np.ndarray:
        TH = np.atleast_2d(TH)
        b_in, _ = self.integrate(TH, kd)
        v = b_in.vel(np.arange(len(TH)), TH[:, 13])
        return np.linalg.norm(v, axis=1)

    def point(self, th: np.ndarray, t: np.ndarray, side: str = "in") -> np.ndarray:
        b_in, b_out = self.integrate(np.atleast_2d(th))
        b = b_in if side == "in" else b_out
        t = np.atleast_1d(np.asarray(t, float))
        return b.pos(np.zeros(len(t), int), t)


def lm(model: DeliveryModel, th: np.ndarray, steps: int = MAX_STEPS) -> tuple[np.ndarray, float, int, bool]:
    """Levenberg-Marquardt with Marquardt's diagonal scaling and a cap on each step: (theta, cost, steps, ok)."""
    r, J = model.jacobian(th)
    cost = float(r @ r)
    if not np.isfinite(cost):
        return th, cost, 0, False
    lam = 1e-3
    small = 0
    for it in range(steps):
        A = J.T @ J
        g = J.T @ r
        D = np.maximum(np.diag(A), 1e-9)
        moved = False
        while lam < 1e8:
            try:
                dx = -np.linalg.solve(A + lam * np.diag(D), g)
            except np.linalg.LinAlgError:
                lam *= 10
                continue
            scale = np.max(np.abs(dx) / STEP_MAX)
            if scale > 1.0:
                dx = dx / scale
            th2 = th + dx
            r2 = model.residuals(th2)[0]
            c2 = float(r2 @ r2)
            if np.isfinite(c2) and c2 < cost:
                gain = cost - c2
                th, cost = th2, c2
                lam = max(lam / 3.0, 1e-7)
                moved = True
                small = small + 1 if gain < REL_TOL * max(cost, 1.0) else 0
                break
            lam *= 4.0
        if not moved:
            return th, cost, it, True
        if small >= 2:
            return th, cost, it + 1, True
        r, J = model.jacobian(th)
    return th, cost, steps, True


@dataclass
class Solved:
    th: np.ndarray
    cost: float
    steps: int
    converged: bool
    P: np.ndarray  # fit part (14 x 14)
    P_total: np.ndarray
    P_track: np.ndarray  # without the camera block
    speed_mps: float
    speed_var_total: float
    speed_at_pitch_mps: float
    n_in: int
    n_out: int
    dropped: int
    rms_sd: float
    S: np.ndarray = field(default_factory=lambda: np.zeros((NP, 15)))  # d theta / d considered
    Sc: np.ndarray = field(default_factory=lambda: np.zeros((15, 15)))
    t_in: np.ndarray = field(default_factory=lambda: np.zeros(0))  # kept samples' video-clock times
    t_out: np.ndarray = field(default_factory=lambda: np.zeros(0))
    flags: list[str] = field(default_factory=list)

    def var(self, g: np.ndarray, d: np.ndarray | None = None) -> float:
        """Variance of a quantity with gradient g in theta and d in the considered numbers (fit and considered)."""
        dc = g @ self.S + (np.zeros(15) if d is None else d)
        return float(g @ self.P @ g + dc @ self.Sc @ dc)


def considered_jac(model: DeliveryModel, th: np.ndarray, sound_dist: float) -> tuple[np.ndarray, np.ndarray]:
    """(Jc (m, 15), d speed / d considered (15,)) at th: the camera 7, the pixel shift 2, kD, tc, d_clip, T_ro, 1/c and
    the watch tie, each moved by a small step (the solve's numbers held). Order as uncert.CONSIDERED."""
    fx = model.fx
    cols, dsp = [], np.zeros(15)
    fl0 = model.integrate(np.atleast_2d(th))
    R = lambda **kw: model.residuals(th, **kw)[0]  # noqa: E731
    Rf = lambda **kw: model.residuals(th, flights=fl0, **kw)[0]  # noqa: E731
    eps_cam = np.r_[[1e-5] * 3, [1e-4] * 3, [1e-5]]
    for k in range(7):
        d = np.zeros(7)
        d[k] = eps_cam[k]
        cols.append((Rf(cam=fx.cam.perturbed(d)) - Rf(cam=fx.cam.perturbed(-d))) / (2 * eps_cam[k]))
    for k in range(2):
        d = np.zeros(2)
        d[k] = 0.01
        cols.append((Rf(shift=fx.shift + d) - Rf(shift=fx.shift - d)) / 0.02)
    e = fx.kd * 0.01
    cols.append((R(kd=fx.kd + e) - R(kd=fx.kd - e)) / (2 * e))
    dsp[9] = float((model.release_speed(th, kd=fx.kd + e) - model.release_speed(th, kd=fx.kd - e))[0] / (2 * e))
    e = 1e-4
    cols.append((R(tc=fx.tc + e) - R(tc=fx.tc - e)) / (2 * e))
    # d_clip: both priors are (audio instant - d_clip), so they move by -d
    cols.append((Rf(prior_shift=np.array([-e, -e])) - Rf(prior_shift=np.array([e, e]))) / (2 * e))
    cols.append((R(t_ro=fx.t_ro + e) - R(t_ro=fx.t_ro - e)) / (2 * e))
    e6 = 1e-6  # 1/c: the sound prior moves by -dist x d(1/c)
    cols.append((Rf(prior_shift=np.array([0.0, -sound_dist * e6])) - Rf(prior_shift=np.array([0.0, sound_dist * e6])))
                / (2 * e6))
    cols.append((Rf(prior_shift=np.array([e, 0.0])) - Rf(prior_shift=np.array([-e, 0.0]))) / (2 * e))
    return np.column_stack(cols), dsp


def solve(model: DeliveryModel, th0: np.ndarray, sigma_c: np.ndarray) -> Solved:
    """The LM solve, one pass dropping samples over 4 SDs, and the covariance (fit and considered)."""
    from . import uncert as uc

    th, cost, steps, ok = lm(model, th0)
    flags: list[str] = []
    dropped = 0
    for _ in range(1):
        r = model.residuals(th)[0]
        n_in, n_out = len(model.s_in), len(model.s_out)
        ri = r[:2 * n_in].reshape(-1, 2) if n_in else np.zeros((0, 2))
        ro = r[2 * n_in:2 * (n_in + n_out)].reshape(-1, 2) if n_out else np.zeros((0, 2))
        ki = np.hypot(*ri.T) <= DROP_SD if n_in else np.zeros(0, bool)
        ko = np.hypot(*ro.T) <= DROP_SD if n_out else np.zeros(0, bool)
        nd = int((~ki).sum() + (~ko).sum())
        if nd and ki.sum() >= 3:
            dropped += nd
            model.s_in = model.s_in.take(ki)
            model.s_out = model.s_out.take(ko)
            th, cost, s2, ok = lm(model, th)
            steps += s2
    r, J = model.jacobian(th)
    A = J.T @ J
    try:
        P = np.linalg.inv(A + 1e-12 * np.eye(NP))
    except np.linalg.LinAlgError:
        P = np.linalg.pinv(A)
        flags.append("singular_fit")
    Jc, dsp_direct = considered_jac(model, th, model.pri.sound_dist_m)
    Pt, Ptr = uc.total(P, J, Jc, sigma_c)
    # the release speed: its gradient in theta, then the fit and considered parts
    TH = np.vstack([th + np.diag(EPS), th - np.diag(EPS)])
    sp = model.release_speed(TH)
    gs = (sp[:NP] - sp[NP:]) / (2 * EPS)
    S = -P @ (J.T @ Jc)
    dsc = gs @ S + dsp_direct
    var = float(gs @ P @ gs + dsc @ sigma_c @ dsc)
    speed = float(model.release_speed(th)[0])
    n_in, n_out = len(model.s_in), len(model.s_out)
    rp = r[:2 * (n_in + n_out)]
    rms = float(np.sqrt(np.mean(rp ** 2))) if rp.size else float("nan")
    if not ok or not np.isfinite(cost):
        flags.append("solve_failed")
    return Solved(th=th, cost=cost, steps=steps, converged=ok, P=P, P_total=Pt, P_track=Ptr, speed_mps=speed,
                  speed_var_total=var, speed_at_pitch_mps=float(np.linalg.norm(th[3:6])), n_in=n_in, n_out=n_out,
                  dropped=dropped, rms_sd=rms, S=S, Sc=sigma_c, t_in=model.times(model.s_in),
                  t_out=model.times(model.s_out), flags=flags)


def start_theta(st: Start, tr: float) -> np.ndarray:
    th = np.zeros(NP)
    th[0:2] = st.bxy
    th[2] = st.tb
    th[3:6] = st.vin
    th[8:11] = st.vout
    th[13] = tr
    return th


def method_of(t_in: np.ndarray, t_out: np.ndarray, tb: float, sound: bool) -> str:
    """cusp: samples on both sides within SIDE_S of tb; one_side(+sound); sound+arc or arc when neither side."""
    a = bool(len(t_in) and np.min(np.abs(t_in - tb)) <= SIDE_S)
    b = bool(len(t_out) and np.min(np.abs(t_out - tb)) <= SIDE_S)
    if a and b:
        return "cusp"
    if a or b:
        return "one_side+sound" if sound else "one_side"
    return "sound+arc" if sound else "arc"
