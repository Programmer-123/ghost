"""Start values, the joint solve per rally, and how each bounce was placed (SPEC 4.5, 4.6). Owner: aryan.

1. Start values at each bounce junction: bounce's linear trick, written again (bounce is not imported). For a trial
   touch-down instant tb, two short arcs leave the anchor (bx, by, r) with an unknown velocity and one unknown
   vertical acceleration each; the outgoing one starts tc later from the lift-off point. Multiplied by its depth,
   each pixel residual is linear in (bx, by, velocities, accelerations), solved by re-weighted least squares with
   the soft bounce law and a weak prior on each vertical acceleration as extra linear rows (so one unseen side is
   filled by the law). tb is scanned in half-frame steps across the junction, then in tenths of a frame.
3. Joint solve: Levenberg-Marquardt over every bounce, hit and floating flight of the rally with every residual of
   SPEC 4.5: pixels (Huber, corner at 2.5 SDs), joins, the bounce law, lift priors, hit height, sound and watch
   priors. The Jacobian is by central differences, batched: a parameter touches only its own flights, so only those
   are integrated again. Stop at 30 steps.
4. Samples over 4 SDs are dropped and the rally solved once more; each bounce's pixel SDs are scaled by the larger of
   1 and its robust residual scale.
5. The method of each bounce from what the picture gave (cusp, one_side(+sound), sound+arc, arc).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from . import court as ct
from . import flight as fl
from .camera import Camera
from .sport import Sport, Surface

G = 9.81
ACC_PRIOR_SD = 4.0  # m/s2: the start values' prior on each arc's vertical acceleration about -g (ASSUMED)
ARC_S = 0.12  # each start arc uses this long of samples next to the junction ...
ARC_REACH_S = 0.45  # ... at most this far from the trial touch-down
ARC_ACC_ERR = 3.0  # m/s2: an arc's model error (drag and lift not constant), as an extra SD growing with time
HUBER = 2.5
JOIN_SD_M = 0.02  # ASSUMED
HIT_H_MEAN, HIT_H_SD, HIT_H_FLOOR = 1.2, 1.0, 0.1  # ASSUMED
LIFT_SD = 0.2
MAX_STEPS = 30
LM_REL_TOL = 1e-3  # converged after two steps in a row that lower the cost by less than this share ...
REPORT_TOL = {"xy": 1e-3, "t": 1e-4}  # ... or that move no touch-down by more than 1 mm and 0.1 ms (what rows report)
TRUST_SCALE = (0.125, 16.0)  # the trust limits' multiplier range
LM_LAMBDA_MIN = 1e-4
STEP_LIMITS = {"xy": 0.3, "t": 0.02, "v": 3.0, "c": 0.1}  # the most one LM step may move each kind of number
STAGE_A_ROUNDS = ((0.35, 5), (0.7, 5), (None, 8))  # stage A: (reach from each flight's anchor in s, LM steps)
DROP_SD = 4.0
SIDE_S = 0.05  # a side is seen when it has a sample within this of tb (ASSUMED)
SPAN_MARGIN_S = 0.12
FIRST_HIT_SD_S = 0.10  # the rally's first hit: a weak prior at its first sample (ASSUMED)
SD_MIN_PX = 0.3
STAGE2 = 10 ** 7
BAD_RESID = 1.0e3  # a residual that cannot be computed (a point behind the lens) counts as this many SDs
FLIGHT_AZ = (-G - 4.0, -G - 2.0, -G, -G + 2.0)  # the one-flight test's vertical accelerations
CONTACT_SD_X = 3.0  # samples within half a seen frame of the contact: 3 times their SD


# ---- the linear trick --------------------------------------------------------------------------------------------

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


def arc_point(s: Start, t: np.ndarray, side: str, sport: Sport, surf: Surface) -> np.ndarray:
    """(n, 3) the start arc of one side of a bounce at times t (for junction tests and hit places)."""
    t = np.asarray(t, float)
    r = sport.radius_m
    if side == "in":
        tau = t - s.tb
        d = _drag_h(s.vin, sport.k_drag)
        return np.column_stack([s.bxy[0] + s.vin[0] * tau + 0.5 * d[0] * tau ** 2,
                                s.bxy[1] + s.vin[1] * tau + 0.5 * d[1] * tau ** 2,
                                r + s.vin[2] * tau + 0.5 * s.ain * tau ** 2])
    tc = surf.tc_s
    tau = t - s.tb - tc
    d = _drag_h(s.vout, sport.k_drag)
    return np.column_stack([s.bxy[0] + 0.5 * tc * (s.vin[0] + s.vout[0]) + s.vout[0] * tau + 0.5 * d[0] * tau ** 2,
                            s.bxy[1] + 0.5 * tc * (s.vin[1] + s.vout[1]) + s.vout[1] * tau + 0.5 * d[1] * tau ** 2,
                            r + s.vout[2] * tau + 0.5 * s.aout * tau ** 2])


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


def start_from_point(cam: Camera, t: np.ndarray, uv: np.ndarray, sd: np.ndarray, X0: np.ndarray, t0: float,
                     kd: float) -> tuple[np.ndarray, float] | None:
    """A flight leaving the known point X0 at t0: (velocity, vertical acceleration) by the same linear trick."""
    if len(t) < 2:
        return None
    tau = t - t0
    qu, qv = _q_rows(cam, uv)
    depth = np.full(len(t), 15.0)
    v_prev = np.array([0.0, 15.0, 0.0])
    sol = None
    for _ in range(3):
        dh = _drag_h(v_prev, kd)
        rows, rhs, wts = [], [], []
        for q in (qu, qv):
            A = np.column_stack([q[:, 0] * tau, q[:, 1] * tau, q[:, 2] * tau, q[:, 2] * 0.5 * tau ** 2])
            c = X0[None, :] + np.column_stack([0.5 * dh[0] * tau ** 2, 0.5 * dh[1] * tau ** 2, np.zeros(len(t))])
            rows.append(A)
            rhs.append((q * (cam.C[None, :] - c)).sum(1))
            wts.append(1.0 / (depth * sd))
        rows.append(np.array([[0.0, 0.0, 0.0, 1.0]]))
        rhs.append(np.array([-G]))
        wts.append(np.array([1.0 / ACC_PRIOR_SD]))
        A = np.vstack(rows)
        b = np.concatenate(rhs)
        w = np.concatenate(wts)
        sol, *_ = np.linalg.lstsq(A * w[:, None], b * w, rcond=None)
        v_prev = sol[:3]
        X = X0 + np.outer(tau, sol[:3])
        X[:, 2] += 0.5 * sol[3] * tau ** 2
        depth = np.maximum(cam.depth(X), 1.0)
    return sol[:3], float(sol[3])


def flight_ls(cam: Camera, t: np.ndarray, uv: np.ndarray, sd: np.ndarray, t0: float, kd: float, iters: int = 3
              ) -> tuple[np.ndarray, float] | None:
    """One flight through every sample (the one-flight test): theta = (p3, v3, a_z) at t0, and the RMS in SDs.

    Monocular flight has one absolute scale, gravity, so the vertical acceleration is held on a small grid (lift
    from spin moves it by a few m/s^2) rather than solved: a free one lets the line through the lens fit exactly."""
    if len(t) < 4:
        return None
    tau = t - t0
    qu, qv = _q_rows(cam, uv)
    best = None
    for az in FLIGHT_AZ:
        depth = np.full(len(t), 15.0)
        v_prev = np.array([0.0, 15.0, 0.0])
        sol = np.zeros(7)
        for _ in range(iters):
            dh = _drag_h(v_prev, kd)
            rows, rhs, wts = [], [], []
            for q in (qu, qv):
                A = np.column_stack([q[:, 0], q[:, 1], q[:, 2], q[:, 0] * tau, q[:, 1] * tau, q[:, 2] * tau])
                c = np.column_stack([0.5 * dh[0] * tau ** 2, 0.5 * dh[1] * tau ** 2, 0.5 * az * tau ** 2])
                rows.append(A)
                rhs.append((q * (cam.C[None, :] - c)).sum(1))
                wts.append(1.0 / (depth * sd))
            A = np.vstack(rows)
            b = np.concatenate(rhs)
            w = np.concatenate(wts)
            x, *_ = np.linalg.lstsq(A * w[:, None], b * w, rcond=None)
            sol = np.r_[x, az]
            v_prev = sol[3:6]
            depth = np.maximum(cam.depth(_flight_ls_pos(sol, tau, dh)), 1.0)
        X = _flight_ls_pos(sol, tau, _drag_h(sol[3:6], kd))
        r = (cam.project(X) - uv) / sd[:, None]
        r[~np.isfinite(r) | (cam.depth(X) <= 0.5)[:, None]] = BAD_RESID
        rms = float(np.sqrt(np.mean(r ** 2)))
        if best is None or rms < best[1]:
            best = (sol, rms)
    return best


def _flight_ls_pos(sol: np.ndarray, tau: np.ndarray, dh: np.ndarray) -> np.ndarray:
    return np.column_stack([sol[0] + sol[3] * tau + 0.5 * dh[0] * tau ** 2,
                            sol[1] + sol[4] * tau + 0.5 * dh[1] * tau ** 2,
                            sol[2] + sol[5] * tau + 0.5 * sol[6] * tau ** 2])


def lift_from_acc(v: np.ndarray, a_z: float, sport: Sport) -> np.ndarray:
    """Start lift numbers (c1, 0) from a fitted vertical acceleration."""
    s = float(np.linalg.norm(v))
    if s < 1.0:
        return np.zeros(2)
    drag_z = -sport.k_drag * s * v[2]
    c1 = (a_z + G - drag_z) / (sport.k_lift * s * s)
    return np.array([float(np.clip(c1, -0.4, 0.4)), 0.0])


# ---- the joint model ---------------------------------------------------------------------------------------------

@dataclass
class Event:
    kind: str  # "hit" or "bounce"
    t: float  # start value, audio clock
    start: Start | None = None  # bounces
    inserted: bool = False  # a bounce the picture's junctions did not show (placed by sound or by the flight)
    onset: tuple[float, float] | None = None  # (time, SD) of a matched sound, audio clock
    watch: tuple[float, float] | None = None  # (time, SD) of a watch contact, phone clock
    flags: list[str] = field(default_factory=list)
    info: dict[str, Any] = field(default_factory=dict)


@dataclass
class Flight:
    kind: str  # "in", "out" or "float"
    ev: int  # the bounce it is anchored to, or the hit a floating flight starts at
    t_far: float  # the far end of its span (fixed)
    src: int = -1  # floating: the flight whose position at the hit starts it


@dataclass
class Overrides:
    """Considered numbers for one evaluation (base values unless perturbed)."""

    kd: float
    tc: float
    cam: int = 0
    shift: tuple[float, float] = (0.0, 0.0)
    d_clip: float = 0.0
    t_ro: float = 0.0
    invc: float = 1 / 343.0
    watch_dt: float = 0.0


class RallyModel:
    """One rally's events, flights, samples and residuals."""

    def __init__(self, events: list[Event], t_stamp: np.ndarray, uv: np.ndarray, sd: np.ndarray, H: int,
                 cams: list[Camera], sport: Sport, surf: Surface, clock: dict[str, float], mic: np.ndarray,
                 fdt: float, t_last: float):
        self.events = events
        self.sport, self.surf = sport, surf
        self.r = sport.radius_m
        self.cams = cams
        self.H = H
        self.fdt = fdt
        self.clock = clock
        self.mic = mic
        self.stamp, self.uv_all, self.sd0_all = t_stamp, uv, sd
        self.t_last = t_last
        self._layout()
        self.active = np.ones(len(t_stamp), bool)
        self.stage_a = False  # flights only: joins and hit rows count zero
        self.first_t = events[0].t if events and events[0].kind == "hit" else None
        self.sd_scale = np.ones(len(t_stamp))
        self._assign()

    # -- layout ---------------------------------------------------------------------------------------------------
    def _layout(self) -> None:
        ev = self.events
        off, n = [], 0
        for e in ev:
            off.append(n)
            n += 13 if e.kind == "bounce" else 1
        self.off = off
        flights: list[Flight] = []
        self.before: dict[int, int] = {}  # hit index -> the flight that arrives at it
        self.after: dict[int, int] = {}  # hit index -> the flight that leaves it
        for i, e in enumerate(ev):
            nxt = ev[i + 1] if i + 1 < len(ev) else None
            far_t = (nxt.t if nxt is not None else self.t_last) + SPAN_MARGIN_S
            if e.kind == "bounce":
                prev = ev[i - 1] if i > 0 else None
                near_t = (prev.t if prev is not None else e.t - 1.0) - SPAN_MARGIN_S
                flights.append(Flight("in", i, near_t))
                if i > 0:
                    self.after[i - 1] = len(flights) - 1
                flights.append(Flight("out", i, far_t))
                if nxt is not None:
                    self.before[i + 1] = len(flights) - 1
            elif nxt is None or nxt.kind == "hit":
                flights.append(Flight("float", i, far_t, self.before.get(i, -1)))
                self.after[i] = len(flights) - 1
                if nxt is not None:
                    self.before[i + 1] = len(flights) - 1
        self.flights = flights
        self.float_off: dict[int, int] = {}
        for k, f in enumerate(flights):
            if f.kind == "float":
                self.float_off[k] = n
                n += 5
        self.n_par = n
        deps = []
        for k, f in enumerate(flights):
            if f.kind == "in":
                o = off[f.ev]
                deps.append({o, o + 1, o + 2, o + 3, o + 4, o + 5, o + 9, o + 10})
            elif f.kind == "out":
                o = off[f.ev]
                deps.append({o, o + 1, o + 2, o + 3, o + 4, o + 6, o + 7, o + 8, o + 11, o + 12})
            else:
                of = self.float_off[k]
                d = {off[f.ev], of, of + 1, of + 2, of + 3, of + 4}
                if f.src >= 0:
                    d |= deps[f.src]
                deps.append(d)
        self.deps = deps
        self.affects = [[k for k in range(len(flights)) if j in deps[k]] for j in range(n)]

    def update_spans(self, th: np.ndarray) -> None:
        """Each flight's far end from the current event times (hits move during the solve)."""
        times = self.event_times(th)
        n = len(self.events)
        for f in self.flights:
            i = f.ev
            if f.kind == "in":
                f.t_far = (times[i - 1] if i > 0 else times[i] - 1.0) - SPAN_MARGIN_S
            else:
                f.t_far = (times[i + 1] if i + 1 < n else self.t_last) + SPAN_MARGIN_S

    def theta0(self) -> np.ndarray:
        th = np.zeros(self.n_par)
        for i, e in enumerate(self.events):
            o = self.off[i]
            if e.kind == "bounce":
                s = e.start
                th[o:o + 2] = s.bxy
                th[o + 2] = s.tb
                th[o + 3:o + 6] = s.vin
                th[o + 6:o + 9] = s.vout
                th[o + 9:o + 11] = lift_from_acc(s.vin, s.ain, self.sport)
                th[o + 11:o + 13] = lift_from_acc(s.vout, s.aout, self.sport)
            else:
                th[o] = e.t
        for k, of in self.float_off.items():
            v = self.events[self.flights[k].ev].info.get("v_float")
            th[of:of + 3] = v if v is not None else np.array([0.0, 15.0, 2.0])
        return th

    def event_times(self, th: np.ndarray) -> list[float]:
        return [float(th[self.off[i] + 2]) if e.kind == "bounce" else float(th[self.off[i]])
                for i, e in enumerate(self.events)]

    def _assign(self, th: np.ndarray | None = None) -> None:
        """Each sample to its flight by the event times; contact-near samples get 3 times their SD."""
        times = [e.t if e.kind == "hit" else e.start.tb for e in self.events] if th is None else self.event_times(th)
        t = self.sample_t(Overrides(kd=0.0, tc=0.0, d_clip=self.clock["d_clip"], t_ro=self.clock["t_ro"]))
        tc = self.surf.tc_s
        fl_of = np.full(len(t), -1)
        boost = np.ones(len(t))
        for k, f in enumerate(self.flights):
            te = times[f.ev]
            if f.kind == "in":
                lo = times[f.ev - 1] if f.ev > 0 else -np.inf
                sel = (t > lo) & (t <= te + 0.5 * tc)
                boost[sel & (np.abs(t - te) < 0.5 * self.fdt)] = CONTACT_SD_X
            elif f.kind == "out":
                hi = times[f.ev + 1] if f.ev + 1 < len(times) else np.inf
                sel = (t > te + 0.5 * tc) & (t <= hi)
                boost[sel & (np.abs(t - te - tc) < 0.5 * self.fdt)] = CONTACT_SD_X
            else:
                hi = times[f.ev + 1] if f.ev + 1 < len(times) else np.inf
                sel = (t > te) & (t <= hi)
            fl_of[sel & (fl_of < 0)] = k
        self.fl_of = fl_of
        self.boost = boost
        self.use = self.active & (fl_of >= 0)

    def sample_t(self, ov: Overrides) -> np.ndarray:
        return self.stamp + ov.d_clip + ov.t_ro * (self.uv_all[:, 1] / self.H - 0.5)

    # -- batched evaluation ---------------------------------------------------------------------------------------
    def _integrate(self, Th: np.ndarray, need: list[list[int]], ovs: list[Overrides]):
        """Integrate, for each evaluation m, the flights need[m]; others come from evaluation 0."""
        M = len(Th)
        nF = len(self.flights)
        slot = np.full((M, nF), -1)
        stage = np.zeros(nF, int)
        for k, f in enumerate(self.flights):
            stage[k] = 1 if f.kind == "float" else 0
        specs = {0: [], 1: []}
        for m in range(M):
            for k in need[m]:
                specs[stage[k]].append((m, k))
        out: dict[int, Any] = {}
        r = self.r
        for st in (0, 1):
            items = specs[st]
            if not items:
                continue
            ms = np.array([a for a, _ in items])
            ks = np.array([b for _, b in items])
            p0 = np.zeros((len(items), 3))
            v0 = np.zeros((len(items), 3))
            c = np.zeros((len(items), 2))
            t0 = np.zeros(len(items))
            D = np.zeros(len(items))
            kd = np.array([ovs[m].kd for m in ms])
            for q, (m, k) in enumerate(items):
                f = self.flights[k]
                th = Th[m]
                if f.kind == "in":
                    o = self.off[f.ev]
                    p0[q] = [th[o], th[o + 1], r]
                    v0[q] = th[o + 3:o + 6]
                    c[q] = th[o + 9:o + 11]
                    t0[q] = th[o + 2]
                elif f.kind == "out":
                    o = self.off[f.ev]
                    tc = ovs[m].tc
                    vin, vout = th[o + 3:o + 6], th[o + 6:o + 9]
                    p0[q] = [th[o] + 0.5 * tc * (vin[0] + vout[0]), th[o + 1] + 0.5 * tc * (vin[1] + vout[1]), r]
                    v0[q] = vout
                    c[q] = th[o + 11:o + 13]
                    t0[q] = th[o + 2] + tc
                else:
                    of = self.float_off[k]
                    th_h = th[self.off[f.ev]]
                    if f.src >= 0:
                        p0[q] = self._pos(out, slot, np.array([m]), np.array([f.src]), np.array([th_h]))[0]
                    else:
                        p0[q] = [0.0, 0.0, 1.0]
                    v0[q] = th[of:of + 3]
                    c[q] = th[of + 3:of + 5]
                    t0[q] = th_h
                D[q] = f.t_far - t0[q]
            D = np.where(np.abs(D) < 1e-3, np.sign(D + 1e-12) * 1e-3, D)
            b = fl.integrate(p0, v0, c, t0, D, kd, self.sport.k_lift)
            out[st] = b
            slot[ms, ks] = np.arange(len(items)) + (0 if st == 0 else STAGE2)
            for k in range(nF):  # flights not needed in evaluation m come from evaluation 0
                if stage[k] == st:
                    miss = slot[:, k] < 0
                    slot[miss, k] = slot[0, k]
        for k in range(nF):
            miss = slot[:, k] < 0
            slot[miss, k] = slot[0, k]
        return out, slot

    @staticmethod
    def _pos(out, slot, ms: np.ndarray, ks: np.ndarray, t: np.ndarray, vel: bool = False) -> np.ndarray:
        s = slot[ms, ks]
        res = np.full((len(s), 3), np.nan)
        for st, base in ((0, 0), (1, STAGE2)):
            sel = s >= STAGE2 if st else s < STAGE2
            if st in out and sel.any():
                b = out[st]
                res[sel] = b.vel(s[sel] - base, t[sel]) if vel else b.pos(s[sel] - base, t[sel])
        return res

    def residuals(self, Th: np.ndarray, need: list[list[int]], ovs: list[Overrides], robust: bool = False
                  ) -> np.ndarray:
        """(M, R) weighted residuals for M parameter vectors (robust: pixels through the Huber transform)."""
        out, slot = self._integrate(Th, need, ovs)
        return self._residuals_from(Th, out, slot, ovs, robust, True)

    def _residuals_from(self, Th: np.ndarray, out: Any, slot: np.ndarray, ovs: list[Overrides],
                        robust: bool, pixels: bool) -> np.ndarray:
        M = len(Th)
        blocks = []
        # pixels
        idx = np.flatnonzero(self.use)
        S = len(idx)
        if S and pixels:
            ks = self.fl_of[idx]
            sd = (self.sd0_all[idx] * self.sd_scale[idx] * self.boost[idx])
            uv = self.uv_all[idx]
            pix = np.empty((M, 2 * S))
            cams_m = np.array([ov.cam for ov in ovs])
            t_all = np.stack([self.sample_t(ov)[idx] for ov in ovs])  # (M, S)
            X = self._pos(out, slot, np.repeat(np.arange(M), S), np.tile(ks, M), t_all.ravel()).reshape(M, S, 3)
            for ci in np.unique(cams_m):
                mm = np.flatnonzero(cams_m == ci)
                P = self.cams[ci].project(X[mm].reshape(-1, 3)).reshape(len(mm), S, 2)
                sh = np.array([ovs[m].shift for m in mm])[:, None, :]
                res = (P + sh - uv[None]) / sd[None, :, None]
                pix[mm] = res.reshape(len(mm), 2 * S)
            if robust:
                pix = _huber_rows(pix.reshape(M, S, 2)).reshape(M, 2 * S)
            blocks.append(pix)
        # joins, hit height, sound and watch on hits
        ev = self.events
        for i, e in enumerate(ev):
            if e.kind != "hit":
                continue
            o = self.off[i]
            th_h = Th[:, o]
            b, a = self.before.get(i, -1), self.after.get(i, -1)
            ms = np.arange(M)
            Xb = self._pos(out, slot, ms, np.full(M, b), th_h) if b >= 0 else None
            Xa = self._pos(out, slot, ms, np.full(M, a), th_h) if a >= 0 else None
            hit_rows = []
            if Xb is not None and Xa is not None and self.flights[a].kind != "float":
                hit_rows.append((Xb - Xa) / JOIN_SD_M)
            Xh = Xb if Xb is not None else Xa
            if Xh is None:
                continue
            z = Xh[:, 2]
            hit_rows.append(((z - HIT_H_MEAN) / HIT_H_SD)[:, None])
            hit_rows.append((np.maximum(HIT_H_FLOOR - z, 0.0) / 0.01)[:, None])
            if i == 0 and self.first_t is not None:
                hit_rows.append(((th_h - self.first_t) / FIRST_HIT_SD_S)[:, None])
            if e.onset is not None:
                invc = np.array([ov.invc for ov in ovs])
                dist = np.linalg.norm(Xh - self.mic[None, :], axis=1)
                hit_rows.append(((th_h + dist * invc - e.onset[0]) / e.onset[1])[:, None])
            if e.watch is not None:
                wdt = np.array([ov.watch_dt for ov in ovs])
                hit_rows.append(((th_h - (e.watch[0] + wdt)) / e.watch[1])[:, None])
            for hr in hit_rows:
                blocks.append(hr * 0.0 if self.stage_a else hr)
        # bounces: law, sound
        for i, e in enumerate(ev):
            if e.kind != "bounce":
                continue
            o = self.off[i]
            vin, vout = Th[:, o + 3:o + 6], Th[:, o + 6:o + 9]
            s = self.surf
            sz = np.maximum(s.e_sd * np.abs(vin[:, 2]), 0.05)
            blocks.append(((vout[:, 2] + s.e * vin[:, 2]) / sz)[:, None])
            sh = s.k_sd * np.hypot(vin[:, 0], vin[:, 1]) + 1.0
            blocks.append((vout[:, :2] - s.k * vin[:, :2]) / sh[:, None])
            if e.onset is not None:
                invc = np.array([ov.invc for ov in ovs])
                B = np.column_stack([Th[:, o], Th[:, o + 1], np.full(M, self.r)])
                dist = np.linalg.norm(B - self.mic[None, :], axis=1)
                blocks.append(((Th[:, o + 2] + dist * invc - e.onset[0]) / e.onset[1])[:, None])
        # lift priors
        lif = []
        for i, e in enumerate(ev):
            if e.kind == "bounce":
                o = self.off[i]
                lif.append(Th[:, o + 9:o + 13])
        for k, of in self.float_off.items():
            lif.append(Th[:, of + 3:of + 5])
        if lif:
            blocks.append(np.hstack(lif) / LIFT_SD)
        out_r = np.hstack(blocks)
        return np.where(np.isfinite(out_r), out_r, BAD_RESID)

    def pixel_residuals(self, th: np.ndarray, ov: Overrides) -> np.ndarray:
        """(S, 2) unweighted pixel residuals in SDs for all used samples (NaN for unused)."""
        r = self.residuals(th[None], [list(range(len(self.flights)))], [ov])[0]
        idx = np.flatnonzero(self.use)
        out = np.full((len(self.use), 2), np.nan)
        out[idx] = r[:2 * len(idx)].reshape(-1, 2)
        return out

    # -- the solve --------------------------------------------------------------------------------------------------

    def _limits(self) -> np.ndarray:
        L = STEP_LIMITS
        lim = np.full(self.n_par, L["v"])
        for i, e in enumerate(self.events):
            o = self.off[i]
            if e.kind == "bounce":
                lim[o:o + 2] = L["xy"]
                lim[o + 2] = L["t"]
                lim[o + 3:o + 9] = L["v"]
                lim[o + 9:o + 13] = L["c"]
            else:
                lim[o] = L["t"]
        for of in self.float_off.values():
            lim[of:of + 3] = L["v"]
            lim[of + 3:of + 5] = L["c"]
        return lim

    def _steps(self) -> np.ndarray:
        h = np.full(self.n_par, 1e-4)
        for i, e in enumerate(self.events):
            o = self.off[i]
            if e.kind == "bounce":
                h[o:o + 2] = 1e-4
                h[o + 2] = 1e-5
                h[o + 3:o + 9] = 1e-4
                h[o + 9:o + 13] = 1e-4
            else:
                h[o] = 1e-5
        return h

    def jacobian(self, th: np.ndarray, ov: Overrides, robust: bool, free: np.ndarray | None = None
                 ) -> tuple[np.ndarray, np.ndarray]:
        """Weighted residuals and their Jacobian by central differences, batched: each perturbation integrates only
        the flights its parameter touches, and only those flights' samples are projected again."""
        h = self._steps()
        P = self.n_par
        cols = np.arange(P) if free is None else np.flatnonzero(free)
        M = 2 * len(cols) + 1
        Th = np.repeat(th[None], M, axis=0)
        need = [list(range(len(self.flights)))]
        for q, j in enumerate(cols):
            Th[1 + 2 * q, j] += h[j]
            Th[2 + 2 * q, j] -= h[j]
            need += [self.affects[j], self.affects[j]]
        ovs = [ov] * M
        out, slot = self._integrate(Th, need, ovs)
        other = self._residuals_from(Th, out, slot, ovs, robust, False)
        idx = np.flatnonzero(self.use)
        S = len(idx)
        ks = self.fl_of[idx]
        t = self.sample_t(ov)[idx]
        w = 1.0 / (self.sd0_all[idx] * self.sd_scale[idx] * self.boost[idx])
        tr = _huber_rows if robust else (lambda x: x)
        uv = self.uv_all[idx]
        cam = self.cams[ov.cam]
        sh = np.asarray(ov.shift)
        X0 = self._pos(out, slot, np.zeros(S, int), ks, t)
        r0 = tr((cam.project(X0) + sh - uv) * w[:, None]).ravel()
        J = np.zeros((2 * S + other.shape[1], P))
        J[2 * S:, cols] = (other[1::2] - other[2::2]).T / (2 * h[cols][None, :])
        by_flight = [np.flatnonzero(ks == k) for k in range(len(self.flights))]
        m_l, s_l, c_l = [], [], []
        for q, j in enumerate(cols):
            ss = np.concatenate([by_flight[k] for k in self.affects[j]]) if self.affects[j] else np.zeros(0, int)
            if not len(ss):
                continue
            m_l.append(np.full(len(ss), 1 + 2 * q))
            s_l.append(ss)
            c_l.append(np.full(len(ss), j))
        if m_l:
            mm = np.concatenate(m_l)
            ss = np.concatenate(s_l)
            cc = np.concatenate(c_l)
            Xp = self._pos(out, slot, mm, ks[ss], t[ss])
            Xm = self._pos(out, slot, mm + 1, ks[ss], t[ss])
            rp = tr((cam.project(Xp) + sh - uv[ss]) * w[ss, None])
            rm = tr((cam.project(Xm) + sh - uv[ss]) * w[ss, None])
            d = (rp - rm) / (2 * h[cc][:, None])
            d = np.where(np.isfinite(d), d, 0.0)
            J[2 * ss, cc] = d[:, 0]
            J[2 * ss + 1, cc] = d[:, 1]
        r = np.concatenate([r0, other[0]])
        return np.where(np.isfinite(r), r, BAD_RESID), J

    def flight_params(self) -> np.ndarray:
        """Mask of every bounce's numbers and every floating flight's (stage A frees only these, hits held)."""
        m = np.zeros(self.n_par, bool)
        for i, e in enumerate(self.events):
            if e.kind == "bounce":
                o = self.off[i]
                m[o:o + 13] = True
        for of in self.float_off.values():
            m[of:of + 5] = True
        return m

    def hits_from_flights(self, th: np.ndarray, reach: float = 0.15) -> np.ndarray:
        """Each joined hit's instant where its two flights come closest (after stage A)."""
        th = th.copy()
        n = len(self.flights)
        out, slot = self._integrate(th[None], [list(range(n))], [Overrides(kd=self.sport.k_drag, tc=self.surf.tc_s)])
        for i, e in enumerate(self.events):
            if e.kind != "hit":
                continue
            b, a = self.before.get(i, -1), self.after.get(i, -1)
            if b < 0 or a < 0 or self.flights[a].kind == "float":
                continue
            o = self.off[i]
            ts = th[o] + np.linspace(-reach, reach, 61)
            Xb = self._pos(out, slot, np.zeros(61, int), np.full(61, b), ts)
            Xa = self._pos(out, slot, np.zeros(61, int), np.full(61, a), ts)
            gap = np.linalg.norm(Xb - Xa, axis=1)
            if np.isfinite(gap).any():
                th[o] = float(ts[int(np.nanargmin(gap))])
        return th


    def lm(self, th: np.ndarray, ov: Overrides, steps: int = MAX_STEPS, free: np.ndarray | None = None
           ) -> tuple[np.ndarray, dict[str, Any]]:
        lam = 1e-3
        idx = np.flatnonzero(self.use)
        self.update_spans(th)
        lim = self._limits()
        r, J = self.jacobian(th, ov, True, free)
        cost = float(r @ r)
        it = 0
        converged = False
        scale = 1.0  # the trust limits grow while limited steps pay and shrink when a step fails
        small = 0
        still = 0
        rep_xy = np.array([self.off[i] + k for i, e in enumerate(self.events) if e.kind == "bounce" for k in (0, 1)],
                          int)
        rep_t = np.array([self.off[i] + 2 for i, e in enumerate(self.events) if e.kind == "bounce"], int)
        for it in range(steps):
            A = J.T @ J
            g = J.T @ r
            dA = np.maximum(np.diag(A), 1e-12)
            if free is not None:
                A = A + np.diag(np.where(free, 0.0, 1e12))
            ok = False
            for _ in range(8):
                try:
                    delta = -np.linalg.solve(A + lam * np.diag(dA), g)
                except np.linalg.LinAlgError:
                    lam *= 10
                    continue
                big = np.max(np.abs(delta) / (lim * scale))
                if big > 1.0:
                    delta = delta / big  # a trust limit per kind of number
                cand = th + delta
                if not np.all(np.isfinite(cand)):
                    lam *= 10
                    continue
                rn = self.residuals(cand[None], [list(range(len(self.flights)))], [ov], True)[0]
                cn = float(rn @ rn) if np.all(np.isfinite(rn)) else np.inf
                pred = -float(2.0 * g @ delta + delta @ (J.T @ (J @ delta)))
                rho = (cost - cn) / pred if pred > 0 else -1.0
                if cn < cost:
                    ok = True
                    break
                lam *= 4
                scale = max(0.5 * scale, TRUST_SCALE[0])
            if not ok:
                converged = True
                break
            rel = (cost - cn) / max(cost, 1e-12)
            # the trust limits: longer after a limited step the model predicted well, shorter after a poor one
            if big > 1.0 and rho > 0.75:
                scale = min(2.0 * scale, TRUST_SCALE[1])
            elif rho < 0.25:
                scale = max(0.5 * scale, TRUST_SCALE[0])
            th = cand
            self.update_spans(th)
            lam = max(lam / 3, LM_LAMBDA_MIN)
            r, J = self.jacobian(th, ov, True, free)
            cost = float(r @ r)
            small = small + 1 if rel < LM_REL_TOL else 0
            moved = ((np.max(np.abs(delta[rep_xy]), initial=0.0) > REPORT_TOL["xy"]) or
                     (np.max(np.abs(delta[rep_t]), initial=0.0) > REPORT_TOL["t"]))
            still = 0 if moved else still + 1
            if small >= 2 or still >= 2 or np.max(np.abs(delta) / self._steps()) < 1.0:
                converged = True
                break
        return th, {"steps": it + 1, "converged": converged, "cost": cost, "J": J, "r": r}


# ---- one rally, end to end ---------------------------------------------------------------------------------------

@dataclass
class Solved:
    """What the joint solve gives for one rally under one setting."""

    events: list[Event]
    theta: np.ndarray
    model: RallyModel
    P: np.ndarray  # fit part
    P_total: np.ndarray
    P_track: np.ndarray
    converged: bool
    steps: int
    clock: dict[str, float]
    J: np.ndarray | None = None

    def point(self, flight: int, t: float) -> np.ndarray:
        m = self.model
        n = len(m.flights)
        out, slot = m._integrate(self.theta[None], [list(range(n))], [Overrides(kd=m.sport.k_drag, tc=m.surf.tc_s)])
        return m._pos(out, slot, np.array([0]), np.array([flight]), np.array([t]))[0]


def _considered_jac(model: RallyModel, th: np.ndarray, ov: Overrides, kd: float, tc: float) -> np.ndarray:
    """Jc: weighted residuals' derivatives in the 15 considered numbers (uncert.CONSIDERED order)."""
    base_cams = model.cams[:1]
    hc = np.r_[[1e-5] * 3, [1e-3] * 3, 1e-5]
    cams = list(base_cams)
    for k in range(7):
        for sgn in (1, -1):
            p = np.zeros(7)
            p[k] = sgn * hc[k]
            cams.append(base_cams[0].perturbed(p))
    model.cams = cams
    ovs, steps = [], []
    for k in range(7):
        for sgn in (1, -1):
            ovs.append(Overrides(**{**ov.__dict__, "cam": 1 + 2 * k + (0 if sgn > 0 else 1)}))
        steps.append(hc[k])
    spec = [("shift", 0, 0.01), ("shift", 1, 0.01), ("kd", None, kd * 1e-3), ("tc", None, 1e-5),
            ("d_clip", None, 1e-5), ("t_ro", None, 1e-5), ("invc", None, ov.invc * 1e-3), ("watch_dt", None, 1e-5)]
    for name, comp, h in spec:
        for sgn in (1, -1):
            d = dict(ov.__dict__)
            if name == "shift":
                sh = list(ov.shift)
                sh[comp] += sgn * h
                d["shift"] = tuple(sh)
            else:
                d[name] = d[name] + sgn * h
            ovs.append(Overrides(**d))
        steps.append(h)
    n = len(ovs)
    allf = list(range(len(model.flights)))
    R = model.residuals(np.repeat(th[None], n, axis=0), [allf] * n, ovs, True)
    model.cams = base_cams
    return (R[0::2] - R[1::2]).T / (2 * np.asarray(steps)[None, :])


def _projectable(model: RallyModel, th: np.ndarray, ov: Overrides) -> np.ndarray:
    """Samples whose flight point is in front of the lens now (others wait: a point behind it has no slope)."""
    rp = model.pixel_residuals(th, ov)
    return ~model.use | np.isfinite(rp).all(axis=1) & (np.abs(rp) < 0.5 * BAD_RESID).all(axis=1)


def solve_rally(events: list[Event], idx: np.ndarray, stamp: np.ndarray, uv: np.ndarray, sd: np.ndarray, H: int,
                cam: Camera, sport: Sport, surf: Surface, clock: dict[str, float], fdt: float, t_last: float,
                warm: Solved | None = None) -> Solved | None:
    """The joint solve (steps 3 and 4) for one rally; events carry this setting's sound and watch priors.

    warm: the same rally solved under another setting (same candidates, same events). Its numbers, moved onto this
    setting's clock, are the start, so stage A is skipped; the solve itself is unchanged."""
    if not events or all(e.kind != "bounce" or e.start is None for e in events):
        return None
    events = [e for e in events if not (e.kind == "bounce" and e.start is None)]
    # two bounces next to each other after a failed start: keep the first only
    clean: list[Event] = []
    for e in events:
        if clean and clean[-1].kind == "bounce" and e.kind == "bounce":
            break
        clean.append(e)
    events = clean
    # start values were made with the clock's prior numbers: move them onto this setting's clock
    shift = clock["d_clip"] - clock.get("d_prior", 0.0)
    moved = []
    for e in events:
        e2 = Event(e.kind, e.t + shift, e.start, e.inserted, e.onset, e.watch, list(e.flags), dict(e.info))
        if e.start is not None:
            s0 = e.start
            e2.start = Start(s0.bxy.copy(), s0.tb + shift, s0.vin.copy(), s0.vout.copy(), s0.ain, s0.aout, s0.cost,
                             s0.rms_px, s0.n_in, s0.n_out)
        moved.append(e2)
    events = moved
    t_last = t_last + shift
    model = RallyModel(events, stamp[idx], uv[idx], sd[idx], H, [cam], sport, surf, clock, cam.C.copy(), fdt, t_last)
    ov = Overrides(kd=sport.k_drag, tc=surf.tc_s, d_clip=clock["d_clip"], t_ro=clock["t_ro"], invc=clock["invc"])
    th0 = model.theta0()
    if warm is not None and len(warm.theta) == model.n_par and [e.kind for e in warm.events] == [e.kind for e in
                                                                                              events]:
        th = warm.theta.copy()
        dt = clock["d_clip"] - warm.clock["d_clip"]
        for i, e in enumerate(events):
            th[model.off[i] + (2 if e.kind == "bounce" else 0)] += dt
        return _finish(model, events, th, ov, clock)
    # stage A: each flight's velocity and lift with its anchor held; then the hits where their flights meet
    model.stage_a = True
    base = model.active.copy()
    t_s = model.sample_t(ov)
    for reach, steps in STAGE_A_ROUNDS:
        # samples within `reach` of their flight's anchor first, so a long flight's far end cannot run away
        model._assign()
        anchor = np.full(len(t_s), np.nan)
        for k, f in enumerate(model.flights):
            e = events[f.ev]
            ta = e.start.tb + (surf.tc_s if f.kind == "out" else 0.0) if e.kind == "bounce" else e.t
            anchor[model.fl_of == k] = ta
        near = np.abs(t_s - anchor) <= reach if reach is not None else np.ones(len(t_s), bool)
        model.active = base & near
        model._assign()
        model.active &= _projectable(model, th0, ov)
        model._assign()
        th0, _ = model.lm(th0, ov, steps=steps, free=model.flight_params())
    model.active = base
    th = th0
    model.stage_a = False
    th = model.hits_from_flights(th)
    return _finish(model, events, th, ov, clock)


def _finish(model: RallyModel, events: list[Event], th: np.ndarray, ov: Overrides, clock: dict[str, float]
            ) -> Solved:
    """Steps 3 and 4 from start numbers: the joint LM, the drop and the SD scales, the LM once more."""
    model._assign(th)
    model.active &= _projectable(model, th, ov)
    model._assign(th)
    th, info = model.lm(th, ov)
    # step 4: drop samples over 4 SDs, scale each bounce's SDs by its robust residual scale, solve once more
    model._assign(th)
    rp = model.pixel_residuals(th, ov)
    n = np.max(np.abs(rp), axis=1)
    model.active &= ~(model.use & ~(np.isfinite(n) & (n <= DROP_SD)))
    model._assign(th)
    rp = model.pixel_residuals(th, ov)
    for i, e in enumerate(events):
        if e.kind != "bounce":
            continue
        fl_ids = [k for k, f in enumerate(model.flights) if f.ev == i and f.kind in ("in", "out")]
        sel = np.isin(model.fl_of, fl_ids) & model.use
        if sel.sum() >= 6:
            r = rp[sel].ravel()
            scale = 1.4826 * float(np.median(np.abs(r - np.median(r))))
            model.sd_scale[sel] = max(1.0, scale)
    th, info = model.lm(th, ov)
    J = info["J"]
    A = J.T @ J
    try:
        P = np.linalg.inv(A + 1e-12 * np.eye(len(A)))
    except np.linalg.LinAlgError:
        P = np.linalg.pinv(A)
    return Solved(events, th, model, P, P, P, bool(info["converged"]), int(info["steps"]), dict(clock), J)
