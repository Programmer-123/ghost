"""Continuous-time triangulation: one 3D spline per tracked point from two unlocked cameras. Owner: aryan.

The two cameras are not shutter-locked and may run at different rates, so frames are never paired.
A point's path is a cubic B-spline X(t) on the master clock (camera A's audio clock). Every 2D
detection is one equation at its OWN time (frame stamp plus its row's delay):

    uv = project_cam( X(t - s x delta) ) + noise,     s = 1 for the second camera, 0 for the first

delta is what the sound tie left of the offset between the two clocks. It is solved with the path
when a prior for it is given (the motion refinement). The cost is the whitened, Huber-weighted
reprojection error plus a weak penalty on jerk; Gauss-Newton solves it and the inverse of its
normal matrix is the stated covariance.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from twoview.camera import Camera
from twoview.errors import FitError
from twoview.noise import TWO_PX, NoiseModel
from twoview.solver import huber, solve
from twoview.spline import basis, jerk_penalty, n_control

KNOT_S = 1.0 / 80.0
JERK_Q = 3.0e7  # m^2 / s^5: a weak brake on jerk (a jerk sd near 50,000 m/s^3 at 80 knots a second)


@dataclass
class View:
    """One camera's detections of one track: nominal master times (n,), pixels (n, 2), optional weights."""

    cam: Camera
    t: np.ndarray
    uv: np.ndarray
    shift: float = 0.0  # 1 when delta applies to this camera
    w: np.ndarray | None = None  # share of information each detection carries (design runs use 1 - missing share)
    idx: np.ndarray | None = None  # which model point each detection is (rigid bodies only)

    def with_cam(self, cam: Camera) -> View:
        return View(cam, self.t, self.uv, self.shift, self.w, self.idx)


def make_view(cam: Camera, stamps: np.ndarray, uv: np.ndarray, tie: tuple[float, float] = (0.0, 1.0),
              shift: float = 0.0, readout_s: float | None = None, w: np.ndarray | None = None,
              idx: np.ndarray | None = None) -> View:
    """A View from frame stamps on the camera's own clock and pixels with NaN where nothing was found.

    tie = (a, b) maps the master clock to this camera's clock: own = a + b x master. readout_s None uses the
    camera's own readout time, 0 ignores the rolling shutter.
    """
    ok = np.isfinite(uv).all(axis=1)
    own = cam.row_time(np.asarray(stamps, float)[ok], uv[ok, 1], readout_s)
    return View(cam, (own - tie[0]) / tie[1], uv[ok], shift, None if w is None else np.asarray(w, float)[ok],
                None if idx is None else np.asarray(idx)[ok])


@dataclass
class TrackFit:
    """A fitted path with its covariance. Positions are court metres, times are master-clock seconds."""

    t0: float
    knot_s: float
    ctrl: np.ndarray  # (n, 3)
    delta: float
    cov: np.ndarray  # covariance of [x controls, y controls, z controls, delta]
    delta_free: bool
    cov_err: np.ndarray = field(repr=False, default=None)  # see solver.solve
    J: np.ndarray = field(repr=False, default=None)
    cost: float = 0.0
    n_obs: int = 0
    iterations: int = 0
    converged: bool = True
    report_only: bool = True

    @property
    def n(self) -> int:
        return len(self.ctrl)

    def position(self, t: np.ndarray) -> np.ndarray:
        return basis(t, self.t0, self.knot_s, self.n) @ self.ctrl

    def velocity(self, t: np.ndarray) -> np.ndarray:
        return basis(t, self.t0, self.knot_s, self.n, 1) @ self.ctrl

    def position_cov(self, t: np.ndarray) -> np.ndarray:
        """3x3 covariances (m, 3, 3) of the positions at times t."""
        B = basis(t, self.t0, self.knot_s, self.n)
        n = self.n
        out = np.empty((len(B), 3, 3))
        for a in range(3):
            for b in range(3):
                out[:, a, b] = np.einsum("mk,kl,ml->m", B, self.cov[a * n:(a + 1) * n, b * n:(b + 1) * n], B)
        return out

    @property
    def delta_sd(self) -> float:
        return float(np.sqrt(self.cov[-1, -1])) if self.delta_free else 0.0

    def points(self, view: View) -> tuple[np.ndarray, np.ndarray]:
        """Where the fit puts the point, and how fast, at each of a view's detections."""
        tt = view.t - view.shift * self.delta
        return (basis(tt, self.t0, self.knot_s, self.n) @ self.ctrl,
                basis(tt, self.t0, self.knot_s, self.n, 1) @ self.ctrl)

    def read_row(self, t: float, axis: int) -> np.ndarray:
        """The row vector that reads one coordinate at time t off the unknowns (for error propagation)."""
        row = np.zeros(3 * self.n + 1)
        row[axis * self.n:(axis + 1) * self.n] = basis(np.array([t]), self.t0, self.knot_s, self.n)[0]
        return row


def _assemble(views: list[View], ctrl: np.ndarray, delta: float, t0: float, knot_s: float, noise: NoiseModel,
              robust: bool) -> tuple[np.ndarray, np.ndarray, float]:
    """Whitened, weighted residuals (2N,), their Jacobian (2N, 3n + 1) and the robust cost."""
    n = len(ctrl)
    rs, Js, cost = [], [], 0.0
    for v in views:
        tt = v.t - v.shift * delta
        B, Bd = basis(tt, t0, knot_s, n), basis(tt, t0, knot_s, n, 1)
        X, V = B @ ctrl, Bd @ ctrl
        uv, JX, _ = v.cam.project_jac(X, False)
        iv = np.einsum("nij,nj->ni", JX, V)
        L = noise.whiten(v.cam.f, v.cam.depth(X), iv, v.cam.exposure_s)
        r = np.einsum("nij,nj->ni", L, uv - v.uv)
        M = L @ JX
        hw, c = huber(r, robust)
        wt = hw if v.w is None else hw * v.w
        cost += c if v.w is None else float(np.sum(v.w * np.sum(r * r, axis=1)))
        sw = np.sqrt(wt)
        J = np.empty((len(tt), 2, 3 * n + 1))
        J[:, :, :3 * n] = (M[:, :, :, None] * B[:, None, None, :]).reshape(len(tt), 2, 3 * n)
        J[:, :, -1] = -v.shift * np.einsum("nij,nj->ni", M, V)
        rs.append((r * sw[:, None]).ravel())
        Js.append((J * sw[:, None, None]).reshape(-1, 3 * n + 1))
    return np.concatenate(rs), np.concatenate(Js), cost


def _linear_start(views: list[View], t0: float, knot_s: float, n: int, q: float) -> np.ndarray:
    """Control points from the linear problem "the point lies on every sight line" (1 cm sd), delta taken as 0."""
    H = np.zeros((3 * n, 3 * n))
    g = np.zeros(3 * n)
    for v in views:
        d = v.cam.rays(v.uv)
        P = (np.eye(3)[None] - d[:, :, None] * d[:, None, :]) / 0.01 ** 2
        if v.w is not None:
            P = P * v.w[:, None, None]
        B = basis(v.t, t0, knot_s, n)
        PC = P @ v.cam.C
        for a in range(3):
            g[a * n:(a + 1) * n] += B.T @ PC[:, a]
            for b in range(3):
                H[a * n:(a + 1) * n, b * n:(b + 1) * n] += B.T @ (B * P[:, a, b][:, None])
    Pj = jerk_penalty(n, knot_s, q)
    for a in range(3):
        H[a * n:(a + 1) * n, a * n:(a + 1) * n] += Pj
    H[np.diag_indices_from(H)] += 1e-9 * np.trace(H) / len(H)
    return np.linalg.solve(H, g).reshape(3, n).T


def fit_track(views: list[View], t0: float, t1: float, noise: NoiseModel = TWO_PX, knot_s: float = KNOT_S,
              jerk_q: float = JERK_Q, delta_prior: tuple[float, float] | None = None, delta0: float = 0.0,
              robust: bool = True, max_iter: int = 15, start: np.ndarray | None = None) -> TrackFit:
    """Fit one point's path to its detections in one or two cameras.

    delta_prior = (mean, sd) in seconds lets the fit refine the second camera's clock offset; None holds the
    offset at delta0. robust False gives plain least squares (used on noise-free data to predict the covariance).
    """
    n = n_control(t0, t1, knot_s)
    n_obs = sum(len(v.t) for v in views)
    if n_obs < 4:
        raise FitError(f"only {n_obs} detections in the window: too few to fit a path. Check the tracks and the "
                       f"window ({t0:.3f} to {t1:.3f} s).")
    ctrl = _linear_start(views, t0, knot_s, n, jerk_q) if start is None else np.array(start, float)
    free = delta_prior is not None
    mean = float(delta_prior[0]) if free else float(delta0)
    Pj = jerk_penalty(n, knot_s, jerk_q)
    P = np.zeros((3 * n + 1, 3 * n + 1))
    for a in range(3):
        P[a * n:(a + 1) * n, a * n:(a + 1) * n] = Pj
    P_soft = P.copy()
    P[-1, -1] = 1.0 / delta_prior[1] ** 2 if free else 1e20
    x_ref = np.concatenate([np.zeros(3 * n), [mean]])

    def assemble(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        return _assemble(views, x[:3 * n].reshape(3, n).T, x[-1], t0, knot_s, noise, robust)

    sol = solve(assemble, np.concatenate([ctrl.T.ravel(), [mean]]), P, x_ref, max_iter, "path", P_soft)
    return TrackFit(t0=t0, knot_s=knot_s, ctrl=sol.x[:3 * n].reshape(3, n).T, delta=float(sol.x[-1]), cov=sol.cov,
                    cov_err=sol.cov_err, delta_free=free, J=sol.J, cost=sol.cost, n_obs=n_obs,
                    iterations=sol.iterations, converged=sol.converged)


def residuals_with(fit: TrackFit, views: list[View], noise: NoiseModel) -> np.ndarray:
    """The whitened residuals of a fit when the same detections are read through other cameras."""
    return _assemble(views, fit.ctrl, fit.delta, fit.t0, fit.knot_s, noise, False)[0]


def crossing_angle_deg(cam_a: Camera, cam_b: Camera, point: np.ndarray) -> float:
    """The angle at which the two cameras' sight lines cross at a point."""
    a, b = cam_a.C - point, cam_b.C - point
    return float(np.degrees(np.arccos(np.clip(a @ b / np.linalg.norm(a) / np.linalg.norm(b), -1, 1))))
