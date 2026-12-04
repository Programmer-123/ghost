"""The ball's flight from the strings to the front wall, fitted to 2D detections. Owner: aryan.

The flight is physics/ball.py's model: gravity plus drag, dv/dt = -g y - k |v| v. Its unknowns are the
position p0 and velocity v0 at the contact time. Each 2D detection is one equation at its own time.
With two cameras the flight is fully fixed. With one camera and a known contact point it can still be
fitted, but the speed along the lens axis is weak, so that result is flagged `weaker`.

Launch speed is |v0|, elevation asin(v0_y / |v0|) and direction atan2(v0_x, -v0_z) (+ towards the
right wall), the convention of physics.ball.launch_direction.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from physics.ball import _K_DRAG, GRAVITY

from twoview.errors import FitError
from twoview.noise import BALL_NOISE, NoiseModel
from twoview.solver import huber, solve
from twoview.triangulate import View

STEP_S = 0.010
V_EPS = 1e-3


def _accel(v: np.ndarray) -> np.ndarray:
    a = -_K_DRAG * np.linalg.norm(v, axis=-1, keepdims=True) * v
    a[..., 1] -= GRAVITY
    return a


def _rk4(p: np.ndarray, v: np.ndarray, dt: float) -> tuple[np.ndarray, np.ndarray]:
    k1v, k1p = _accel(v), v
    k2v, k2p = _accel(v + 0.5 * dt * k1v), v + 0.5 * dt * k1v
    k3v, k3p = _accel(v + 0.5 * dt * k2v), v + 0.5 * dt * k2v
    k4v, k4p = _accel(v + dt * k3v), v + dt * k3v
    return p + dt / 6 * (k1p + 2 * k2p + 2 * k3p + k4p), v + dt / 6 * (k1v + 2 * k2v + 2 * k3v + k4v)


def fly(p0: np.ndarray, v0: np.ndarray, tau: np.ndarray, step_s: float = STEP_S) -> tuple[np.ndarray, np.ndarray]:
    """Positions and velocities (K, n, 3) at times tau (n,) after the start, for K starts (K, 3) at once."""
    p0, v0, tau = np.atleast_2d(p0).astype(float), np.atleast_2d(v0).astype(float), np.asarray(tau, float)
    lo = int(np.floor(min(tau.min(initial=0.0), 0.0) / step_s))
    hi = max(int(np.ceil(tau.max(initial=0.0) / step_s)), lo + 1)
    nodes_p = np.empty((hi - lo + 1,) + p0.shape)
    nodes_v = np.empty_like(nodes_p)
    nodes_p[-lo], nodes_v[-lo] = p0, v0
    for i in range(-lo, hi - lo):
        nodes_p[i + 1], nodes_v[i + 1] = _rk4(nodes_p[i], nodes_v[i], step_s)
    for i in range(-lo, 0, -1):
        nodes_p[i - 1], nodes_v[i - 1] = _rk4(nodes_p[i], nodes_v[i], -step_s)
    s = tau / step_s - lo
    i = np.clip(np.floor(s).astype(int), 0, hi - lo - 1)
    s = (s - i)[None, :, None]
    pa, pb = nodes_p[i].transpose(1, 0, 2), nodes_p[i + 1].transpose(1, 0, 2)
    va, vb = nodes_v[i].transpose(1, 0, 2) * step_s, nodes_v[i + 1].transpose(1, 0, 2) * step_s
    pos = ((2 * s ** 3 - 3 * s ** 2 + 1) * pa + (s ** 3 - 2 * s ** 2 + s) * va + (-2 * s ** 3 + 3 * s ** 2) * pb
           + (s ** 3 - s ** 2) * vb)
    vel = ((6 * s ** 2 - 6 * s) * pa + (3 * s ** 2 - 4 * s + 1) * va + (-6 * s ** 2 + 6 * s) * pb
           + (3 * s ** 2 - 2 * s) * vb) / step_s
    return pos, vel


def launch_numbers(v0: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """[speed m/s, elevation deg, direction deg] of a launch velocity, and their 3x3 derivative by v0."""
    sp = float(np.linalg.norm(v0))
    el = np.arcsin(v0[1] / sp)
    hor = v0[0] ** 2 + v0[2] ** 2
    G = np.zeros((3, 3))
    G[0] = v0 / sp
    G[1] = np.degrees((np.array([0.0, 1.0, 0.0]) - np.sin(el) * v0 / sp) / (sp * np.cos(el)))
    G[2] = np.degrees(np.array([-v0[2], 0.0, v0[0]]) / hor)
    return np.array([sp, np.degrees(el), np.degrees(np.arctan2(v0[0], -v0[2]))]), G


@dataclass
class BallFit:
    """A fitted flight. Unknowns are ordered [p0 (3), v0 (3), delta]."""

    t_ref: float
    p0: np.ndarray
    v0: np.ndarray
    delta: float
    cov: np.ndarray
    delta_free: bool
    cov_err: np.ndarray = field(repr=False, default=None)  # see solver.solve; equal to cov here
    weaker: bool = False  # True when only one camera saw the ball and the contact point was taken as known
    J: np.ndarray = field(repr=False, default=None)
    cost: float = 0.0
    n_obs: int = 0
    iterations: int = 0
    converged: bool = True
    report_only: bool = True

    def points(self, view: View) -> tuple[np.ndarray, np.ndarray]:
        """Where the fit puts the ball, and how fast, at each of a view's detections."""
        pos, vel = fly(self.p0, self.v0, view.t - view.shift * self.delta - self.t_ref)
        return pos[0], vel[0]

    @property
    def delta_sd(self) -> float:
        return float(np.sqrt(self.cov[-1, -1])) if self.delta_free else 0.0

    def launch_rows(self) -> tuple[np.ndarray, np.ndarray]:
        """[speed, elevation deg, direction deg] and the 3 x 7 rows that read their changes off the unknowns."""
        val, G = launch_numbers(self.v0)
        rows = np.zeros((3, 7))
        rows[:, 3:6] = G
        return val, rows

    def launch(self) -> dict[str, object]:
        """Launch speed (m/s), elevation and direction (deg) with their covariance and standard deviations."""
        val, rows = self.launch_rows()
        cov = rows @ self.cov @ rows.T
        sd = np.sqrt(np.diag(cov))
        return {"speed_ms": float(val[0]), "elev_deg": float(val[1]), "dir_deg": float(val[2]), "cov": cov,
                "speed_sd_ms": float(sd[0]), "elev_sd_deg": float(sd[1]), "dir_sd_deg": float(sd[2]),
                "weaker": self.weaker}


def _assemble(views: list[View], x: np.ndarray, t_ref: float, noise: NoiseModel,
              robust: bool) -> tuple[np.ndarray, np.ndarray, float]:
    p0, v0, delta = x[:3], x[3:6], x[6]
    starts_v = np.vstack([v0, v0 + V_EPS * np.eye(3)])
    rs, Js, cost = [], [], 0.0
    for v in views:
        tau = v.t - v.shift * delta - t_ref
        pos, vel = fly(np.tile(p0, (4, 1)), starts_v, tau)
        X, V = pos[0], vel[0]
        dXdv = np.stack([(pos[i + 1] - pos[0]) / V_EPS for i in range(3)], axis=2)
        uv, JX, _ = v.cam.project_jac(X, False)
        L = noise.whiten(v.cam.f, v.cam.depth(X), np.einsum("nij,nj->ni", JX, V), v.cam.exposure_s)
        r = np.einsum("nij,nj->ni", L, uv - v.uv)
        M = L @ JX
        hw, c = huber(r, robust)
        wt = hw if v.w is None else hw * v.w
        cost += c if v.w is None else float(np.sum(v.w * np.sum(r * r, axis=1)))
        sw = np.sqrt(wt)
        J = np.empty((len(tau), 2, 7))
        J[:, :, :3] = M
        J[:, :, 3:6] = M @ dXdv
        J[:, :, 6] = -v.shift * np.einsum("nij,nj->ni", M, V)
        rs.append((r * sw[:, None]).ravel())
        Js.append((J * sw[:, None, None]).reshape(-1, 7))
    return np.concatenate(rs), np.concatenate(Js), cost


def _linear_start(views: list[View], t_ref: float, contact_prior: tuple[np.ndarray, float] | None) -> np.ndarray:
    """p0 and v0 from the linear problem "the ball lies on every sight line", with gravity and no drag."""
    H, g = np.zeros((6, 6)), np.zeros(6)
    grav = np.array([0.0, -GRAVITY, 0.0])
    for v in views:
        d = v.cam.rays(v.uv)
        P = (np.eye(3)[None] - d[:, :, None] * d[:, None, :]) / 0.01 ** 2
        tau = v.t - t_ref
        A = np.concatenate([np.tile(np.eye(3), (len(tau), 1, 1)), tau[:, None, None] * np.eye(3)[None]], axis=2)
        rhs = v.cam.C[None, :] - 0.5 * tau[:, None] ** 2 * grav[None, :]
        H += np.einsum("nji,njk,nkl->il", A, P, A)
        g += np.einsum("nji,njk,nk->i", A, P, rhs)
    if contact_prior is not None:
        H[:3, :3] += np.eye(3) / contact_prior[1] ** 2
        g[:3] += np.asarray(contact_prior[0], float) / contact_prior[1] ** 2
    H[np.diag_indices(6)] += 1e-9 * np.trace(H) / 6
    return np.linalg.solve(H, g)


def fit_ball(views: list[View], t_ref: float, noise: NoiseModel = BALL_NOISE,
             delta_prior: tuple[float, float] | None = None, delta0: float = 0.0,
             contact_prior: tuple[np.ndarray, float] | None = None, robust: bool = True,
             start: np.ndarray | None = None, max_iter: int = 30) -> BallFit:
    """Fit the flight that left the strings at t_ref. contact_prior = (court xyz, sd in metres) pins the start."""
    views = [v for v in views if len(v.t)]
    n_obs = sum(len(v.t) for v in views)
    n_cams = len({id(v.cam) for v in views})
    if n_obs < 4 or (n_cams < 2 and contact_prior is None):
        raise FitError(f"the ball has {n_obs} detections in {n_cams} camera(s): too few to fit its flight. One "
                       "camera needs at least 4 detections and a known contact point (contact_prior).")
    free = delta_prior is not None
    mean = float(delta_prior[0]) if free else float(delta0)
    x0 = np.concatenate([_linear_start(views, t_ref, contact_prior) if start is None else start, [mean]])
    P = np.zeros((7, 7))
    x_ref = np.zeros(7)
    if contact_prior is not None:
        P[:3, :3] = np.eye(3) / contact_prior[1] ** 2
        x_ref[:3] = contact_prior[0]
    P[6, 6] = 1.0 / delta_prior[1] ** 2 if free else 1e20
    x_ref[6] = mean
    sol = solve(lambda x: _assemble(views, x, t_ref, noise, robust), x0, P, x_ref, max_iter, "ball flight")
    return BallFit(t_ref=t_ref, p0=sol.x[:3], v0=sol.x[3:6], delta=float(sol.x[6]), cov=sol.cov, delta_free=free,
                   cov_err=sol.cov_err, weaker=n_cams < 2, J=sol.J, cost=sol.cost, n_obs=n_obs,
                   iterations=sol.iterations, converged=sol.converged)


def residuals_with(fit: BallFit, views: list[View], noise: NoiseModel) -> np.ndarray:
    """The whitened residuals of a fit when the same detections are read through other cameras."""
    return _assemble([v for v in views if len(v.t)], np.concatenate([fit.p0, fit.v0, [fit.delta]]), fit.t_ref,
                     noise, False)[0]
