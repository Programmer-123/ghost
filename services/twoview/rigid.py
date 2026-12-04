"""The pose of a rigid body (the racket) over time from 2D points in one or two cameras. Owner: aryan.

The caller names model points in the body's own frame (for the racket: the four ends of the hoop,
x along the shaft, z the face normal). The pose is two cubic B-splines on the master clock:

    X_k(t) = T(t) + R_ref Exp(phi(t)) m_k

T is the body's origin, phi a rotation vector measured from a reference rotation near the middle of
the window (so it stays well short of half a turn). Every 2D detection of a model point is one
equation at its own time, exactly as for joint paths, and the second camera's clock offset delta can
be refined in the same solve. The face normal is R e_z; its tilt and left or right angle carry a
covariance by the delta method.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.spatial.transform import Rotation

from twoview.body import face_angles
from twoview.errors import FitError
from twoview.noise import HOOP_NOISE, NoiseModel
from twoview.solver import huber, solve
from twoview.spline import basis, fit_control, jerk_penalty, n_control
from twoview.triangulate import View, _linear_start

KNOT_S = 1.0 / 120.0
JERK_Q_POS = 1.0e8  # m^2 / s^5, the racket's origin
JERK_Q_ROT = 1.0e8  # rad^2 / s^5, its rotation vector


def skew(v: np.ndarray) -> np.ndarray:
    """Cross-product matrices (n, 3, 3) of vectors (n, 3)."""
    S = np.zeros((len(v), 3, 3))
    S[:, 0, 1], S[:, 0, 2], S[:, 1, 0] = -v[:, 2], v[:, 1], v[:, 2]
    S[:, 1, 2], S[:, 2, 0], S[:, 2, 1] = -v[:, 0], -v[:, 1], v[:, 0]
    return S


def so3_exp(phi: np.ndarray) -> np.ndarray:
    """Rotation matrices (n, 3, 3) of rotation vectors (n, 3)."""
    th = np.linalg.norm(phi, axis=1)
    K = skew(phi)
    small = th < 1e-6
    ths = np.where(small, 1.0, th)
    a = np.where(small, 1.0 - th ** 2 / 6, np.sin(ths) / ths)
    b = np.where(small, 0.5 - th ** 2 / 24, (1 - np.cos(ths)) / ths ** 2)
    return np.eye(3)[None] + a[:, None, None] * K + b[:, None, None] * (K @ K)


def so3_right_jacobian(phi: np.ndarray) -> np.ndarray:
    """J with Exp(phi + d) = Exp(phi) Exp(J d) to first order, for rotation vectors (n, 3)."""
    th = np.linalg.norm(phi, axis=1)
    K = skew(phi)
    small = th < 1e-6
    ths = np.where(small, 1.0, th)
    a = np.where(small, 0.5 - th ** 2 / 24, (1 - np.cos(ths)) / ths ** 2)
    b = np.where(small, 1.0 / 6 - th ** 2 / 120, (ths - np.sin(ths)) / ths ** 3)
    return np.eye(3)[None] - a[:, None, None] * K + b[:, None, None] * (K @ K)


def kabsch(model: np.ndarray, world: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The rotation R and shift T that best carry model points (k, 3) onto world points (k, 3)."""
    mc, wc = model.mean(0), world.mean(0)
    U, _, Vt = np.linalg.svd((model - mc).T @ (world - wc))
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    return R, wc - R @ mc


@dataclass
class RigidFit:
    """A fitted pose over time. Unknowns are ordered [T controls x, y, z, phi controls x, y, z, delta]."""

    t0: float
    knot_s: float
    T_ctrl: np.ndarray
    P_ctrl: np.ndarray
    R_ref: np.ndarray
    model: np.ndarray
    delta: float
    cov: np.ndarray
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
        return len(self.T_ctrl)

    def pose(self, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Rotations (m, 3, 3) and origins (m, 3) at times t."""
        B = basis(t, self.t0, self.knot_s, self.n)
        return np.einsum("ij,njk->nik", self.R_ref, so3_exp(B @ self.P_ctrl)), B @ self.T_ctrl

    def face_rows(self, t: float) -> tuple[np.ndarray, np.ndarray]:
        """(tilt, left or right) in degrees at time t, and the 2 x n_unknown rows that read their changes."""
        B = basis(np.array([t]), self.t0, self.knot_s, self.n)[0]
        phi = B @ self.P_ctrl

        def ang(p: np.ndarray) -> np.ndarray:
            return np.array(face_angles(self.R_ref @ so3_exp(p[None])[0][:, 2]))

        G = np.stack([(ang(phi + h) - ang(phi - h)) / 2e-6 for h in 1e-6 * np.eye(3)], axis=1)
        rows = np.zeros((2, 6 * self.n + 1))
        for a in range(3):
            rows[:, (3 + a) * self.n:(4 + a) * self.n] = G[:, a:a + 1] * B[None, :]
        return ang(phi), rows

    def face(self, t: float) -> dict[str, object]:
        """Tilt and left or right angle of the face at time t (degrees) with their 2x2 covariance."""
        ang, rows = self.face_rows(t)
        cov = rows @ self.cov @ rows.T
        return {"tilt_deg": float(ang[0]), "lr_deg": float(ang[1]), "cov": cov,
                "tilt_sd_deg": float(np.sqrt(cov[0, 0])), "lr_sd_deg": float(np.sqrt(cov[1, 1]))}

    def points(self, view: View) -> tuple[np.ndarray, np.ndarray]:
        """Where the fit puts each detected model point, and how fast, at each of a view's detections."""
        tt = view.t - view.shift * self.delta
        B, Bd = basis(tt, self.t0, self.knot_s, self.n), basis(tt, self.t0, self.knot_s, self.n, 1)
        phi, m = B @ self.P_ctrl, self.model[view.idx]
        Rm = np.einsum("ij,njk->nik", self.R_ref, so3_exp(phi))
        A = -Rm @ skew(m) @ so3_right_jacobian(phi)
        return (B @ self.T_ctrl + np.einsum("nij,nj->ni", Rm, m),
                Bd @ self.T_ctrl + np.einsum("nij,nj->ni", A, Bd @ self.P_ctrl))

    @property
    def delta_sd(self) -> float:
        return float(np.sqrt(self.cov[-1, -1])) if self.delta_free else 0.0


def _assemble(views: list[View], x: np.ndarray, n: int, R_ref: np.ndarray, model: np.ndarray, t0: float,
              knot_s: float, noise: NoiseModel, robust: bool) -> tuple[np.ndarray, np.ndarray, float]:
    T_ctrl, P_ctrl, delta = x[:3 * n].reshape(3, n).T, x[3 * n:6 * n].reshape(3, n).T, x[-1]
    rs, Js, cost = [], [], 0.0
    for v in views:
        tt = v.t - v.shift * delta
        B, Bd = basis(tt, t0, knot_s, n), basis(tt, t0, knot_s, n, 1)
        phi, m = B @ P_ctrl, model[v.idx]
        Rm = np.einsum("ij,njk->nik", R_ref, so3_exp(phi))
        A = -Rm @ skew(m) @ so3_right_jacobian(phi)
        X = B @ T_ctrl + np.einsum("nij,nj->ni", Rm, m)
        V = Bd @ T_ctrl + np.einsum("nij,nj->ni", A, Bd @ P_ctrl)
        uv, JX, _ = v.cam.project_jac(X, False)
        L = noise.whiten(v.cam.f, v.cam.depth(X), np.einsum("nij,nj->ni", JX, V), v.cam.exposure_s)
        r = np.einsum("nij,nj->ni", L, uv - v.uv)
        M = L @ JX
        hw, c = huber(r, robust)
        wt = hw if v.w is None else hw * v.w
        cost += c if v.w is None else float(np.sum(v.w * np.sum(r * r, axis=1)))
        sw = np.sqrt(wt)
        J = np.empty((len(tt), 2, 6 * n + 1))
        J[:, :, :3 * n] = (M[:, :, :, None] * B[:, None, None, :]).reshape(len(tt), 2, 3 * n)
        J[:, :, 3 * n:6 * n] = ((M @ A)[:, :, :, None] * B[:, None, None, :]).reshape(len(tt), 2, 3 * n)
        J[:, :, -1] = -v.shift * np.einsum("nij,nj->ni", M, V)
        rs.append((r * sw[:, None]).ravel())
        Js.append((J * sw[:, None, None]).reshape(-1, 6 * n + 1))
    return np.concatenate(rs), np.concatenate(Js), cost


def pose_controls(times: np.ndarray, R: np.ndarray, T: np.ndarray, t0: float, t1: float,
                  knot_s: float = KNOT_S) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Spline controls (origin, rotation vector) and the reference rotation that follow sampled poses."""
    n = n_control(t0, t1, knot_s)
    R_ref = R[int(np.argmin(np.abs(times - 0.5 * (t0 + t1))))]
    phi = Rotation.from_matrix(np.einsum("ji,njk->nik", R_ref, R)).as_rotvec()
    return fit_control(times, T, t0, knot_s, n, 1e-6), fit_control(times, phi, t0, knot_s, n, 1e-6), R_ref


def start_from_tracks(views: list[View], model: np.ndarray, t0: float, t1: float, noise: NoiseModel,
                      delta0: float, knot_s: float = KNOT_S) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A first pose from two cameras: triangulate each model point by itself, then fit the body to them."""
    times = np.linspace(t0, t1, 9)
    pts = []
    for k in range(len(model)):
        vk = [View(v.cam, v.t[v.idx == k], v.uv[v.idx == k], v.shift) for v in views]
        vk = [v for v in vk if len(v.t) >= 2]
        if len({id(v.cam) for v in vk}) < 2:
            raise FitError("a first pose needs each model point in both cameras. Pass start= (a pose from "
                           "elsewhere) to fit from one camera.")
        vk = [View(v.cam, v.t - v.shift * delta0, v.uv) for v in vk]
        nk = n_control(t0, t1, 2 * knot_s)
        pts.append(basis(times, t0, 2 * knot_s, nk) @ _linear_start(vk, t0, 2 * knot_s, nk, JERK_Q_POS))
    pts = np.stack(pts, axis=1)
    poses = [kabsch(model, p) for p in pts]
    return pose_controls(times, np.array([p[0] for p in poses]), np.array([p[1] for p in poses]), t0, t1, knot_s)


def fit_rigid(views: list[View], model: np.ndarray, t0: float, t1: float, noise: NoiseModel = HOOP_NOISE,
              knot_s: float = KNOT_S, delta_prior: tuple[float, float] | None = None, delta0: float = 0.0,
              robust: bool = True, start: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
              max_iter: int = 25) -> RigidFit:
    """Fit a rigid body's pose over [t0, t1] to 2D detections of its model points (each View carries idx)."""
    model = np.asarray(model, float)
    n = n_control(t0, t1, knot_s)
    n_obs = sum(len(v.t) for v in views)
    if n_obs < 8:
        raise FitError(f"only {n_obs} detections of the body in the window: too few to fit its pose.")
    free = delta_prior is not None
    mean = float(delta_prior[0]) if free else float(delta0)
    T_ctrl, P_ctrl, R_ref = start if start is not None else start_from_tracks(views, model, t0, t1, noise, mean,
                                                                              knot_s)
    P = np.zeros((6 * n + 1, 6 * n + 1))
    for a in range(3):
        P[a * n:(a + 1) * n, a * n:(a + 1) * n] = jerk_penalty(n, knot_s, JERK_Q_POS)
        P[(3 + a) * n:(4 + a) * n, (3 + a) * n:(4 + a) * n] = jerk_penalty(n, knot_s, JERK_Q_ROT)
    P_soft = P.copy()
    P[-1, -1] = 1.0 / delta_prior[1] ** 2 if free else 1e20
    x_ref = np.concatenate([np.zeros(6 * n), [mean]])
    x0 = np.concatenate([T_ctrl.T.ravel(), P_ctrl.T.ravel(), [mean]])
    sol = solve(lambda x: _assemble(views, x, n, R_ref, model, t0, knot_s, noise, robust), x0, P, x_ref, max_iter,
                "racket pose", P_soft)
    return RigidFit(t0=t0, knot_s=knot_s, T_ctrl=sol.x[:3 * n].reshape(3, n).T,
                    P_ctrl=sol.x[3 * n:6 * n].reshape(3, n).T, R_ref=R_ref, model=model, delta=float(sol.x[-1]),
                    cov=sol.cov, cov_err=sol.cov_err, delta_free=free, J=sol.J, cost=sol.cost, n_obs=n_obs,
                    iterations=sol.iterations, converged=sol.converged)


def residuals_with(fit: RigidFit, views: list[View], noise: NoiseModel) -> np.ndarray:
    """The whitened residuals of a fit when the same detections are read through other cameras."""
    x = np.concatenate([fit.T_ctrl.T.ravel(), fit.P_ctrl.T.ravel(), [fit.delta]])
    return _assemble(views, x, fit.n, fit.R_ref, fit.model, fit.t0, fit.knot_s, noise, False)[0]
