"""The swing-level estimator: the camera fixes the racket, the watch's gyro carries it to contact. Owner: aryan.

One problem per swing (or per session, with shared constants), solved by Levenberg-Marquardt on the manifold.

Unknowns at every camera frame time (a "knot"), 24 numbers:
    F (forearm orientation), its turning rate and angular acceleration (forearm frame);
    w (the wrist's two angles: flexion, sideways deviation), their rates and accelerations;
    p (the wrist joint's position), its velocity and acceleration.
Per hit: the gyro's bias (3) and the watch-to-video clock offset (1).
Per session (12): G grip rotation (3), the watch's mounting tilt mu (2), gyro scale error (3), the wrist joint's
place in the racket frame c (3), the forearm's length (1).

    racket orientation  R = F W(w) G,   W(w) = exp([0, w1, w2]),   racket point m sits at  p + R (m - c)
    mounting            M = exp([0, mu1, mu2]) M0   (watch frame to forearm frame)

Factors: racket points in the back camera (Huber loss); the wrist and elbow landmarks (elbow = p - L F e_x);
the gyro between knots, Log(dR^T M^T F_j^T F_j+1 M); optional 3D racket points; an optional ball factor;
a white-noise-on-jerk motion prior on F, w and p (Tang, Yoon and Barfoot 2019) with a break at contact,
because the impact changes every velocity; soft wrist limits; priors on the constants.

One freedom cannot be seen by any sensor: turning the forearm frame about its own long axis by phi while
turning the wrist axes, G and M back by phi changes no measurement. So M's twist about the forearm is fixed
at its nominal value (M has 2 free numbers, not 3) and G is reported in that gauge.

The covariance is the Laplace approximation (inverse of J^T J at the answer); read-offs get theirs by the
delta method. Everything returned is report only.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

from racket import so3
from racket.gyro import GyroTrack, interval_sd, preintegrate_jac
from racket.keypoints import BODY_NAMES, SwingData
from racket.model import RacketModel, face_angles, face_angles_jacobian

DEG = np.pi / 180.0
NK = 24  # numbers per knot
NC = 12  # shared constants
EX = np.array([1.0, 0.0, 0.0])
EZ = np.array([0.0, 0.0, 1.0])
_C = np.array([[1 / 20, 1 / 8, 1 / 6], [1 / 8, 1 / 3, 1 / 2], [1 / 6, 1 / 2, 1.0]])
_LCT = np.linalg.cholesky(np.linalg.inv(_C)).T  # whitening of the white-noise-on-jerk prior


class SwingError(ValueError):
    """A swing that cannot be solved from what was given."""


@dataclass(frozen=True)
class Config:
    """Noise levels and priors. All ASSUMED unless a comment says otherwise."""

    G0: np.ndarray = field(default_factory=lambda: np.array([[np.sqrt(0.5), np.sqrt(0.5), 0.0],
                                                             [np.sqrt(0.5), -np.sqrt(0.5), 0.0], [0.0, 0.0, -1.0]]))
    M0: np.ndarray = field(default_factory=lambda: np.diag([-1.0, -1.0, 1.0]))
    c0: np.ndarray = field(default_factory=lambda: np.array([0.06, 0.0, 0.04]))
    forearm0: float = 0.26
    sd_grip: float = 20 * DEG
    sd_mount: float = 25 * DEG
    sd_scale: float = 0.01
    sd_c: float = 0.02
    sd_forearm: float = 0.015
    sd_bias: float = 1.0 * DEG
    sd_clock: float = 0.003  # the sync's 3 ms (claim C3)
    sd_contact: float = 0.0005
    q_F: float = 5e6  # jerk densities of the motion prior; re-estimated per session by EM
    q_w: float = 5e6
    q_p: float = 5e5
    huber: float = 2.5
    wrist_max: float = 70 * DEG
    wrist_sd: float = 5 * DEG
    gyro_noise: float = 2.0 * DEG
    gyro_floor: float = 0.01 * DEG  # what the spline gets wrong per frame gap (0.002 deg in the noise-free simulation)
    gyro_floor_near: float = 0.05 * DEG  # the same within 15 ms of contact, where the spline extrapolates (0.02 seen)
    tie_rot: float = 1e-3
    tie_pos: float = 1e-4
    range_m: float = 5.06  # camera to hitting spot for the plan's example positions; only used to start the solve
    use_gyro: bool = True
    use_points3d: bool = True
    use_ball: bool = False
    max_iter: int = 40
    window: tuple[float, float] = (-0.30, 0.05)


@dataclass
class Consts:
    G: np.ndarray
    mu: np.ndarray
    s: np.ndarray
    c: np.ndarray
    Lf: float
    M0: np.ndarray

    def M(self) -> np.ndarray:
        return so3.exp(np.array([0.0, self.mu[0], self.mu[1]])) @ self.M0

    def retract(self, d: np.ndarray) -> "Consts":
        return Consts(G=self.G @ so3.exp(d[0:3]), mu=self.mu + d[3:5], s=self.s + d[5:8], c=self.c + d[8:11],
                      Lf=float(self.Lf + d[11]), M0=self.M0)

    def local(self, mean: "Consts") -> np.ndarray:
        return np.concatenate([so3.log(mean.G.T @ self.G), self.mu - mean.mu, self.s - mean.s, self.c - mean.c,
                               [self.Lf - mean.Lf]])


@dataclass
class SharedPrior:
    mean: Consts
    info: np.ndarray  # (12, 12) information in local coordinates about the mean


def default_consts(cfg: Config) -> Consts:
    return Consts(G=cfg.G0.copy(), mu=np.zeros(2), s=np.zeros(3), c=cfg.c0.copy(), Lf=cfg.forearm0, M0=cfg.M0)


def default_prior(cfg: Config) -> SharedPrior:
    sd = np.concatenate([np.full(3, cfg.sd_grip), np.full(2, cfg.sd_mount), np.full(3, cfg.sd_scale),
                         np.full(3, cfg.sd_c), [cfg.sd_forearm]])
    return SharedPrior(mean=default_consts(cfg), info=np.diag(1.0 / sd ** 2))


def _sw(w: np.ndarray) -> np.ndarray:
    return np.concatenate([np.zeros(w.shape[:-1] + (1,)), w], axis=-1)


def _T(a: np.ndarray) -> np.ndarray:
    return np.swapaxes(a, -1, -2)


def _whiten(cov: np.ndarray) -> np.ndarray:
    return _T(np.linalg.cholesky(np.linalg.inv(cov)))


class Hit:
    """One swing's data arranged for the solver, and its current state."""

    def __init__(self, data: SwingData, model: RacketModel, cfg: Config):
        self.data, self.model, self.cam, self.tc = data, model, data.camera, float(data.t_contact)
        kp = data.keypoints
        lo, hi = self.tc + cfg.window[0] - 1e-6, self.tc + cfg.window[1] + 1e-6
        keep = (kp.times >= lo) & (kp.times <= hi)
        times = [kp.times[keep]]
        p3 = data.points3d if (cfg.use_points3d and data.points3d is not None) else None
        if p3 is not None:
            keep3 = (p3.times >= lo) & (p3.times <= hi)
            times.append(p3.times[keep3])
        self.t, self.kc, lookup = _knots(np.concatenate(times), self.tc)
        self.K = len(self.t)
        if self.kc < 8:
            raise SwingError("fewer than 8 camera frames before contact fall in the window; check the contact time")
        racket = [i for i, n in enumerate(kp.names) if n not in BODY_NAMES]
        ks, ps = np.nonzero(kp.seen[keep][:, racket])
        kidx = lookup(kp.times[keep])
        mpts = model.array([kp.names[i] for i in racket])
        sub = kp.xy[keep][:, racket], kp.cov[keep][:, racket]
        self.rk = {"k": kidx[ks], "m": mpts[ps], "uv": sub[0][ks, ps], "Wt": _whiten(sub[1][ks, ps]) if len(ks) else
                   np.zeros((0, 2, 2))}
        self.body = {}
        for name in BODY_NAMES:
            if name not in kp.names:
                raise SwingError(f"the keypoints carry no {name!r} landmark; the estimator needs the racket arm's "
                                 "wrist and elbow in every source")
            col = kp.column(name)
            ok = kp.seen[keep][:, col]
            if ok.sum() < 4:
                raise SwingError(f"the {name} landmark is seen in fewer than 4 frames of this swing")
            self.body[name] = {"k": kidx[ok], "uv": kp.xy[keep][ok, col], "Wt": _whiten(kp.cov[keep][ok, col]),
                               "track": np.stack([np.interp(self.t, kp.times[keep][ok], kp.xy[keep][ok, col, i])
                                                  for i in range(2)], axis=1)}
        self.p3 = None
        if p3 is not None and np.any(keep3):
            self.p3 = {"k": lookup(p3.times[keep3]), "m": model.array([p3.names[i] for i in np.nonzero(keep3)[0]]),
                       "xyz": p3.xyz[keep3], "Wt": _whiten(p3.cov[keep3])}
        self.gy = None
        if cfg.use_gyro and data.gyro is not None:
            track = GyroTrack.build(data.gyro, self.tc)
            j = np.array([i for i in range(self.K - 1) if i != self.kc and track.span[0] + 0.02 < self.t[i]
                          and self.t[i + 1] < track.span[1] - 0.02], int)
            if len(j) < 8:
                raise SwingError("the watch's gyro does not cover this swing's window; check the clock fit")
            side = np.where(j < self.kc, -1, 1)
            ta, tb = self.t[j], self.t[j + 1]
            near = (np.abs(tb - self.tc) < 0.015) | (np.abs(ta - self.tc) < 0.015)
            floor = np.where(near, cfg.gyro_floor_near, cfg.gyro_floor)
            sd, hole = interval_sd(track, ta, tb, 0.0, cfg.gyro_noise, 0.0)
            sd = np.sqrt(sd ** 2 + floor[:, None] ** 2)
            self.gy = {"track": track, "j": j, "side": side, "ta": ta, "tb": tb, "sd": sd, "hole": hole}
        self.clipped_fraction = self.gy["track"].clipped_fraction(self.tc - 0.05, self.tc) if self.gy else 0.0
        self.ballf = None  # (face angles deg, 2x2 whitening) when the ball factor is used
        K = self.K
        self.F = np.broadcast_to(np.eye(3), (K, 3, 3)).copy()
        self.x = np.zeros((K, NK))  # everything but F: columns 3.. as in the layout
        self.b, self.dt = np.zeros(3), 0.0

    # layout helpers: columns of one knot
    @property
    def om(self) -> np.ndarray: return self.x[:, 3:6]
    @property
    def al(self) -> np.ndarray: return self.x[:, 6:9]
    @property
    def w(self) -> np.ndarray: return self.x[:, 9:11]
    @property
    def wd(self) -> np.ndarray: return self.x[:, 11:13]
    @property
    def wdd(self) -> np.ndarray: return self.x[:, 13:15]
    @property
    def p(self) -> np.ndarray: return self.x[:, 15:18]
    @property
    def v(self) -> np.ndarray: return self.x[:, 18:21]
    @property
    def a(self) -> np.ndarray: return self.x[:, 21:24]

    @property
    def n(self) -> int:
        return NK * self.K + 4

    def snapshot(self) -> tuple:
        return self.F.copy(), self.x.copy(), self.b.copy(), self.dt

    def restore(self, snap: tuple) -> None:
        self.F, self.x, self.b, self.dt = snap[0].copy(), snap[1].copy(), snap[2].copy(), snap[3]

    def retract(self, d: np.ndarray) -> None:
        dk = d[:NK * self.K].reshape(self.K, NK)
        self.F = self.F @ so3.exp(dk[:, :3])
        self.x[:, 3:] += dk[:, 3:]
        self.b = self.b + d[NK * self.K:NK * self.K + 3]
        self.dt = float(self.dt + d[NK * self.K + 3])


def _knots(obs_t: np.ndarray, tc: float, tol: float = 1e-4):
    """Knot times: every observation time (near-equal times merged), and the contact time twice (before, after)."""
    ts = np.sort(obs_t)
    pre, post = [], []
    for t in ts:
        if t < tc - tol:
            if not pre or t - pre[-1] > tol:
                pre.append(t)
        elif t > tc + tol:
            if not post or t - post[-1] > tol:
                post.append(t)
    pre, post = np.array(pre), np.array(post)
    kc = len(pre)
    knots = np.concatenate([pre, [tc, tc], post])

    def lookup(t: np.ndarray) -> np.ndarray:
        t = np.asarray(t, float)
        out = np.zeros(t.shape, int)
        for i, ti in enumerate(t):
            if ti < tc - tol:
                out[i] = int(np.argmin(np.abs(pre - ti)))
            elif ti > tc + tol and len(post):
                out[i] = kc + 2 + int(np.argmin(np.abs(post - ti)))
            else:
                out[i] = kc if ti <= tc else kc + 1
        return out

    return knots, kc, lookup


class _Asm:
    """Collects whitened residuals and their sparse Jacobian blocks."""

    def __init__(self) -> None:
        self.rows, self.cols, self.vals, self.res, self.jc, self.m = [], [], [], [], [], 0
        self.groups: dict[str, slice] = {}

    def add(self, res: np.ndarray, blocks: list, jc: np.ndarray | None = None, name: str | None = None) -> None:
        n, m = res.shape
        if n == 0:
            return
        r0 = self.m + m * np.arange(n)
        for col0, blk in blocks:
            d = blk.shape[2]
            rr = r0[:, None, None] + np.arange(m)[None, :, None] + np.zeros((1, 1, d), int)
            cc = np.asarray(col0)[:, None, None] + np.zeros((1, m, 1), int) + np.arange(d)[None, None, :]
            self.rows.append(rr.ravel())
            self.cols.append(cc.ravel())
            self.vals.append(blk.ravel())
        self.res.append(res.ravel())
        self.jc.append(np.zeros((n * m, NC)) if jc is None else jc.reshape(n * m, NC))
        if name:
            self.groups[name] = slice(self.m, self.m + n * m)
        self.m += n * m

    def finish(self, ncols: int) -> tuple[np.ndarray, sp.csr_matrix, np.ndarray]:
        J = sp.csr_matrix((np.concatenate(self.vals), (np.concatenate(self.rows), np.concatenate(self.cols))),
                          shape=(self.m, ncols))
        return np.concatenate(self.res), J, np.concatenate(self.jc)


def _wnoj(asm: _Asm, e: np.ndarray, col0: np.ndarray, col1: np.ndarray, dt: np.ndarray, q: float, d: int,
          name: str, J0: np.ndarray | None = None, J1: np.ndarray | None = None) -> None:
    """Add the white-noise-on-jerk prior between knot pairs. e: (N, 3, d) raw errors [position, rate, accel]."""
    N = len(dt)
    T = _LCT[None] * np.stack([dt ** -2.5, dt ** -1.5, dt ** -0.5], axis=1)[:, None, :] / np.sqrt(q)
    Phi = np.zeros((N, 3, 3))
    Phi[:, 0, 0] = Phi[:, 1, 1] = Phi[:, 2, 2] = 1.0
    Phi[:, 0, 1] = Phi[:, 1, 2] = dt
    Phi[:, 0, 2] = 0.5 * dt * dt
    eye = np.broadcast_to(np.eye(d), (N, 3, d, d)).copy()
    X0, X1 = eye.copy(), eye
    if J0 is not None:
        X0[:, 0], X1[:, 0] = J0, J1
    ew = np.einsum("nab,nbi->nai", T, e).reshape(N, 3 * d)
    B0 = -np.einsum("nab,nbij->naibj", T @ Phi, X0).reshape(N, 3 * d, 3 * d)
    B1 = np.einsum("nab,nbij->naibj", T, X1).reshape(N, 3 * d, 3 * d)
    asm.add(ew, [(col0, B0), (col1, B1)], name=name)


def linearise(hit: Hit, cn: Consts, cfg: Config) -> tuple[np.ndarray, sp.csr_matrix, np.ndarray, dict]:
    """Whitened residuals, their Jacobian for this hit's own unknowns (sparse) and for the shared constants."""
    K, cam = hit.K, hit.cam
    asm = _Asm()
    F, w, p = hit.F, hit.w, hit.p
    Sw = _sw(w)
    W = so3.exp(Sw)
    JrS = so3.jr(Sw)[..., 1:3]
    WG = W @ cn.G
    R = F @ WG
    base = NK * np.arange(K)
    GtJ = cn.G.T @ JrS  # (K, 3, 2)

    def racket_blocks(k: np.ndarray, m: np.ndarray) -> tuple:
        mc = m - cn.c
        Rk = R[k]
        X = p[k] + np.einsum("nij,nj->ni", Rk, mc)
        A = -Rk @ so3.hat(mc)
        return X, A, A @ _T(WG[k]), A @ GtJ[k], Rk

    o = hit.rk
    if len(o["k"]):
        k = o["k"]
        X, A, JF, Jw, Rk = racket_blocks(k, o["m"])
        uv, Jx = cam.project_jac(X)
        if np.any(cam.depth(X) < 0.2):
            raise SwingError("depth")
        r = np.einsum("nij,nj->ni", o["Wt"], uv - o["uv"])
        size = np.linalg.norm(r, axis=1)
        wgt = np.sqrt(np.minimum(1.0, cfg.huber / np.maximum(size, 1e-12)))
        WJ = wgt[:, None, None] * (o["Wt"] @ Jx)
        jc = np.zeros((len(k), 2, NC))
        jc[:, :, 0:3], jc[:, :, 8:11] = WJ @ A, WJ @ (-Rk)
        asm.add(r * wgt[:, None], [(base[k], WJ @ JF), (base[k] + 9, WJ @ Jw), (base[k] + 15, WJ)], jc, "racket")
    ob = hit.body["wrist"]
    uv, Jx = cam.project_jac(p[ob["k"]])
    asm.add(np.einsum("nij,nj->ni", ob["Wt"], uv - ob["uv"]), [(base[ob["k"]] + 15, ob["Wt"] @ Jx)], name="wrist")
    ob = hit.body["elbow"]
    k = ob["k"]
    fx = F[k][:, :, 0]
    uv, Jx = cam.project_jac(p[k] - cn.Lf * fx)
    WJ = ob["Wt"] @ Jx
    jc = np.zeros((len(k), 2, NC))
    jc[:, :, 11] = -np.einsum("nij,nj->ni", WJ, fx)
    asm.add(np.einsum("nij,nj->ni", ob["Wt"], uv - ob["uv"]),
            [(base[k], WJ @ (cn.Lf * F[k] @ so3.hat(EX))), (base[k] + 15, WJ)], jc, "elbow")
    if hit.p3 is not None:
        o = hit.p3
        k = o["k"]
        X, A, JF, Jw, Rk = racket_blocks(k, o["m"])
        Wt = o["Wt"]
        jc = np.zeros((len(k), 3, NC))
        jc[:, :, 0:3], jc[:, :, 8:11] = Wt @ A, Wt @ (-Rk)
        asm.add(np.einsum("nij,nj->ni", Wt, X - o["xyz"]), [(base[k], Wt @ JF), (base[k] + 9, Wt @ Jw),
                                                            (base[k] + 15, Wt.copy())], jc, "points3d")
    if hit.gy is not None:
        g = hit.gy
        j = g["j"]
        theta = np.concatenate([hit.b, [hit.dt], cn.s])
        dR, eta = preintegrate_jac(g["track"], g["ta"], g["tb"], g["side"], theta)
        M = cn.M()
        A = _T(F[j]) @ F[j + 1]
        r = so3.log(_T(dR) @ (M.T @ A @ M))
        inv_sd = 1.0 / g["sd"]
        Jri = so3.jr_inv(r) * inv_sd[:, :, None]
        JF1 = Jri @ M.T
        Jth = -(so3.jl_inv(r) * inv_sd[:, :, None]) @ eta
        Smu = np.array([0.0, cn.mu[0], cn.mu[1]])
        jc = np.zeros((len(j), 3, NC))
        jc[:, :, 3:5] = JF1 @ (np.eye(3) - _T(A)) @ so3.jl(Smu)[:, 1:3]
        jc[:, :, 5:8] = Jth[:, :, 4:7]
        asm.add(r * inv_sd, [(base[j], -JF1 @ _T(A)), (base[j + 1], JF1), (np.full(len(j), NK * K), Jth[:, :, 0:4])],
                jc, "gyro")
    # motion priors between neighbouring knots (not across the contact pair)
    m_smooth = asm.m
    j = np.array([i for i in range(K - 1) if i != hit.kc], int)
    dt = hit.t[j + 1] - hit.t[j]
    xi = so3.log(_T(F[j]) @ F[j + 1])
    e = np.stack([xi - hit.om[j] * dt[:, None] - 0.5 * hit.al[j] * dt[:, None] ** 2,
                  hit.om[j + 1] - hit.om[j] - hit.al[j] * dt[:, None], hit.al[j + 1] - hit.al[j]], axis=1)
    _wnoj(asm, e, base[j], base[j + 1], dt, cfg.q_F, 3, "prior_F", so3.jl_inv(xi), so3.jr_inv(xi))
    for name, c0, d, q in (("prior_w", 9, 2, cfg.q_w), ("prior_p", 15, 3, cfg.q_p)):
        x, xd, xdd = hit.x[:, c0:c0 + d], hit.x[:, c0 + d:c0 + 2 * d], hit.x[:, c0 + 2 * d:c0 + 3 * d]
        e = np.stack([x[j + 1] - x[j] - xd[j] * dt[:, None] - 0.5 * xdd[j] * dt[:, None] ** 2,
                      xd[j + 1] - xd[j] - xdd[j] * dt[:, None], xdd[j + 1] - xdd[j]], axis=1)
        _wnoj(asm, e, base[j] + c0, base[j + 1] + c0, dt, q, d, name)
    # the two contact knots are the same instant: positions agree, rates are free to jump
    kc = np.array([hit.kc])
    xi = so3.log(_T(F[kc]) @ F[kc + 1])
    asm.add(xi / cfg.tie_rot, [(base[kc], -so3.jl_inv(xi) / cfg.tie_rot), (base[kc + 1], so3.jr_inv(xi) / cfg.tie_rot)])
    for c0, d, sd in ((9, 2, cfg.tie_rot), (15, 3, cfg.tie_pos)):
        eye = np.eye(d)[None] / sd
        asm.add((hit.x[kc + 1, c0:c0 + d] - hit.x[kc, c0:c0 + d]) / sd, [(base[kc] + c0, -eye), (base[kc + 1] + c0, eye)])
    asm.groups["_smooth"] = slice(m_smooth, asm.m)
    size = np.linalg.norm(w, axis=1)
    over = np.nonzero(size > cfg.wrist_max)[0]
    if len(over):
        asm.add(((size[over] - cfg.wrist_max) / cfg.wrist_sd)[:, None],
                [(base[over] + 9, (w[over] / size[over, None])[:, None, :] / cfg.wrist_sd)])
    one = np.array([NK * K])
    asm.add(hit.b[None, :] / cfg.sd_bias, [(one, np.eye(3)[None] / cfg.sd_bias)])
    asm.add(np.array([[hit.dt / cfg.sd_clock]]), [(one + 3, np.array([[[1.0 / cfg.sd_clock]]]))])
    if cfg.use_ball and hit.ballf is not None:
        kc0 = hit.kc
        n = R[kc0, :, 2]
        Jn = face_angles_jacobian(n, hit.data.hand) @ (-R[kc0] @ so3.hat(EZ))  # per unit of the racket's own turn
        Wb = hit.ballf[1]
        jc = np.zeros((1, 2, NC))
        jc[0, :, 0:3] = Wb @ Jn
        asm.add((Wb @ (face_angles(n, hit.data.hand) - hit.ballf[0]))[None, :],
                [(base[kc], (Wb @ Jn @ WG[kc0].T)[None]), (base[kc] + 9, (Wb @ Jn @ GtJ[kc0])[None])], jc, "ball")
    r, J, Jc = asm.finish(hit.n)
    return r, J, Jc, asm.groups


def _prior_terms(cn: Consts, prior: SharedPrior) -> tuple[np.ndarray, np.ndarray]:
    loc = cn.local(prior.mean)
    Jl = np.eye(NC)
    Jl[0:3, 0:3] = so3.jr_inv(loc[0:3])
    return Jl.T @ prior.info @ Jl, Jl.T @ prior.info @ loc


@dataclass
class Solve:
    cost: float
    iterations: int
    converged: bool
    cov_c: np.ndarray  # (12, 12) covariance of the shared constants
    parts: list  # per hit: (lu, Y) at the solution


def _assemble(hits: list[Hit], cn: Consts, prior: SharedPrior, cfg: Config):
    out, cost = [], 0.0
    for h in hits:
        r, J, Jc, groups = linearise(h, cn, cfg)
        if not np.all(np.isfinite(r)):
            raise SwingError("nan")
        H = (J.T @ J).tocsc()
        sm = groups["_smooth"]
        Js = J[sm]
        ddiag = H.diagonal() - np.asarray(Js.multiply(Js).sum(axis=0)).ravel()  # curvature from the data alone
        ddiag = np.maximum(ddiag, 0.0)
        out.append((H, J.T @ Jc, J.T @ r, Jc.T @ Jc, Jc.T @ r, (r, J, groups), ddiag))
        cost += float(r @ r)
    Hp, gp = _prior_terms(cn, prior)
    loc = cn.local(prior.mean)
    return out, cost + float(loc @ prior.info @ loc), Hp, gp


def _factor(H: sp.csc_matrix, extra: np.ndarray):
    # the matrix is banded with a short border at the end: its natural order keeps the factors sparse
    return splu((H + sp.diags(extra)).tocsc(), permc_spec="NATURAL", diag_pivot_thresh=0.0,
                options={"SymmetricMode": True})


def _step(parts: list, Hp: np.ndarray, gp: np.ndarray, lam: float, fix: bool):
    """One damped Gauss-Newton step. Damping follows the data's own curvature, not the motion prior's: the
    prior ties neighbours so stiffly that damping by the full diagonal would freeze every slow mode."""
    S, g = Hp.copy(), gp.copy()
    keep = []
    for H, B, gh, Hcc, gc, _, ddiag in parts:
        hdiag = H.diagonal()
        lu = _factor(H, lam * (ddiag + 1e-6 * hdiag) + 1e-12 * hdiag)
        Y = lu.solve(B)
        S += Hcc - B.T @ Y
        g += gc - Y.T @ gh
        keep.append((lu, Y, gh))
    dc = np.zeros(NC) if fix else np.linalg.solve(S + lam * np.diag(np.diag(S)) + 1e-12 * np.eye(NC), -g)
    return dc, [-lu.solve(gh) - Y @ dc for lu, Y, gh in keep], S, keep


def solve(hits: list[Hit], cn: Consts, prior: SharedPrior, cfg: Config, fix_consts: bool = False,
          max_iter: int | None = None, lam: float = 1e-3) -> tuple[Consts, Solve]:
    """Levenberg-Marquardt over every hit's unknowns and the shared constants (eliminated hit by hit)."""
    parts, cost, Hp, gp = _assemble(hits, cn, prior, cfg)
    it, converged = 0, False
    for it in range(1, (max_iter or cfg.max_iter) + 1):
        dc, dhs, _, _ = _step(parts, Hp, gp, lam, fix_consts)
        snaps = [h.snapshot() for h in hits]
        cn2 = cn.retract(dc)
        try:
            for h, dh in zip(hits, dhs):
                h.retract(dh)
            parts2, cost2, Hp2, gp2 = _assemble(hits, cn2, prior, cfg)
        except SwingError:
            cost2 = np.inf
        if cost2 < cost:
            gain = (cost - cost2) / max(cost, 1e-12)
            parts, cost, Hp, gp, cn, lam = parts2, cost2, Hp2, gp2, cn2, max(lam / 4.0, 1e-7)
            if gain < 1e-5:
                converged = True
                break
        else:
            for h, s in zip(hits, snaps):
                h.restore(s)
            lam *= 5.0
            if lam > 1e8:
                break
    _, _, S, keep = _step(parts, Hp, gp, 0.0, True)
    cov_c = np.linalg.inv(S + 1e-12 * np.eye(NC))
    return cn, Solve(cost=cost, iterations=it, converged=converged, cov_c=cov_c,
                     parts=[(lu, Y, p[5]) for (lu, Y, _), p in zip(keep, parts)])


# ---- starting values ---------------------------------------------------------------------------------------

def initialise(hit: Hit, cn: Consts, cfg: Config, rank: int = 0) -> bool:
    """A rough start from the data alone.

    Candidates for the forearm's orientation at a frame come from the elbow and wrist landmarks (two signs of
    the depth the image cannot see) and a 15-degree grid of roll. A coarse wrist grid then says how well the
    racket points fit. With a gyro the whole swing is one rigid chain of gyro rotations, so only its overall
    orientation is searched. Without one, candidates are joined through time by smoothness (Viterbi).

    rank 0 is the best start; rank 1, 2, ... are the next best that differ by more than 45 degrees. They are
    tried when the best start leads to a poor fit. Returns False when there is none left."""
    cam, K = hit.cam, hit.K
    wr, el = hit.body["wrist"]["track"], hit.body["elbow"]["track"]
    axis = cam.R[2]
    ray_w, ray_e = cam.ray(wr), cam.ray(el)
    pw = cam.C + cfg.range_m * ray_w / (ray_w @ axis)[:, None]
    pe = cam.C + cfg.range_m * ray_e / (ray_e @ axis)[:, None]
    flat = pw - pe
    size = np.linalg.norm(flat, axis=1)
    deep = np.sqrt(np.clip(cn.Lf ** 2 - size ** 2, 0.0, None))
    rolls = np.arange(0, 360, 15) * DEG
    Fs = np.zeros((K, 2, len(rolls), 3, 3))
    for si, sgn in enumerate((1.0, -1.0)):
        f = flat + sgn * deep[:, None] * ray_w
        f = f / np.linalg.norm(f, axis=1, keepdims=True)
        up = np.cross(f, axis)
        up = up / np.linalg.norm(up, axis=1, keepdims=True)
        frame = np.stack([f, up, np.cross(f, up)], axis=2)
        Fs[:, si] = frame[:, None] @ so3.exp(rolls[:, None] * EX)[None]
    Fs = Fs.reshape(K, -1, 3, 3)
    ns = Fs.shape[1]
    grid = np.array([[a, b] for a in range(-60, 61, 20) for b in range(-60, 61, 20)]) * DEG
    WGg = so3.exp(_sw(grid)) @ cn.G
    o = hit.rk
    with_pts = np.unique(o["k"])

    def fit(k: int, Fk: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """For candidate orientations Fk (n, 3, 3) at knot k: the best wrist-grid index and its capped cost."""
        sel = o["k"] == k
        X = pw[k] + np.einsum("sij,gjk,pk->sgpi", Fk, WGg, o["m"][sel] - cn.c)
        err = np.sum((cam.project(X) - o["uv"][sel]) ** 2, axis=-1) / 15.0 ** 2
        cost = np.sum(np.minimum(err, 36.0), axis=-1)
        return np.argmin(cost, axis=1), np.min(cost, axis=1)

    rel = np.broadcast_to(np.eye(3), (K - 1, 3, 3)).copy()
    if hit.gy is not None:
        g = hit.gy
        dR, _ = preintegrate_jac(g["track"], g["ta"], g["tb"], g["side"], np.zeros(7))
        rel[g["j"]] = cn.M0 @ dR @ cn.M0.T
        chain = np.zeros((K, 3, 3))
        chain[0] = np.eye(3)
        for k in range(K - 1):
            chain[k + 1] = chain[k] @ rel[k]
        anchors = with_pts[::max(1, len(with_pts) // 9)]
        Fref = np.concatenate([Fs[k] @ chain[k].T for k in anchors])  # candidates for the forearm at knot 0
        total = np.zeros(len(Fref))
        for k in with_pts[::4]:
            Fk = Fref @ chain[k]
            total += fit(int(k), Fk)[1]
            elbow = cam.project(pw[k] - cn.Lf * Fk[:, :, 0])
            total += np.minimum(np.sum((elbow - el[k]) ** 2, axis=-1) / 15.0 ** 2, 36.0)
        chosen = []
        for cand in np.argsort(total):
            if all(so3.angle_between(Fref[cand], Fref[c]) > 45 * DEG for c in chosen):
                chosen.append(int(cand))
            if len(chosen) > rank:
                break
        if len(chosen) <= rank:
            return False
        F = Fref[chosen[rank]] @ chain
    else:
        emit = np.zeros((K, ns))
        for k in with_pts:
            emit[k] = fit(int(k), Fs[k])[1]
        back = np.zeros((K, ns), int)
        score = emit[0].copy()
        for k in range(K - 1):
            tr = np.einsum("sij,tij->st", Fs[k], Fs[k + 1])
            ang = np.arccos(np.clip((tr - 1.0) / 2.0, -1.0, 1.0))
            total = score[:, None] + (ang / (10.0 * DEG)) ** 2
            back[k + 1] = np.argmin(total, axis=0)
            score = total[back[k + 1], np.arange(ns)] + emit[k + 1]
        chosen = []
        for cand in np.argsort(score):
            if all(so3.angle_between(Fs[-1, cand], Fs[-1, c]) > 45 * DEG for c in chosen):
                chosen.append(int(cand))
            if len(chosen) > rank:
                break
        if len(chosen) <= rank:
            return False
        path = np.zeros(K, int)
        path[-1] = chosen[rank]
        for k in range(K - 1, 0, -1):
            path[k - 1] = back[k, path[k]]
        F = Fs[np.arange(K), path]
    hit.F = F.copy()
    hit.x[:] = 0.0
    wg = np.zeros((K, 2))
    for k in with_pts:
        wg[k] = grid[fit(int(k), F[k][None])[0][0]]
    has = np.isin(np.arange(K), with_pts)
    kern = np.ones(5) / 5.0
    for i in range(2):
        col = np.interp(np.arange(K), np.nonzero(has)[0], wg[has, i]) if has.any() else np.zeros(K)
        hit.x[:, 9 + i] = np.convolve(np.pad(col, 2, mode="edge"), kern, mode="valid")
    hit.x[:, 15:18] = pw
    dt = np.maximum(np.diff(hit.t), 1e-4)
    rate = so3.log(_T(hit.F[:-1]) @ hit.F[1:]) / dt[:, None]
    hit.x[:-1, 3:6], hit.x[-1, 3:6] = rate, rate[-1]
    for c0, d in ((9, 2), (15, 3)):
        diff = np.diff(hit.x[:, c0:c0 + d], axis=0) / dt[:, None]
        hit.x[:-1, c0 + d:c0 + 2 * d], hit.x[-1, c0 + d:c0 + 2 * d] = diff, diff[-1]
    hit.x[hit.kc, 3:9] = hit.x[hit.kc - 1, 3:9]
    hit.b, hit.dt = np.zeros(3), 0.0
    return True


def _start(hit: Hit, cn: Consts, prior: SharedPrior, loose: Config, tries: int = 4) -> float:
    """Start one swing and solve it loosely on its own. A fit far worse than the noise allows means the search
    took a wrong branch (a mirror pose), so the next-best starts are tried and the best fit is kept."""
    best = None
    for rank in range(tries):
        if not initialise(hit, cn, loose, rank):
            break
        _, sol = solve([hit], cn, prior, loose, True, max_iter=8)
        n_data = sol.parts[0][2][2]["_smooth"].start
        if best is None or sol.cost < best[0]:
            best = (sol.cost, hit.snapshot())
        if sol.cost < 2.0 * n_data:
            break
    hit.restore(best[1])
    return best[0]


# ---- read-offs ---------------------------------------------------------------------------------------------

@dataclass
class ReadOff:
    """What the estimator says about one hit at contact. Report only. PREDICTED for a real swing, MOCK for a made-up one."""

    hit_id: str
    face: np.ndarray  # face_open_deg, face_side_deg
    face_cov: np.ndarray  # 2x2, degrees^2 (camera, watch, constants and the contact time's doubt)
    face_cov_hit: np.ndarray  # the part that would remain if the session constants were known exactly
    v_head: np.ndarray  # the string centre's velocity (m/s, court axes)
    v_head_cov: np.ndarray
    shaft: np.ndarray  # unit vector along the shaft, butt to tip
    shaft_cov: np.ndarray
    R: np.ndarray  # the racket's orientation at contact
    centre: np.ndarray  # the string centre's position
    pose_cov: np.ndarray  # 6x6: [the racket's own small turn (rad), string centre position (m)]
    omega_racket: np.ndarray  # the racket's turning rate in its own frame (rad/s)
    clipped_fraction_50ms: float
    clipped: bool
    clock_offset: float
    label: str = "MOCK"
    report_only: bool = True

    @property
    def face_sd(self) -> np.ndarray:
        return np.sqrt(np.diag(self.face_cov))


def _contact_values(F, x, cn: Consts, model: RacketModel, hand: str) -> np.ndarray:
    """[face (2), v_head (3), shaft (3), centre (3), omega_racket (3), R (9)] from one knot's state."""
    Sw = np.array([0.0, x[9], x[10]])
    W = so3.exp(Sw)
    R = F @ W @ cn.G
    om_r = (W @ cn.G).T @ x[3:6] + cn.G.T @ so3.jr(Sw)[:, 1:3] @ x[11:13]
    mc = model.point("string_centre") - cn.c
    v = x[18:21] + R @ np.cross(om_r, mc)
    return np.concatenate([face_angles(R[:, 2], hand), v, R[:, 0], x[15:18] + R @ mc, om_r, R.ravel()])


def read_off(hit: Hit, cn: Consts, sol: Solve, index: int, cfg: Config) -> ReadOff:
    """The contact read-offs of one hit with their covariances (Laplace, delta method)."""
    lu, Y, _ = sol.parts[index]
    k = hit.kc
    sel = np.arange(NK * k, NK * k + NK)
    E = np.zeros((hit.n, NK))
    E[sel, np.arange(NK)] = 1.0
    Hinv = lu.solve(E)[sel]
    Ys = Y[sel]
    cov_hit = Hinv
    cov = np.zeros((NK + NC, NK + NC))
    cov[:NK, :NK] = Hinv + Ys @ sol.cov_c @ Ys.T
    cov[:NK, NK:] = -Ys @ sol.cov_c
    cov[NK:, :NK] = cov[:NK, NK:].T
    cov[NK:, NK:] = sol.cov_c
    hand = hit.data.hand
    F0, x0 = hit.F[k], hit.x[k].copy()
    base = _contact_values(F0, x0, cn, hit.model, hand)

    def value(d: np.ndarray) -> np.ndarray:
        x = x0.copy()
        x[3:] += d[3:NK]
        return _contact_values(F0 @ so3.exp(d[:3]), x, cn.retract(d[NK:]), hit.model, hand)

    J = np.zeros((len(base), NK + NC))
    for i in range(NK + NC):
        d = np.zeros(NK + NC)
        h = 1e-6
        d[i] = h
        J[:, i] = (value(d) - value(-d)) / (2 * h)
    R = base[14:23].reshape(3, 3)
    # the racket's own small turn, from the change of R: vee(R^T dR)
    Jrot = np.stack([0.5 * (np.einsum("ij,ijk->k", R[:, [2]] * 1.0, J[14:23].reshape(3, 3, -1)[:, [1]]) -
                            np.einsum("ij,ijk->k", R[:, [1]] * 1.0, J[14:23].reshape(3, 3, -1)[:, [2]])),
                     0.5 * (np.einsum("ij,ijk->k", R[:, [0]] * 1.0, J[14:23].reshape(3, 3, -1)[:, [2]]) -
                            np.einsum("ij,ijk->k", R[:, [2]] * 1.0, J[14:23].reshape(3, 3, -1)[:, [0]])),
                     0.5 * (np.einsum("ij,ijk->k", R[:, [1]] * 1.0, J[14:23].reshape(3, 3, -1)[:, [0]]) -
                            np.einsum("ij,ijk->k", R[:, [0]] * 1.0, J[14:23].reshape(3, 3, -1)[:, [1]]))])
    C = J @ cov @ J.T
    Jh = J[:, :NK]
    C_hit = Jh @ cov_hit @ Jh.T
    # the contact time itself is only known to about half a millisecond: everything turning at contact inherits it
    om_r = base[11:14]
    n_rate = face_angles_jacobian(R[:, 2], hand) @ (R @ np.cross(om_r, EZ))
    s_rate = R @ np.cross(om_r, EX)
    tc2 = cfg.sd_contact ** 2
    face_cov = C[0:2, 0:2] + tc2 * np.outer(n_rate, n_rate)
    face_cov_hit = C_hit[0:2, 0:2] + tc2 * np.outer(n_rate, n_rate)
    Jp = np.vstack([Jrot, J[8:11]])
    pose_cov = Jp @ cov @ Jp.T
    pose_cov[:3, :3] += tc2 * np.outer(om_r, om_r)
    pose_cov[3:, 3:] += tc2 * np.outer(base[2:5], base[2:5])
    return ReadOff(hit_id=hit.data.hit_id, face=base[0:2], face_cov=face_cov, face_cov_hit=face_cov_hit,
                   v_head=base[2:5], v_head_cov=C[2:5, 2:5], shaft=base[5:8],
                   shaft_cov=C[5:8, 5:8] + tc2 * np.outer(s_rate, s_rate), R=R, centre=base[8:11], pose_cov=pose_cov,
                   omega_racket=om_r, clipped_fraction_50ms=hit.clipped_fraction, clipped=hit.clipped_fraction > 0.0,
                   clock_offset=hit.dt, label=hit.data.label)


# ---- the motion prior's strength, learned from the swings themselves (EM) ------------------------------------

def _block_inverse(H: np.ndarray, K: int) -> np.ndarray:
    """The diagonal and first off-diagonal blocks of the inverse of a block-tridiagonal matrix (blocks of 24)."""
    S = np.zeros_like(H)
    Dinv = []
    D = H[:NK, :NK].copy()
    for k in range(K):
        if k:
            a = slice(NK * (k - 1), NK * k)
            b = slice(NK * k, NK * (k + 1))
            D = H[b, b] - H[b, a] @ Dinv[-1] @ H[a, b]
        Dinv.append(np.linalg.inv(D))
    last = slice(NK * (K - 1), NK * K)
    S[last, last] = Dinv[-1]
    for k in range(K - 2, -1, -1):
        a, b = slice(NK * k, NK * (k + 1)), slice(NK * (k + 1), NK * (k + 2))
        U = Dinv[k] @ H[a, b]
        S[a, b] = -U @ S[b, b]
        S[b, a] = S[a, b].T
        S[a, a] = Dinv[k] + U @ S[b, b] @ U.T
    return S


def em_factors(hits: list[Hit], cn: Consts, prior: SharedPrior, cfg: Config) -> dict[str, float]:
    """By how much each motion prior's jerk density should be multiplied: the mean expected squared whitened error."""
    tot = {"prior_F": [0.0, 0], "prior_w": [0.0, 0], "prior_p": [0.0, 0]}
    for h in hits:
        r, J, _, groups = linearise(h, cn, cfg)
        n = NK * h.K
        Jk = J[:, :n]
        S = _block_inverse((Jk.T @ Jk).toarray() + 1e-9 * np.eye(n), h.K)
        for name in tot:
            rows = groups[name]
            Jg = Jk[rows]
            extra = np.asarray(Jg.multiply(Jg @ S).sum(axis=1)).ravel()
            tot[name][0] += float(np.sum(r[rows] ** 2 + extra))
            tot[name][1] += rows.stop - rows.start
    return {k: v[0] / max(v[1], 1) for k, v in tot.items()}


# ---- the public calls --------------------------------------------------------------------------------------

@dataclass
class SessionResult:
    consts: Consts
    cov_consts: np.ndarray
    config: Config  # with the learned motion-prior strengths
    readoffs: list[ReadOff]
    hits: list[Hit]
    cost: float
    iterations: int
    converged: bool
    seconds: float = 0.0
    label: str = "MOCK"
    report_only: bool = True

    def as_prior(self) -> SharedPrior:
        return SharedPrior(mean=self.consts, info=np.linalg.inv(self.cov_consts))


def estimate_session(datas: list[SwingData], model: RacketModel | None = None, cfg: Config | None = None,
                     prior: SharedPrior | None = None, em_hits: int = 4, em_rounds: int = 2,
                     learn_prior: bool = True) -> SessionResult:
    """Solve a session's swings together: the grip, the mounting and the other constants are shared.

    The motion prior's strengths are learned first from a few swings (EM), then every swing is solved with
    the constants. Give `prior` (from an earlier SessionResult.as_prior()) to hold a session's constants
    while solving new hits.
    """
    import time

    t0 = time.perf_counter()
    model, cfg = model or RacketModel(), cfg or Config()
    if not datas:
        raise SwingError("no swings were given")
    prior = prior or default_prior(cfg)
    cn = Consts(G=prior.mean.G.copy(), mu=prior.mean.mu.copy(), s=prior.mean.s.copy(), c=prior.mean.c.copy(),
                Lf=prior.mean.Lf, M0=prior.mean.M0)
    hits = [Hit(d, model, cfg) for d in datas]
    loose = replace(cfg, q_F=cfg.q_F * 100, q_w=cfg.q_w * 100, q_p=cfg.q_p * 100)
    for h in hits:
        _start(h, cn, prior, loose)  # each swing alone first, constants at their starting values
    if learn_prior:
        sub = hits[:max(1, min(em_hits, len(hits)))]
        for _ in range(em_rounds):
            cn, _ = solve(sub, cn, prior, cfg, max_iter=12)
            f = em_factors(sub, cn, prior, cfg)
            cfg = replace(cfg, q_F=cfg.q_F * f["prior_F"], q_w=cfg.q_w * f["prior_w"], q_p=cfg.q_p * f["prior_p"])
    cn, sol = solve(hits, cn, prior, cfg)
    outs = [read_off(h, cn, sol, i, cfg) for i, h in enumerate(hits)]
    return SessionResult(consts=cn, cov_consts=sol.cov_c, config=cfg, readoffs=outs, hits=hits, cost=sol.cost,
                         iterations=sol.iterations, converged=sol.converged, seconds=time.perf_counter() - t0,
                         label=datas[0].label)


def estimate_hit(data: SwingData, session: SessionResult, model: RacketModel | None = None) -> ReadOff:
    """One new hit, with the session's constants held (as a prior with their covariance)."""
    res = estimate_session([data], model, session.config, session.as_prior(), learn_prior=False)
    return res.readoffs[0]


__all__ = ["Config", "Consts", "Hit", "ReadOff", "SessionResult", "SharedPrior", "Solve", "SwingError",
           "default_consts", "default_prior", "em_factors", "estimate_hit", "estimate_session", "initialise",
           "linearise", "read_off", "solve"]
