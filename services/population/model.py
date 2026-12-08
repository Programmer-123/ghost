"""The population model: every player's coefficients drawn round a shared mean, fitted by EM. Owner: aryan.

One outcome at a time, on standardised features x (a leading 1 for the intercept) and a standardised outcome y:

    player p:        y = x . theta_p + e,              e ~ N(0, s_p^2)
    across players:  theta_p = W z_p + u_p,            u_p ~ N(0, Sigma_u),  Sigma_u = diag(tau^2)

z_p holds what is known about the player before any hit: a 1, then (optionally) standardised body metrics.
The column for the 1 is a plain unknown (a fixed effect). The body-metric columns of W may be fitted the same
way (shrink=False, plain maximum likelihood, needs many more players than columns) or shrunk (the default):

    W[j, m] ~ N(0, omega_m^2) for body metric m, one width omega_m per metric, fitted with everything else

so a metric that explains nothing is pulled to zero instead of being fitted to noise. With six metrics and ten
players plain maximum likelihood has almost as many unknowns per coefficient as players; the shrunk fit is the
only one that makes sense there.

EM (fit): the hidden numbers are every player's theta_p (and the shrunk columns of W). The E step is exact and
works on each player's sums (x'x, x'y, y'y), so it costs the same for 10 hits or 10,000. The M step is closed
form. The marginal log-likelihood is computed at every step and never goes down (PopulationFit.max_decrease).
accelerate=True is the fast fit: before every step W is set to its exact best value for the current variances
(generalised least squares; this form of EM is known as ECME), and the variances jump ahead along the EM path
(SQUAREM), falling back to the plain step whenever a jump would lower the likelihood. Both moves can only
raise the likelihood, so the trace still never goes down, and both fits climb to the same answer.

A new player (prior_for, posterior): the prior is N(W z_new, Sigma_u + the uncertainty of W z_new itself), and
after their own n hits the conjugate normal posterior. Their own noise is not known in advance, so it gets a
scaled inverse chi-squared prior fitted to the other players' noise (noise_prior) and is updated from the
player's own residuals in a few passes. predictive() gives the Student-t range for one new ball.

Everything here is arrays in, arrays out. Leading batch axes are allowed on every array (the power simulation
fits all its leave-one-player-out folds in one call).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy import special
from scipy import stats as sps

NU_MAX = 1.0e4  # "the players' noise is all the same": the noise prior is then as good as a known value
NU_MIN = 2.0
LOG_FLOOR = 1.0e-300
NOISE_PASSES = 2  # passes of (coefficients given noise, noise given residuals) for a new player's posterior


class PopulationError(ValueError):
    """The population model can't be fitted or used on this input; the message says what to change."""


# ---- standardising -------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Scaler:
    """The units the model works in: features and outcome minus a mean, over a spread."""

    x_mean: np.ndarray  # (features,)
    x_sd: np.ndarray
    y_mean: float
    y_sd: float

    @classmethod
    def fit(cls, X: np.ndarray, y: np.ndarray) -> "Scaler":
        X, y = np.asarray(X, float), np.asarray(y, float)
        if X.ndim != 2 or len(X) != len(y) or len(y) < 2:
            raise PopulationError(f"a scaler needs at least two rows of features and outcomes, got {X.shape} and "
                                  f"{y.shape}")
        sd = X.std(axis=0)
        ysd = float(y.std())
        return cls(X.mean(axis=0), np.where(sd > 1e-12, sd, 1.0), float(y.mean()), ysd if ysd > 1e-12 else 1.0)

    def design(self, X: np.ndarray) -> np.ndarray:
        """[1, standardised features], shape (..., features + 1)."""
        Xs = (np.asarray(X, float) - self.x_mean) / self.x_sd
        return np.concatenate([np.ones((*Xs.shape[:-1], 1)), Xs], axis=-1)

    def y(self, y: np.ndarray) -> np.ndarray:
        return (np.asarray(y, float) - self.y_mean) / self.y_sd

    def y_back(self, ys: np.ndarray) -> np.ndarray:
        return np.asarray(ys, float) * self.y_sd + self.y_mean


@dataclass(frozen=True)
class Stats:
    """Each player's sums for one outcome: all the EM needs. Leading batch axes are allowed."""

    n: np.ndarray  # (..., players) hits
    A: np.ndarray  # (..., players, d, d) x'x
    b: np.ndarray  # (..., players, d) x'y
    c: np.ndarray  # (..., players) y'y

    @classmethod
    def from_players(cls, designs: list[np.ndarray], ys: list[np.ndarray]) -> "Stats":
        if not designs or len(designs) != len(ys):
            raise PopulationError("give one design matrix and one outcome vector for each player")
        for D, y in zip(designs, ys):
            if np.ndim(D) != 2 or len(D) != len(y) or len(y) < 1:
                raise PopulationError(f"a player's design {np.shape(D)} and outcomes {np.shape(y)} don't match")
        return cls(n=np.array([len(y) for y in ys], dtype=float),
                   A=np.stack([np.asarray(D, float).T @ np.asarray(D, float) for D in designs]),
                   b=np.stack([np.asarray(D, float).T @ np.asarray(y, float) for D, y in zip(designs, ys)]),
                   c=np.array([float(np.asarray(y, float) @ np.asarray(y, float)) for y in ys]))

    @property
    def players(self) -> int:
        return int(self.A.shape[-3])

    @property
    def d(self) -> int:
        return int(self.A.shape[-1])


# ---- the fitted model ----------------------------------------------------------------------------------

@dataclass
class Params:
    Wf: np.ndarray  # (..., d, fixed columns) the plain-unknown columns of W
    tau2: np.ndarray  # (..., d) the diagonal of Sigma_u
    omega2: np.ndarray  # (..., shrunk columns) the widths of the shrunk columns of W
    s2: np.ndarray  # (..., players) each player's noise variance (all equal when the noise is shared)


@dataclass
class PopulationFit:
    """What fit() returns. W, tau2 and noise2 are the model; the rest says how the fit went."""

    W: np.ndarray  # (..., d, q) in the caller's column order; shrunk columns are their posterior means
    tau2: np.ndarray  # (..., d)
    noise2: np.ndarray  # (..., players)
    omega2: np.ndarray  # (..., shrunk columns)
    fixed: tuple[int, ...]  # which columns of z are plain unknowns
    shrunk: tuple[int, ...]  # which are shrunk
    shared_noise: bool
    loglik: np.ndarray  # (...,) the marginal log-likelihood at the answer
    trace: np.ndarray  # (steps, ...) the log-likelihood at every accepted step, in order
    steps: int  # EM steps taken (an accelerated cycle is three)
    converged: np.ndarray  # (...,) bool
    max_decrease: float  # the largest drop between two steps of the trace (0.0 when it never dropped)
    nu0: np.ndarray  # (...,) the noise prior for a new player: degrees of freedom
    s0_2: np.ndarray  # (...,) and scale
    mean_cov: np.ndarray = field(repr=False, default_factory=lambda: np.zeros((0, 0)))  # (..., q*d, q*d), z-major
    theta: np.ndarray = field(repr=False, default_factory=lambda: np.zeros((0, 0)))  # (..., players, d)

    @property
    def Sigma_u(self) -> np.ndarray:
        return np.zeros((*self.tau2.shape, self.tau2.shape[-1])) + np.eye(self.tau2.shape[-1]) * self.tau2[..., None, :]


def _logdet_spd(M: np.ndarray) -> np.ndarray:
    return 2.0 * np.log(np.diagonal(np.linalg.cholesky(M), axis1=-2, axis2=-1)).sum(axis=-1)


def _mv(M: np.ndarray, v: np.ndarray) -> np.ndarray:
    return np.einsum("...ij,...j->...i", M, v)


@dataclass
class _E:
    """One E step: the log-likelihood at the parameters, and what the M step and the prior need."""

    ll: np.ndarray
    Wf: np.ndarray
    uhat: np.ndarray
    cov_u_diag: np.ndarray
    theta: np.ndarray
    rss: np.ndarray
    H: np.ndarray
    Bhat: np.ndarray | None
    Cb_diag: np.ndarray | None


def _henderson(H: np.ndarray, Z: np.ndarray, shrunk: tuple[int, ...],
               omega2: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Henderson's mixed-model equations for vec(W) given the variances, scaled so that a zero width is safe.

    Returns (S, sc): the scaled left-hand side and each unknown's scale, so that the covariance of vec(W) is
    sc * inverse(S) * sc and the best W is sc * solve(S, sc * right-hand side). Index (column of z) * d +
    (coefficient)."""
    d, q = H.shape[-1], Z.shape[-1]
    batch = H.shape[:-3]
    F = np.einsum("...pm,...pn,...pij->...minj", Z, Z, H).reshape(*batch, q * d, q * d)
    sc = np.ones((*batch, q, d))
    prior = np.zeros((q, d))
    for i, m in enumerate(shrunk):
        sc[..., m, :] = np.sqrt(omega2[..., i])[..., None]
        prior[m, :] = 1.0
    sc = sc.reshape(*batch, q * d)
    return F * sc[..., :, None] * sc[..., None, :] + np.diag(prior.reshape(q * d)), sc


def _e_step(st: Stats, Zf: np.ndarray, Zr: np.ndarray, par: Params, profile: bool = False) -> _E:
    """The exact E step. profile=True first sets the unshrunk columns of W to their best value for these
    variances (generalised least squares), which is what the fast fit does at every step."""
    d, k, qf = st.d, Zr.shape[-1], Zf.shape[-1]
    Dt = np.sqrt(par.tau2)
    scale = Dt[..., None, :, None] * Dt[..., None, None, :]
    s2 = par.s2[..., None, None]
    M = np.eye(d) + st.A * scale / s2
    V = np.linalg.inv(M) * scale  # each player's posterior covariance of theta_p, given W
    G = V @ st.A / s2  # how far the data pull theta_p away from its prior mean
    H = (st.A - st.A @ G) / s2  # x' C^-1 x, with C the covariance of the player's hits given W
    Wf = par.Wf
    if profile:
        Zall = np.concatenate([Zf, Zr], axis=-1)
        hy = (st.b - _mv(st.A, _mv(V, st.b)) / par.s2[..., None]) / par.s2[..., None]  # x' C^-1 y
        S, sc = _henderson(H, Zall, tuple(range(qf, qf + k)), par.omega2)
        rhs = np.einsum("...pm,...pi->...mi", Zall, hy).reshape(sc.shape) * sc
        sol = np.linalg.solve(S, rhs[..., None])[..., 0] * sc
        Wf = np.swapaxes(sol[..., :qf * d].reshape(*sol.shape[:-1], qf, d), -1, -2)
    mf = np.einsum("...pq,...dq->...pd", Zf, Wf)
    Amf = _mv(st.A, mf)
    g = st.b - Amf  # x'(y - x mf)
    rr = st.c - 2.0 * (mf * st.b).sum(-1) + (mf * Amf).sum(-1)
    Vg = _mv(V, g) / par.s2[..., None]
    ll = -0.5 * (st.n * np.log(2.0 * np.pi * par.s2) + _logdet_spd(M) + (rr - (g * Vg).sum(-1)) / par.s2).sum(-1)
    if not k:
        theta = mf + Vg
        Ath = _mv(st.A, theta)
        rss = st.c - 2.0 * (theta * st.b).sum(-1) + (theta * Ath).sum(-1) + (st.A * V).sum((-1, -2))
        return _E(ll, Wf, Vg, np.diagonal(V, axis1=-2, axis2=-1), theta, rss, H, None, None)
    batch = ll.shape
    hv = (g - _mv(st.A, Vg)) / par.s2[..., None]  # x' C^-1 (y - x mf)
    Q0 = np.einsum("...pm,...pn,...pij->...minj", Zr, Zr, H).reshape(*batch, k * d, k * d)
    h = np.einsum("...pm,...pi->...mi", Zr, hv).reshape(*batch, k * d)
    gam = np.sqrt(np.repeat(par.omega2, d, axis=-1))
    gg = gam[..., :, None] * gam[..., None, :]
    Mb = np.eye(k * d) + Q0 * gg
    Cb = np.linalg.inv(Mb) * gg  # posterior covariance of the shrunk columns of W
    bhat = _mv(Cb, h)
    ll = ll - 0.5 * _logdet_spd(Mb) + 0.5 * (h * bhat).sum(-1)
    Bhat = bhat.reshape(*batch, k, d)
    Zb = np.einsum("...pm,...mj->...pj", Zr, Bhat)
    uhat = Vg - _mv(G, Zb)
    S = np.einsum("...pm,...pn,...minj->...pij", Zr, Zr, Cb.reshape(*batch, k, d, k, d))
    IG = np.eye(d) - G
    cov_u = V + G @ S @ np.swapaxes(G, -1, -2)
    cov_th = V + IG @ S @ np.swapaxes(IG, -1, -2)
    theta = mf + Zb + uhat
    Ath = _mv(st.A, theta)
    rss = st.c - 2.0 * (theta * st.b).sum(-1) + (theta * Ath).sum(-1) + (st.A * cov_th).sum((-1, -2))
    return _E(ll, Wf, uhat, np.diagonal(cov_u, axis1=-2, axis2=-1), theta, rss, H, Bhat,
              np.diagonal(Cb, axis1=-2, axis2=-1).reshape(*batch, k, d))


def _m_step(st: Stats, Zf: np.ndarray, e: _E, omega2: np.ndarray, ZtZ_inv: np.ndarray, shared_noise: bool) -> Params:
    """The exact M step. (After a profiled E step the change in W it computes is zero: W is already best.)"""
    dW = np.einsum("...pd,...pq->...dq", e.uhat, Zf) @ ZtZ_inv
    resid = e.uhat - np.einsum("...pq,...dq->...pd", Zf, dW)
    tau2 = (resid ** 2 + e.cov_u_diag).mean(axis=-2)
    rss = np.maximum(e.rss, 0.0)
    if shared_noise:
        s2 = np.broadcast_to((rss.sum(-1) / st.n.sum(-1))[..., None], rss.shape).copy()
    else:
        s2 = rss / st.n
    s2 = np.maximum(s2, 1e-12)
    if e.Bhat is not None:
        omega2 = (e.Bhat ** 2 + e.Cb_diag).mean(axis=-1)
    return Params(e.Wf + dW, tau2, omega2, s2)


def _pack(par: Params, shared_noise: bool) -> np.ndarray:
    """The variances as one vector of logs (what the fast fit jumps ahead in)."""
    s = par.s2[..., :1] if shared_noise else par.s2
    return np.concatenate([np.log(np.maximum(par.tau2, LOG_FLOOR)), np.log(np.maximum(par.omega2, LOG_FLOOR)),
                           np.log(np.maximum(s, LOG_FLOOR))], axis=-1)


def _unpack(v: np.ndarray, like: Params, shared_noise: bool) -> Params:
    d, k, P = like.tau2.shape[-1], like.omega2.shape[-1], like.s2.shape[-1]
    with np.errstate(over="ignore", under="ignore"):
        tau2 = np.exp(v[..., :d])
        omega2 = np.exp(v[..., d:d + k])
        s = np.exp(v[..., d + k:])
    s2 = np.broadcast_to(s, (*v.shape[:-1], P)).copy() if shared_noise else s
    return Params(like.Wf, tau2, omega2, s2)


def _initial(st: Stats, Zf: np.ndarray, k: int, ZtZ_inv: np.ndarray, shared_noise: bool) -> Params:
    """A start from each player's own lightly ridged fit: W from regressing those on z, tau2 from what is left."""
    d = st.d
    lam = 1e-3 * np.trace(st.A, axis1=-2, axis2=-1)[..., None, None] / d + 1e-9
    th = np.linalg.solve(st.A + lam * np.eye(d), st.b[..., None])[..., 0]
    Wf = np.einsum("...pd,...pq->...dq", th, Zf) @ ZtZ_inv
    resid = th - np.einsum("...pq,...dq->...pd", Zf, Wf)
    tau2 = np.maximum((resid ** 2).mean(axis=-2), 1e-6)
    rss = np.maximum(st.c - 2.0 * (th * st.b).sum(-1) + (th * _mv(st.A, th)).sum(-1), 0.0)
    scale = np.maximum(st.c / st.n, 1e-12)
    s2 = np.maximum(rss / st.n, 1e-4 * scale)
    if shared_noise:
        s2 = np.broadcast_to((rss.sum(-1) / st.n.sum(-1))[..., None], s2.shape).copy()
        s2 = np.maximum(s2, 1e-4 * scale.mean(-1, keepdims=True))
    omega2 = np.broadcast_to(0.5 * tau2.mean(-1, keepdims=True), (*tau2.shape[:-1], k)).copy()
    return Params(Wf, tau2, omega2, s2)


def _columns(q: int, shrink: bool | tuple[int, ...]) -> tuple[tuple[int, ...], tuple[int, ...]]:
    if shrink is True:
        shrunk = tuple(range(1, q))
    elif shrink is False:
        shrunk = ()
    else:
        shrunk = tuple(sorted({int(i) for i in shrink}))
        if any(i <= 0 or i >= q for i in shrunk):
            raise PopulationError(f"shrink names columns {shrunk} of z, but only columns 1 to {q - 1} can be shrunk "
                                  "(column 0 is the 1 every player has)")
    return tuple(i for i in range(q) if i not in shrunk), shrunk


def fit(st: Stats, Z: np.ndarray | None = None, *, shrink: bool | tuple[int, ...] = True, shared_noise: bool = False,
        accelerate: bool = False, tol: float = 1e-9, max_steps: int = 3000,
        init: Params | None = None) -> PopulationFit:
    """Fit W, Sigma_u and the noise by EM on all players' hits at once (see the module docstring).

    st: every player's sums for one outcome (Stats.from_players). Z: (players, q) what is known about each
    player, column 0 all ones (default: just that column, so W is the mean coefficient vector).
    shrink: True shrinks every column but the first; False fits all of them by plain maximum likelihood;
    a tuple names the shrunk columns. accelerate: the fast fit (same answer, far fewer steps).
    tol: stop when one step gains less than tol * (1 + |log-likelihood|). init: parameters to start from.
    """
    P, d = st.players, st.d
    Z = np.ones((P, 1)) if Z is None else np.asarray(Z, float)
    if Z.shape[-2] != P:
        raise PopulationError(f"z has {Z.shape[-2]} rows but there are {P} players")
    if not np.allclose(Z[..., 0], 1.0):
        raise PopulationError("column 0 of z must be 1 for every player (the shared mean)")
    if np.any(st.n < 1):
        raise PopulationError("every player needs at least one hit")
    q = Z.shape[-1]
    fixed, shrunk = _columns(q, shrink)
    Zf, Zr = Z[..., list(fixed)], Z[..., list(shrunk)]
    ZtZ = np.einsum("...pq,...pr->...qr", Zf, Zf)
    if np.any(np.linalg.eigvalsh(ZtZ)[..., 0] < 1e-9 * np.trace(ZtZ, axis1=-2, axis2=-1)):
        raise PopulationError(f"{len(fixed)} unshrunk columns of z can't be told apart with {P} players: use "
                              "shrink=True, or drop columns")
    ZtZ_inv = np.linalg.inv(ZtZ)
    par = init if init is not None else _initial(st, Zf, len(shrunk), ZtZ_inv, shared_noise)

    def step(p: Params) -> tuple[Params, np.ndarray]:
        e = _e_step(st, Zf, Zr, p, profile=accelerate)
        return _m_step(st, Zf, e, p.omega2, ZtZ_inv, shared_noise), e.ll

    def small(gain: np.ndarray, ll: np.ndarray) -> np.ndarray:
        return gain < tol * (1.0 + np.abs(ll))

    trace: list[np.ndarray] = []
    steps = 0
    done = None
    try:
        while steps < max_steps:
            p1, ll0 = step(par)
            steps += 1
            trace.append(ll0)
            if len(trace) > 1 and np.all(done := small(ll0 - trace[-2], ll0)):
                par = p1
                break
            if not accelerate:
                par = p1
                continue
            p2, ll1 = step(p1)
            steps += 1
            trace.append(ll1)
            if np.all(done := small(ll1 - ll0, ll1)):
                par = p2
                break
            # SQUAREM: from three points on the EM path, jump to where the path seems to be heading
            v0, v1, v2 = _pack(par, shared_noise), _pack(p1, shared_noise), _pack(p2, shared_noise)
            r, v = v1 - v0, v2 - 2.0 * v1 + v0
            vn = np.sqrt((v ** 2).sum(-1, keepdims=True))
            alpha = -np.sqrt((r ** 2).sum(-1, keepdims=True)) / np.where(vn > 0, vn, 1.0)
            alpha = np.minimum(np.where(vn > 0, alpha, -1.0), -1.0)
            with np.errstate(all="ignore"):
                try:
                    pj, llj = step(_unpack(v0 - 2.0 * alpha * r + alpha ** 2 * v, par, shared_noise))
                    vj = _pack(pj, shared_noise)
                    ok = np.isfinite(llj) & (llj >= ll1) & np.isfinite(vj).all(-1)
                except np.linalg.LinAlgError:
                    vj, ok = v2, np.zeros(ll1.shape, dtype=bool)
            steps += 1
            # the jump is kept only where it did not lower the likelihood (pj is one EM step beyond it)
            par = _unpack(np.where(ok[..., None], vj, v2), p2, shared_noise)
        e = _e_step(st, Zf, Zr, par, profile=accelerate)
    except np.linalg.LinAlgError as err:
        raise PopulationError("the fit broke down: some coefficient can't be told apart from another in these "
                              f"players' hits ({err}). Give each player more varied hits, or fewer features") from err
    trace.append(e.ll)
    tr = np.array(trace)
    drops = np.diff(tr, axis=0)
    converged = np.zeros(e.ll.shape, dtype=bool) if done is None else np.asarray(done)
    W = np.zeros((*e.ll.shape, d, q))
    W[..., list(fixed)] = e.Wf
    if shrunk:
        W[..., list(shrunk)] = np.swapaxes(e.Bhat, -1, -2)
    nu0, s0_2 = noise_prior(par.s2, st.n, d, shared_noise)
    return PopulationFit(W=W, tau2=par.tau2, noise2=par.s2, omega2=par.omega2, fixed=fixed, shrunk=shrunk,
                         shared_noise=shared_noise, loglik=e.ll, trace=tr, steps=steps, converged=converged,
                         max_decrease=float(max(0.0, -drops.min())) if drops.size else 0.0, nu0=nu0, s0_2=s0_2,
                         mean_cov=_mean_cov(e.H, Z, shrunk, par.omega2), theta=e.theta)


def _mean_cov(H: np.ndarray, Z: np.ndarray, shrunk: tuple[int, ...], omega2: np.ndarray) -> np.ndarray:
    """The covariance of vec(W) given the variances: what the other players' data leave unknown about W."""
    S, sc = _henderson(H, Z, shrunk, omega2)
    try:
        K = np.linalg.inv(S)
    except np.linalg.LinAlgError:
        K = np.linalg.pinv(S)
    return K * sc[..., :, None] * sc[..., None, :]


def loglik(st: Stats, Z: np.ndarray | None, W: np.ndarray, tau2: np.ndarray, noise2: np.ndarray,
           omega2: np.ndarray | None = None, shrunk: tuple[int, ...] = ()) -> np.ndarray:
    """The marginal log-likelihood at given parameters (the shrunk columns of W are integrated out, so their
    entries in W are ignored)."""
    Z = np.ones((st.players, 1)) if Z is None else np.asarray(Z, float)
    fixed = tuple(i for i in range(Z.shape[-1]) if i not in shrunk)
    par = Params(np.asarray(W, float)[..., list(fixed)], np.asarray(tau2, float),
                 np.zeros(0) if omega2 is None else np.asarray(omega2, float), np.asarray(noise2, float))
    return _e_step(st, Z[..., list(fixed)], Z[..., list(shrunk)], par).ll


# ---- the noise a new player starts with ------------------------------------------------------------------

def match_noise(centre: np.ndarray, spread: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(degrees of freedom, scale) of the scaled inverse chi-squared whose log has this mean and variance."""
    centre, spread = np.asarray(centre, float), np.asarray(spread, float)
    v = np.maximum(spread, 1e-8)
    x = (1.0 + np.sqrt(1.0 + 2.0 * v)) / (2.0 * v)  # trigamma(x) is close to 1/x + 1/(2 x^2): the start
    for _ in range(6):  # Newton steps make trigamma(x) = v exact
        x = np.maximum(x - (special.polygamma(1, x) - v) / special.polygamma(2, x), 1e-3)
    nu = np.where(spread > 1e-8, np.clip(2.0 * x, NU_MIN, NU_MAX), NU_MAX)
    return nu, np.exp(centre + special.digamma(nu / 2.0) - np.log(nu / 2.0))


def noise_prior(s2: np.ndarray, n: np.ndarray, d: int, shared_noise: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """(degrees of freedom, scale) of a scaled inverse chi-squared prior for a new player's noise variance,
    matched to the fitted players' log noise: its mean, and its spread beyond what estimating each from n hits
    explains. A shared noise gives NU_MAX (as good as known); fewer than three players give NU_MIN (two
    players say next to nothing about how much noise varies)."""
    s2, n = np.asarray(s2, float), np.asarray(n, float)
    logs = np.log(s2)
    centre = logs.mean(-1)
    if shared_noise:
        return match_noise(centre, np.zeros(centre.shape))
    if s2.shape[-1] < 3:
        return match_noise(centre, np.full(centre.shape, 10.0))
    return match_noise(centre, logs.var(-1, ddof=1) - (2.0 / np.maximum(n - d, 1.0)).mean(-1))


# ---- a new player ------------------------------------------------------------------------------------------

def prior_for(f: PopulationFit, z_new: np.ndarray | None = None,
              mean_uncertainty: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """(mean, covariance) of a new player's coefficients before any of their own hits: N(W z, Sigma_u), plus
    (by default) what the other players leave unknown about W z itself. z_new: (q,) with z_new[0] = 1."""
    q, d = f.W.shape[-1], f.W.shape[-2]
    z = np.zeros(q) if z_new is None else np.asarray(z_new, float)
    if z_new is None:
        z[0] = 1.0
    if z.shape[-1] != q:
        raise PopulationError(f"the model was fitted with {q} numbers per player, z_new has {z.shape[-1]}")
    m0 = np.einsum("...dq,...q->...d", f.W, z)
    S0 = f.Sigma_u
    if mean_uncertainty:
        K = f.mean_cov.reshape(*f.mean_cov.shape[:-2], q, d, q, d)
        S0 = S0 + np.einsum("...m,...n,...minj->...ij", z, z, K)
    return m0, 0.5 * (S0 + np.swapaxes(S0, -1, -2))


def posterior(m0: np.ndarray, S0: np.ndarray, A: np.ndarray, b: np.ndarray, c: np.ndarray, n: np.ndarray,
              nu0: np.ndarray, s0_2: np.ndarray,
              passes: int = NOISE_PASSES) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """A new player's coefficients after their own hits: (mean, covariance, noise variance, its degrees of freedom).

    m0, S0: the prior (prior_for). A, b, c, n: the player's own sums (x'x, x'y, y'y, hits), which may all be
    zero. nu0, s0_2: the noise prior (PopulationFit.nu0, .s0_2). Every argument may carry leading batch axes.
    The update is the conjugate normal one for a given noise; the noise is then re-read from the residuals
    (scaled inverse chi-squared) and the update repeated, `passes` times in all.
    """
    m0, S0, A, b = (np.asarray(v, float) for v in (m0, S0, A, b))
    c, n, nu0, s0_2 = (np.asarray(v, float) for v in (c, n, nu0, s0_2))
    d = m0.shape[-1]
    e, Q = np.linalg.eigh(S0)
    L = Q * np.sqrt(np.maximum(e, 0.0))[..., None, :]  # S0 = L L', fine when S0 is singular
    Lt = np.swapaxes(L, -1, -2)
    LAL = Lt @ A @ L
    g = b - _mv(A, m0)
    rr = c - 2.0 * (m0 * b).sum(-1) + (m0 * _mv(A, m0)).sum(-1)
    nu = nu0 + n
    s2 = np.broadcast_to(s0_2, np.broadcast_shapes(s0_2.shape, n.shape)).astype(float)
    m, V = m0, S0
    for _ in range(max(1, int(passes))):
        V = L @ np.linalg.inv(np.eye(d) + LAL / s2[..., None, None]) @ Lt
        dm = _mv(V, g) / s2[..., None]
        m = m0 + dm
        rss = rr - 2.0 * (dm * g).sum(-1) + (dm * _mv(A, dm)).sum(-1) + (A * V).sum((-1, -2))
        s2 = (nu0 * s0_2 + np.maximum(rss, 0.0)) / nu
    return m, V, s2, np.broadcast_to(nu, s2.shape)


def predictive(m: np.ndarray, V: np.ndarray, x: np.ndarray, s2: np.ndarray, nu: np.ndarray,
               level: float = 0.8) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(mean, low, high) for one new ball at each design row x (..., rows, d): a Student-t range that holds
    the coefficients' uncertainty and one ball's noise."""
    x = np.asarray(x, float)
    mean = np.einsum("...rd,...d->...r", x, m)
    var = np.einsum("...rd,...de,...re->...r", x, V, x) + np.asarray(s2, float)[..., None]
    half = sps.t.ppf(0.5 + level / 2.0, np.asarray(nu, float))[..., None] * np.sqrt(np.maximum(var, 0.0))
    return mean, mean - half, mean + half


# ---- checks with a known answer --------------------------------------------------------------------------

def oneway_ml(Y: np.ndarray) -> dict[str, float]:
    """The closed-form maximum-likelihood answer for the balanced scalar case: Y[p, i] = theta_p + noise,
    theta_p ~ N(w, tau2), one shared noise variance s2 (one-way random effects, every player n hits)."""
    Y = np.asarray(Y, float)
    P, n = Y.shape
    if P < 2 or n < 2:
        raise PopulationError("the balanced scalar case needs at least two players with two hits each")
    means = Y.mean(axis=1)
    w = float(means.mean())
    ssw = float(((Y - means[:, None]) ** 2).sum())
    ssb = float(n * ((means - w) ** 2).sum())
    s2 = ssw / (P * (n - 1))
    tau2 = ssb / (P * n) - s2 / n
    if tau2 <= 0:  # the boundary: no between-player spread, all the scatter is noise
        tau2, s2 = 0.0, (ssw + ssb) / (P * n)
    lam = s2 + n * tau2
    ll = -0.5 * (P * n * math.log(2 * math.pi) + P * (n - 1) * math.log(s2) + P * math.log(lam) + ssw / s2 + ssb / lam)
    return {"w": w, "tau2": float(tau2), "s2": float(s2), "loglik": float(ll)}


def loglik_direct(designs: list[np.ndarray], ys: list[np.ndarray], Z: np.ndarray, W: np.ndarray, tau2: np.ndarray,
                  noise2: np.ndarray, omega2: np.ndarray | None = None, shrunk: tuple[int, ...] = ()) -> float:
    """The same marginal log-likelihood the slow way, from the full covariance of every hit of every player.
    Only for checking the fast one on small made-up data."""
    Z = np.asarray(Z, float)
    d = designs[0].shape[1]
    n = [len(y) for y in ys]
    N, off = sum(n), np.concatenate([[0], np.cumsum([len(y) for y in ys])])
    mean, C = np.zeros(N), np.zeros((N, N))
    fixed = [i for i in range(Z.shape[1]) if i not in shrunk]
    for p, (D, _y) in enumerate(zip(designs, ys)):
        sl = slice(off[p], off[p + 1])
        mean[sl] = D @ (np.asarray(W, float)[:, fixed] @ Z[p, fixed])
        C[sl, sl] = D @ np.diag(tau2) @ D.T + noise2[p] * np.eye(n[p])
    for i, m in enumerate(shrunk):  # a shrunk column couples the players: cov = omega^2 z_p z_p' x_p x_p''
        big = np.vstack([Z[p, m] * D for p, D in enumerate(designs)])
        C += float(np.asarray(omega2)[i]) * big @ big.T
    r = np.concatenate(ys) - mean
    sign, logdet = np.linalg.slogdet(C)
    assert sign > 0 and d == len(tau2)
    return float(-0.5 * (N * math.log(2 * math.pi) + logdet + r @ np.linalg.solve(C, r)))


__all__ = ["NOISE_PASSES", "NU_MAX", "NU_MIN", "Params", "PopulationError", "PopulationFit", "Scaler", "Stats", "fit",
           "loglik", "loglik_direct", "match_noise", "noise_prior", "oneway_ml", "posterior", "predictive", "prior_for"]
