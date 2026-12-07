"""The factor model over swings: how one player's swing weights vary together, fitted by EM. Owner: aryan.

Every swing is a weight vector w (basis.py, body.py). Across one player's swings

    w = mu + B z + e,    z ~ N(0, I_q),    e ~ N(0, D),    D = diag(psi)

so w ~ N(mu, Sigma) with Sigma = B B^T + D. B has a few columns (the rank q): each is one way the whole
body changes together from swing to swing. D is what is left over, coordinate by coordinate.

EM (Rubin and Thayer 1982), with M = I + B^T D^-1 B and beta = M^-1 B^T D^-1:

    E step   E[z_i] = beta (w_i - mu),    sum_i E[z_i z_i^T] = n M^-1 + sum_i E[z_i] E[z_i]^T
    M step   B = (sum_i (w_i - mu) E[z_i]^T) (sum_i E[z_i z_i^T])^-1
             psi_j = s_j^2 - (B sum_i E[z_i] (w_ij - mu_j))_j / n

The rank is chosen by held-out likelihood: the swings are split into folds, each fold is scored by a model
fitted on the others, and the rank with the highest total wins. When a swing is scored later (evaluate.py),
its rank is chosen on the other swings only (outer_ranks). Nothing here ever builds the full
(d x d) Sigma: every product goes through B and psi (the Woodbury identity).

The latent place of a swing is z(w) = beta (w - mu). Under the model z(w) ~ N(0, G) with G = I - M^-1, so
d2(w) = z^T G^-1 z is a chi-square with q degrees of freedom. The gate's 90% contour allows for mu and the
spread being estimated from n swings (the classic prediction region):

    contour = q (n + 1) (n - 1) / (n (n - q)) * F_{q, n-q}^-1(0.90)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats

MAX_RANK = 8
FOLDS = 5
PATIENCE = 2  # stop trying higher ranks after this many that did not improve the held-out likelihood
EM_ITERS = 300
EM_TOL = 1e-7  # stop when the mean log-likelihood per swing and coordinate moves by less than this
PSI_FLOOR = 1e-3  # a coordinate's left-over variance is never under this share of its own variance
GATE_LEVEL = 0.90
LOG_2PI = float(np.log(2.0 * np.pi))


class FactorError(ValueError):
    """The factor model can't be fitted from the swings given."""


@dataclass
class Factor:
    """w ~ N(mu, B B^T + diag(psi)), fitted on n swings."""

    mu: np.ndarray  # (d,)
    B: np.ndarray  # (d, q)
    psi: np.ndarray  # (d,)
    n: int
    iters: int = 0

    @property
    def q(self) -> int:
        return int(self.B.shape[1])

    def _parts(self) -> tuple[np.ndarray, np.ndarray]:
        bp = self.B / self.psi[:, None]
        return bp, np.eye(self.q) + self.B.T @ bp

    def sigma_times(self, v: np.ndarray) -> np.ndarray:
        """Sigma @ v for v of shape (d,) or (d, m)."""
        v = np.asarray(v, dtype=float)
        return self.B @ (self.B.T @ v) + (self.psi * v.T).T

    def sigma_inv_times(self, v: np.ndarray) -> np.ndarray:
        """Sigma^-1 @ v for v of shape (d,) or (d, m)."""
        v = np.asarray(v, dtype=float)
        bp, m = self._parts()
        dv = (v.T / self.psi).T
        return dv - bp @ np.linalg.solve(m, bp.T @ v)

    def latent(self, w: np.ndarray) -> np.ndarray:
        """z(w) = M^-1 B^T D^-1 (w - mu), for w of shape (d,) or (swings, d)."""
        bp, m = self._parts()
        return np.linalg.solve(m, bp.T @ (np.asarray(w, dtype=float) - self.mu).T).T

    def latent_cov(self) -> np.ndarray:
        """G = I - M^-1: the covariance of z(w) under the model."""
        _, m = self._parts()
        return np.eye(self.q) - np.linalg.inv(m)

    def distance2(self, w: np.ndarray) -> np.ndarray | float:
        """The squared Mahalanobis distance of z(w) in the latent space (0 when the rank is 0)."""
        z = self.latent(w)
        if self.q == 0:
            return np.zeros(z.shape[:-1]) if z.ndim > 1 else 0.0
        d2 = np.sum(z * np.linalg.solve(self.latent_cov(), z.T).T, axis=-1)
        return d2 if z.ndim > 1 else float(d2)

    def loglik(self, w: np.ndarray) -> np.ndarray:
        """The log density of each swing (swings, d) under the model."""
        x = np.atleast_2d(np.asarray(w, dtype=float)) - self.mu
        if self.q == 0:  # no shared direction: each weight on its own
            return -0.5 * (x.shape[1] * LOG_2PI + float(np.sum(np.log(self.psi))) + np.sum(x * x / self.psi, axis=1))
        bp, m = self._parts()
        chol = np.linalg.cholesky(m)
        proj = np.linalg.solve(chol, (x @ bp).T).T
        quad = np.sum(x * x / self.psi, axis=1) - np.sum(proj * proj, axis=1)
        logdet = float(np.sum(np.log(self.psi)) + 2.0 * np.sum(np.log(np.diag(chol))))
        return -0.5 * (x.shape[1] * LOG_2PI + logdet + quad)


def contour(q: int, n: int, level: float = GATE_LEVEL) -> float:
    """The squared latent distance that `level` of the player's NEW swings should fall inside."""
    if q <= 0:
        return 0.0
    if n - q < 1:
        raise FactorError(f"{n} swings are too few to set a gate for a rank-{q} model ({q + 1} or more needed)")
    return float(q * (n + 1) * (n - 1) / (n * (n - q)) * stats.f.ppf(level, q, n - q))


def fit(x: np.ndarray, q: int, iters: int = EM_ITERS, tol: float = EM_TOL) -> Factor:
    """Fit the rank-q factor model to the swings x (swings, d) by EM, starting from the principal directions."""
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or len(x) < 3 or not np.isfinite(x).all():
        raise FactorError("a factor model needs three or more swings, each a full row of finite weights")
    n, d = x.shape
    q = int(q)
    if q < 0 or q > n - 2:
        raise FactorError(f"rank {q} can't be fitted from {n} swings: use a rank from 0 to {n - 2}")
    mu = x.mean(axis=0)
    xc = x - mu
    s2 = np.mean(xc * xc, axis=0)
    floor = np.maximum(PSI_FLOOR * s2, 1e-12 * max(float(s2.mean()), 1e-300))
    if q == 0:
        return Factor(mu, np.zeros((d, 0)), np.maximum(s2, floor), n)
    # start: probabilistic PCA (Tipping and Bishop 1999) from one SVD
    _, sv, vt = np.linalg.svd(xc / np.sqrt(n), full_matrices=False)
    lam = sv * sv
    noise = max(float(lam[q:].sum()) / max(d - q, 1), 1e-12 * float(lam.sum()))
    b = vt[:q].T * np.sqrt(np.maximum(lam[:q] - noise, 1e-3 * lam[:q]))
    psi = np.maximum(s2 - np.sum(b * b, axis=1), floor)
    last, done = -np.inf, 0
    eye = np.eye(q)
    for done in range(1, iters + 1):
        bp = b / psi[:, None]
        m = eye + b.T @ bp
        ez = np.linalg.solve(m, (xc @ bp).T).T  # (n, q)
        # the log-likelihood of the current parameters, from what the E step already has
        chol = np.linalg.cholesky(m)
        half = np.linalg.solve(chol, (xc @ bp).T)
        ll = -0.5 * (d * LOG_2PI + np.sum(np.log(psi)) + 2.0 * np.sum(np.log(np.diag(chol)))
                     + np.sum(s2 / psi) - np.sum(half * half) / n)
        if ll - last < tol * d and done > 2:
            break
        last = ll
        ezz = n * np.linalg.inv(m) + ez.T @ ez
        xez = xc.T @ ez  # (d, q)
        b = np.linalg.solve(ezz, xez.T).T
        psi = np.maximum(s2 - np.sum(b * xez, axis=1) / n, floor)
    return Factor(mu, b, psi, n, done)


@dataclass
class RankChoice:
    """What the held-out likelihood said about each rank."""

    ranks: list[int]
    rank: int  # the chosen one
    heldout: np.ndarray  # (swings, len(ranks)) each swing's held-out log density, NaN for ranks not tried
    fold: np.ndarray  # (swings,) which fold each swing was held out in

    def table(self) -> list[dict[str, float | int]]:
        tot = self.heldout.mean(axis=0)
        return [{"rank": int(r), "heldout_loglik_per_swing": float(tot[i])} for i, r in enumerate(self.ranks)
                if np.isfinite(tot[i])]



def folds_for(n: int, k: int = FOLDS, seed: int = 0, groups: np.ndarray | None = None) -> np.ndarray:
    """A fold number for each swing. With groups, a whole group (a clip) always shares one fold."""
    rng = np.random.default_rng(seed)
    if groups is None:
        out = np.empty(n, dtype=int)
        out[rng.permutation(n)] = np.arange(n) % min(k, n)
        return out
    names = np.unique(np.asarray(groups))
    order = rng.permutation(len(names))
    fold_of = {names[g]: i % min(k, len(names)) for i, g in enumerate(order)}
    return np.array([fold_of[g] for g in np.asarray(groups)], dtype=int)


def select_rank(x: np.ndarray, max_rank: int = MAX_RANK, k: int = FOLDS, seed: int = 0, min_rank: int = 1,
                groups: np.ndarray | None = None, iters: int = EM_ITERS) -> RankChoice:
    """Choose the rank by k-fold held-out likelihood, trying ranks upwards until PATIENCE in a row do not help."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    fold = folds_for(n, k, seed, groups)
    smallest = min(int(np.sum(fold != f)) for f in np.unique(fold))
    top = min(int(max_rank), smallest - 2)
    if top < min_rank:
        raise FactorError(f"{n} swings are too few to choose a rank: {min_rank + 2 + n - smallest} or more are needed")
    ranks = list(range(min_rank, top + 1))
    held = np.full((n, len(ranks)), np.nan)
    best, since = -np.inf, 0
    for c, r in enumerate(ranks):
        for f in np.unique(fold):
            test = fold == f
            held[test, c] = fit(x[~test], r, iters).loglik(x[test])
        total = float(held[:, c].sum())
        if total > best:
            best, since = total, 0
        else:
            since += 1
            if since >= PATIENCE:
                break
    tot = held.sum(axis=0)
    rank = int(ranks[int(np.nanargmax(np.where(np.isfinite(tot), tot, -np.inf)))])
    return RankChoice(ranks, rank, held, fold)


def outer_ranks(x: np.ndarray, outer: np.ndarray, groups: np.ndarray | None = None, seed: int = 0,
                max_rank: int = MAX_RANK) -> dict[int, int]:
    """The rank for each outer fold, chosen on the swings OUTSIDE that fold only (nested: a held-out swing never
    votes on its own rank). With groups, the inner folds keep each group (a clip) whole."""
    x = np.asarray(x, dtype=float)
    outer = np.asarray(outer)
    out: dict[int, int] = {}
    for f in np.unique(outer):
        train = outer != f
        g = None if groups is None else np.asarray(groups)[train]
        out[int(f)] = select_rank(x[train], max_rank=max_rank, seed=seed, groups=g).rank
    return out


def condition(model: Factor, a: np.ndarray, delta: np.ndarray, w0: np.ndarray | None = None) -> np.ndarray:
    """The closed-form edit for features linear in w (rows of a): the w nearest w0 in the model's own spread
    whose features differ from w0's by delta.  w0 + Sigma a^T (a Sigma a^T)^-1 delta"""
    a = np.atleast_2d(np.asarray(a, dtype=float))
    w0 = model.mu if w0 is None else np.asarray(w0, dtype=float)
    sa = model.sigma_times(a.T)  # (d, m)
    return w0 + sa @ np.linalg.solve(a @ sa, np.asarray(delta, dtype=float).reshape(-1))


def principal_angles_deg(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The principal angles between the column spaces of a and b, degrees, smallest first."""
    qa, _ = np.linalg.qr(np.asarray(a, dtype=float))
    qb, _ = np.linalg.qr(np.asarray(b, dtype=float))
    s = np.clip(np.linalg.svd(qa.T @ qb, compute_uv=False), -1.0, 1.0)
    return np.degrees(np.arccos(s))[: min(qa.shape[1], qb.shape[1])]
