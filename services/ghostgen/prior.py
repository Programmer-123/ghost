"""ghostgen v2's population motion prior: a basis learnt from many players, with partial pooling. Owner: aryan.

Every swing is first a weight vector w (v1's basis.py: the 16 points' contact-aligned curves, each written on 16
orthonormal bumps, so the length of a difference in w is the size of the difference between two curves). v2
does not model those 768 numbers directly. Inside each training fold it learns:

1. A population basis. PCA of the training players' swings, w = m + U c + r, with U the first L principal
   directions. L is chosen by the held-out likelihood of probabilistic PCA (Tipping and Bishop 1999), the
   inner folds keeping each clip whole, from 1 to a cap (prereg.PRIOR_RANK_CAP). The basis is also the
   population factor model: PPCA's loadings are the principal directions. r is what the basis leaves out.
2. Between and within players, in the basis coordinates c:

       c_ij = b + a_i + e_ij,    a_i ~ N(0, T)  (how player i's typical swing differs),
                                  e_ij ~ N(0, W_i) (how player i's swings differ from each other)

   W (the pooled within-player spread) comes from every training player's swings about their own mean, its
   off-diagonal part shrunk towards zero by the Schafer-Strimmer intensity (each direction's variance kept).
   T and b are fitted by empirical Bayes with W held fixed (fit_between). T is diagonal in the basis coordinates
   (one between-player variance per principal direction, each free to reach zero): a full T from 15 or so players
   has rank 14 at most, which pools a player's mean fully along every other direction (tried on TUNE: the
   pooled mean alone was then worse than the player's raw mean).
3. Partial pooling. A player's own mean is shrunk towards the population by the usual Gaussian weight:

       mean_i = b + K_i (cbar_i - b),    K_i = T (T + W_i / n_i)^-1,    V_i = T - K_i T

   with T scaled up for a player whose mean lies further out than T expects (a scale-up heuristic, not a fitted
   heavy-tailed prior: the scale is the moment estimate d2 / L of their mean's distance over all L directions,
   never below 1, so a large gap along one direction moves it little), and their own directions are shrunk
   towards the population's through an inverse-Wishart prior with mean W:

       W_i = (nu W + S_i) / (nu + n_i - 1)     (S_i: the scatter of their swings about their own mean)

   A held-out player's own mean joins the training players' in the empirical Bayes fit of b and T (and in the
   moment estimate of the between-player spread outside the basis, point 4), as one more player: a player who
   is unusual along a direction where the training players happen not to differ then widens T there instead of
   being pulled fully onto the population (found on TUNE: without it, one solo-clip player's pooled mean was
   clearly worse than their raw mean).

   nu, the strength of the pooling of directions, is chosen by empirical Bayes: the marginal likelihood of every
   training player's scatter (closed form, below), each scored against the W of the OTHER players. nu runs up
   to infinity, which is no personal departure at all (rank 0 personal structure). T can shrink to nothing,
   which pools every player's mean fully.

   log p(S | nu) = (kL/2) log 2 + log Gamma_L((nu' + k)/2) - log Gamma_L(nu'/2) + (nu'/2) log|Psi|
                   - ((nu' + k)/2) log|Psi + S|,   nu' = nu + L + 1,  Psi = nu W,  k = n - 1;
   and at nu = infinity: -(k/2) log|W| - tr(W^-1 S)/2.

4. Outside the population basis. A player's own mean there (offset) is shrunk towards zero by the same Gaussian
   weight, weight by weight, with the between- and within-player variances of the training players' leftovers
   (residual_spread). A player may also have their own directions there (own_directions): a factor model of
   their leftovers whose noise has the population's shape, with its rank chosen from 0 (none) by held-out
   likelihood over their own swings, capped at MAX_OWN.

A player's swings are then drawn as w = origin + D x (Personal.frame): origin = m + offset, D = [U, own
directions], x ~ N([mean_i, 0], blockdiag(W_i + V_i, own variances)).

Nothing here reads a file. Everything is a pure function of the arrays it is given.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.special import multigammaln

from ghostgen.prereg import PRIOR_RANK_CAP

FOLDS = 5
NU_GRID = tuple(float(v) for v in np.geomspace(0.25, 4096.0, 29))  # nu, the pooling strength of directions
MAX_OWN = 4  # the most own directions a player may have outside the population basis
OWN_FOLDS = 5
BETWEEN_GRID = 161  # values of the between-player spread tried per direction (and 0)
FLOOR = 1e-9  # a share of the mean within-player variance added to T and W so they stay invertible
LOG_2PI = float(np.log(2.0 * np.pi))


class PriorError(ValueError):
    """The population prior can't be fitted from the swings given."""


@dataclass
class RankPick:
    """What the held-out likelihood said about each basis size."""

    ranks: np.ndarray  # (cap,) 1..cap
    heldout: np.ndarray  # (cap,) mean held-out log density per swing
    rank: int
    cap: int

    @property
    def cap_hit(self) -> bool:
        return self.rank >= self.cap


@dataclass
class Population:
    """The prior learnt from many players."""

    m: np.ndarray  # (d,) mean swing over all training swings
    U: np.ndarray  # (d, L) orthonormal basis
    b: np.ndarray  # (L,) population mean in basis coordinates
    T: np.ndarray  # (L, L) between-player spread
    W: np.ndarray  # (L, L) pooled within-player spread
    nu: float  # pooling strength of directions (inf = no personal departure)
    resid: np.ndarray  # (d,) within-player variance of each weight left outside the basis
    resid_between: np.ndarray  # (d,) between-player variance of the players' mean outside the basis
    pick: RankPick
    swings: int
    players: int
    lw_shrink: float = 0.0
    nu_table: list[tuple[float, float]] = field(default_factory=list)  # (nu, total log marginal likelihood)
    stats: list[tuple[str, int, np.ndarray, np.ndarray]] = field(default_factory=list)  # training players' means
    r_means: np.ndarray | None = None  # (P, d) training players' mean leftover outside the basis
    r_ns: np.ndarray | None = None  # (P,) their swing counts

    @property
    def L(self) -> int:
        return int(self.U.shape[1])

    def coords(self, w: np.ndarray) -> np.ndarray:
        """Basis coordinates c of w, for w of shape (d,) or (swings, d)."""
        return (np.asarray(w, dtype=float) - self.m) @ self.U

    def weights(self, c: np.ndarray) -> np.ndarray:
        """The weight vector m + U c."""
        return self.m + np.asarray(c, dtype=float) @ self.U.T


@dataclass
class Personal:
    """One player's posterior under the population prior."""

    mean: np.ndarray  # (L,) posterior mean of their typical swing (basis coordinates)
    Vmean: np.ndarray  # (L, L) its posterior covariance
    W: np.ndarray  # (L, L) their own within-player spread
    n: int  # swings it was worked out from
    mean_pooled: float  # share of the mean taken from the population (1 = fully pooled)
    dir_pooled: float  # share of the directions taken from the population (1 = fully pooled)
    offset: np.ndarray  # (d,) their own mean outside the basis, shrunk towards the population's (zero)
    offset_var: np.ndarray  # (d,) its posterior variance
    V: np.ndarray  # (d, q) their own directions outside the population basis (q may be 0)
    lam: np.ndarray  # (q,) the variance of a swing along each
    own_table: list[float] = field(default_factory=list)  # held-out log likelihood at q = 0, 1, ...
    scale: float = 1.0  # the scale-up heuristic's factor on T for this player (1 = T as fitted)

    @property
    def cov(self) -> np.ndarray:
        """The spread of a new swing of this player in the population basis: their own spread plus the doubt
        about their mean."""
        return self.W + self.Vmean

    @property
    def q(self) -> int:
        return int(self.V.shape[1])

    def frame(self, pop: "Population") -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """(origin, directions, prior mean, prior covariance) of this player's swings: w = origin + directions @ x,
        x ~ N(mean, cov), the population basis followed by their own directions."""
        q = self.q
        B = np.hstack([pop.U, self.V]) if q else pop.U
        mean = np.concatenate([self.mean, np.zeros(q)])
        cov = np.zeros((pop.L + q, pop.L + q))
        cov[: pop.L, : pop.L] = self.cov
        cov[pop.L:, pop.L:] = np.diag(self.lam)
        return pop.m + self.offset, B, mean, cov


# ---- the basis -------------------------------------------------------------------------------------------

def group_folds(groups: np.ndarray, k: int = FOLDS, seed: int = 0) -> np.ndarray:
    """A fold number per swing, each group (a clip) whole in one fold."""
    groups = np.asarray(groups)
    names = np.unique(groups)
    order = np.random.default_rng(seed).permutation(len(names))
    fold_of = {names[g]: i % min(k, len(names)) for i, g in enumerate(order)}
    return np.array([fold_of[g] for g in groups], dtype=int)


def ppca_heldout(train: np.ndarray, test: np.ndarray, cap: int) -> np.ndarray:
    """Held-out log density per test swing under PPCA of every rank 1..cap fitted on train: (cap,) means."""
    n, d = train.shape
    m = train.mean(axis=0)
    _, s, vt = np.linalg.svd(train - m, full_matrices=False)
    lam = s * s / n
    total = float(lam.sum())
    x = test - m
    proj = x @ vt.T  # (test, n)
    xx = np.sum(x * x, axis=1)
    out = np.full(cap, -np.inf)
    for q in range(1, min(cap, len(lam) - 1) + 1):
        rest = (total - float(lam[:q].sum())) / (d - q)
        if rest <= 0:
            break
        lq = np.maximum(lam[:q], rest * (1 + 1e-12))
        logdet = float(np.sum(np.log(lq)) + (d - q) * np.log(rest))
        quad = xx / rest - np.sum(proj[:, :q] ** 2 * (1.0 / rest - 1.0 / lq), axis=1)
        out[q - 1] = float(np.mean(-0.5 * (d * LOG_2PI + logdet + quad)))
    return out


def pick_rank(x: np.ndarray, groups: np.ndarray, cap: int = PRIOR_RANK_CAP, seed: int = 0) -> RankPick:
    """The basis size by held-out PPCA likelihood, inner folds keeping clips whole."""
    x = np.asarray(x, dtype=float)
    fold = group_folds(groups, FOLDS, seed)
    folds = np.unique(fold)
    if len(folds) < 2:
        raise PriorError("the population prior needs swings from two or more clips to choose its basis size")
    smallest = min(int(np.sum(fold != f)) for f in folds)
    cap = int(max(1, min(cap, smallest - 2)))
    tot = np.zeros(cap)
    for f in folds:
        te = fold == f
        tot += ppca_heldout(x[~te], x[te], cap) * te.sum()
    tot /= len(x)
    rank = int(np.argmax(np.where(np.isfinite(tot), tot, -np.inf))) + 1
    return RankPick(np.arange(1, cap + 1), tot, rank, cap)


# ---- between and within players --------------------------------------------------------------------------

def group_stats(c: np.ndarray, groups: np.ndarray) -> list[tuple[str, int, np.ndarray, np.ndarray]]:
    """(name, n, mean, scatter about the mean) per group, in first-seen order."""
    groups = np.asarray(groups)
    out = []
    for g in dict.fromkeys(groups.tolist()):
        cg = c[groups == g]
        mean = cg.mean(axis=0)
        dev = cg - mean
        out.append((str(g), len(cg), mean, dev.T @ dev))
    return out


def shrink_to_diagonal(dev: np.ndarray, df: int) -> tuple[np.ndarray, float]:
    """The covariance of deviations already centred (rows, df degrees of freedom), shrunk towards its own diagonal
    by the Schafer-Strimmer intensity: sum of the off-diagonal entries' estimated variances over the sum of their
    squares. The diagonal (each direction's own variance) is kept as it is."""
    n, p = dev.shape
    xs = dev * np.sqrt(n / max(df, 1))
    s = xs.T @ xs / n
    if n < 2 or p < 2:
        return s, 0.0
    prods = xs[:, :, None] * xs[:, None, :]  # (n, p, p)
    var = np.var(prods, axis=0) * n / max(n - 1, 1) / n
    off = ~np.eye(p, dtype=bool)
    den = float(np.sum(s[off] ** 2))
    shrink = 0.0 if den <= 0 else float(np.clip(np.sum(var[off]) / den, 0.0, 1.0))
    out = s.copy()
    out[off] *= 1.0 - shrink
    return out, shrink


def fit_between(stats: list[tuple[str, int, np.ndarray, np.ndarray]], W: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(b, T) of c_ij = b + a_i + e_ij with a_i ~ N(0, T), T diagonal, by empirical Bayes: for each direction l,
    the players' means cbar_il ~ N(b_l, t_l + W_ll / n_i), and t_l (with its b_l) maximises that marginal
    likelihood over a grid that includes 0 (no between-player spread: full pooling) and runs from 1e-4 to 1e4
    times W_ll in steps of 12%. A grid, not EM, because EM crawls towards t = 0 and stops short of it."""
    L = W.shape[0]
    n = np.array([s[1] for s in stats], dtype=float)
    cbar = np.stack([s[2] for s in stats])  # (P, L)
    w = np.diag(W)
    mult = np.concatenate([[0.0], np.geomspace(1e-4, 1e4, BETWEEN_GRID)])
    v = mult[:, None, None] * w[None, None, :] + w[None, None, :] / n[None, :, None]  # (G, P, L)
    b = np.sum(cbar[None] / v, axis=1) / np.sum(1.0 / v, axis=1)  # (G, L)
    ll = -0.5 * np.sum(np.log(v) + (cbar[None] - b[:, None, :]) ** 2 / v, axis=1)  # (G, L)
    best = np.argmax(ll, axis=0)
    t = mult[best] * w
    floor = FLOOR * float(np.trace(W)) / L
    return b[best, np.arange(L)], np.diag(t + floor)


def log_marginal_scatter(S: np.ndarray, k: int, W: np.ndarray, nu: float) -> float:
    """log p(S | nu): the scatter S of k + 1 swings about their mean, when their own spread is inverse-Wishart
    with mean W and pooling strength nu (inf: their spread is W exactly). Constants that do not depend on nu
    are dropped, the same ones at every nu."""
    L = W.shape[0]
    if not np.isfinite(nu):
        _, logdet = np.linalg.slogdet(W)
        return float(-0.5 * k * logdet - 0.5 * np.trace(np.linalg.solve(W, S)))
    nu2 = nu + L + 1.0
    psi = nu * W
    _, ld_psi = np.linalg.slogdet(psi)
    _, ld_post = np.linalg.slogdet(psi + S)
    return float(0.5 * k * L * np.log(2.0) + multigammaln(0.5 * (nu2 + k), L) - multigammaln(0.5 * nu2, L)
                 + 0.5 * nu2 * ld_psi - 0.5 * (nu2 + k) * ld_post)


def fit_nu(stats: list[tuple[str, int, np.ndarray, np.ndarray]], shrink: float,
           grid: tuple[float, ...] = NU_GRID) -> tuple[float, list[tuple[float, float]]]:
    """nu by empirical Bayes: the total marginal likelihood of every player's scatter (3 or more swings), each
    scored against the pooled spread of the OTHER players. Returns (nu, [(nu, total)]); inf is a candidate."""
    use = [s for s in stats if s[1] >= 3]
    if len(use) < 2:
        return float("inf"), []
    L = stats[0][3].shape[0]
    S_all = sum(s[3] for s in stats)
    df_all = sum(s[1] - 1 for s in stats)
    rows = []
    cands = list(grid) + [float("inf")]
    totals = np.zeros(len(cands))
    for name, n, _, S in use:
        df = df_all - (n - 1)
        if df < 1:
            return float("inf"), []
        Wo = (S_all - S) / df
        mu = float(np.trace(Wo)) / L
        Wo = Wo * (1.0 - shrink) + np.diag(np.diag(Wo)) * shrink + FLOOR * mu * np.eye(L)
        totals += np.array([log_marginal_scatter(S, n - 1, Wo, nu) for nu in cands])
    rows = [(float(nu), float(t)) for nu, t in zip(cands, totals)]
    return float(cands[int(np.argmax(totals))]), rows


def fit(x: np.ndarray, groups: np.ndarray, clips: np.ndarray | None = None, cap: int = PRIOR_RANK_CAP,
        seed: int = 0, rank: int | None = None) -> Population:
    """The population prior from the training swings x (swings, d). groups: the player of each swing. clips: the
    clip of each swing, which the basis's inner folds keep whole (default: the groups). rank: fix L by hand."""
    x = np.asarray(x, dtype=float)
    groups = np.asarray(groups)
    clips = groups if clips is None else np.asarray(clips)
    if x.ndim != 2 or len(x) < 8 or not np.isfinite(x).all():
        raise PriorError("the population prior needs eight or more swings, each a full row of finite weights")
    if len(np.unique(groups)) < 2:
        raise PriorError("the population prior needs two or more players")
    pick = pick_rank(x, clips, cap, seed)
    L = pick.rank if rank is None else int(rank)
    m = x.mean(axis=0)
    _, _, vt = np.linalg.svd(x - m, full_matrices=False)
    U = vt[:L].T.copy()
    c = (x - m) @ U
    r = (x - m) - c @ U.T
    stats = group_stats(c, groups)
    resid, resid_between = residual_spread(r, groups)
    parts = [c[groups == g] - mean for g, n, mean, _ in stats if n >= 2]
    dev = np.concatenate(parts) if parts else np.zeros((0, L))
    df = sum(s[1] - 1 for s in stats)
    if df < 2:
        raise PriorError("the population prior needs players with two or more swings to learn the within-player "
                         "spread")
    W, shrink = shrink_to_diagonal(dev, df)
    W = 0.5 * (W + W.T) + FLOOR * float(np.trace(W)) / L * np.eye(L)
    b, T = fit_between(stats, W)
    nu, table = fit_nu(stats, shrink)
    r_means, r_ns = resid_means(r, groups)
    return Population(m, U, b, T, W, nu, resid, resid_between, pick, len(x), len(stats), shrink, table, stats,
                      r_means, r_ns)


def residual_spread(r: np.ndarray, groups: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(within-player, between-player) variance of each weight outside the basis, by moments: within from every
    player's swings about their own mean; between = the spread of players' means less within / n, at least 0."""
    groups = np.asarray(groups)
    ss = np.zeros(r.shape[1])
    df = 0
    means, ns = [], []
    for g in dict.fromkeys(groups.tolist()):
        rg = r[groups == g]
        mu = rg.mean(axis=0)
        ss += np.sum((rg - mu) ** 2, axis=0)
        df += len(rg) - 1
        means.append(mu)
        ns.append(len(rg))
    within = ss / max(df, 1)
    return within, between_of(np.stack(means), np.array(ns, dtype=float), within)


def between_of(means: np.ndarray, ns: np.ndarray, within: np.ndarray) -> np.ndarray:
    """The between-player variance of each weight by moments: the spread of the players' means (P, d) less
    within / n, at least 0."""
    grand = (ns[:, None] * means).sum(axis=0) / ns.sum()
    return np.maximum(np.mean((means - grand) ** 2, axis=0) - within * np.mean(1.0 / ns), 0.0)


def resid_means(r: np.ndarray, groups: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(players' mean leftover outside the basis (P, d), their swing counts (P,))."""
    groups = np.asarray(groups)
    keys = list(dict.fromkeys(groups.tolist()))
    return np.stack([r[groups == g].mean(axis=0) for g in keys]), np.array([np.sum(groups == g) for g in keys], float)


def spike(e: np.ndarray, gamma: float) -> np.ndarray:
    """The true extra variance behind sample eigenvalues e of a whitened covariance (noise 1) with gamma = dims /
    swings: the solution of e = (1 + l)(1 + gamma / l) (Baik and Silverstein), 0 below the noise edge
    (1 + sqrt(gamma))^2, where an eigenvalue is noise alone."""
    a = e - 1.0 - gamma
    disc = a * a - 4.0 * gamma
    return np.where((e > (1.0 + np.sqrt(gamma)) ** 2) & (disc > 0), 0.5 * (a + np.sqrt(np.maximum(disc, 0.0))), 0.0)


def own_directions(pop: Population, r: np.ndarray, max_q: int = MAX_OWN, folds: int = OWN_FOLDS,
                   seed: int = 0) -> tuple[np.ndarray, np.ndarray, list[float]]:
    """A player's own directions outside the population basis. r: their swings' parts outside the basis, about
    their own mean (n, d). A factor model whose noise has the POPULATION's shape (pop.resid) scaled to the
    player's own overall level (one number from their own swings, so a player filmed more noisily does not grow
    directions out of noise), its directions' variances corrected for the eigenvalue spread of few swings in many
    dimensions (spike), its rank chosen from 0 by held-out likelihood over the player's own swings. Returns (directions
    (d, q), variances (q,), held-out log likelihood per swing at q = 0, 1, ...)."""
    n, d = r.shape
    none = (np.zeros((d, 0)), np.zeros(0), [])
    if n < 6 or max_q < 1:
        return none
    sd = np.sqrt(np.maximum(pop.resid, 1e-12 * max(float(pop.resid.mean()), 1e-300)))
    y = r / sd
    level = float(np.mean(y * y)) * n / max(n - 1, 1)  # this player's own noise level against the population's
    sd = sd * np.sqrt(max(level, 1e-12))
    y = y / np.sqrt(max(level, 1e-12))
    fold = np.random.default_rng(seed).permutation(n) % min(folds, n)
    smallest = min(int(np.sum(fold != f)) for f in np.unique(fold))
    top = int(min(max_q, smallest - 2))
    if top < 1:
        return none
    held = np.zeros(top + 1)
    for f in np.unique(fold):
        tr, te = fold != f, fold == f
        mu = y[tr].mean(axis=0)
        _, sv, vt = np.linalg.svd(y[tr] - mu, full_matrices=False)
        lam = spike(sv[:top] ** 2 / tr.sum(), d / tr.sum())
        proj = (y[te] - mu) @ vt[:top].T
        for q in range(1, top + 1):
            lq = lam[:q]
            held[q] += float(np.sum(-0.5 * (np.sum(np.log1p(lq)) - np.sum(proj[:, :q] ** 2 * lq / (1.0 + lq), axis=1))))
    held /= n
    q = int(np.argmax(held))
    if q == 0:
        return np.zeros((d, 0)), np.zeros(0), held.tolist()
    _, sv, vt = np.linalg.svd(y - y.mean(axis=0), full_matrices=False)
    lam = spike(sv[:q] ** 2 / n, d / n)
    keep = lam > 0
    Vd = (sd[:, None] * vt[:q].T)[:, keep]
    Vd = Vd - pop.U @ (pop.U.T @ Vd)  # outside the population basis
    return Vd, lam[keep], held.tolist()


def personal(pop: Population, w_own: np.ndarray, own: bool = True, heavy: bool = True, join: bool = True) -> Personal:
    """A player's posterior from their own swings (weights, (n, d); n may be 0). own: also look for their own
    directions outside the population basis. heavy: the scale-up heuristic on T (False: T as fitted, for the
    VS4 diagnostic). join: the player's own mean joins the training players' in the empirical Bayes fit of b
    and T (fit_between), as one more player; False for a player who is already among the training players."""
    w_own = np.asarray(w_own, dtype=float).reshape(-1, len(pop.m))
    c_own = pop.coords(w_own)
    n = len(c_own)
    L = pop.L
    if n == 0:
        return Personal(pop.b.copy(), pop.T.copy(), pop.W.copy(), 0, 1.0, 1.0, np.zeros(len(pop.m)),
                        pop.resid_between.copy(), np.zeros((len(pop.m), 0)), np.zeros(0))
    r_own = (w_own - pop.m) - c_own @ pop.U.T
    between = pop.resid_between
    if join and pop.r_means is not None:
        between = between_of(np.vstack([pop.r_means, r_own.mean(axis=0)]), np.append(pop.r_ns, n), pop.resid)
    kr = between / np.maximum(between + pop.resid / n, 1e-300)
    offset = kr * r_own.mean(axis=0)
    offset_var = kr * pop.resid / n
    cbar = c_own.mean(axis=0)
    dev = c_own - cbar
    S = dev.T @ dev
    k = n - 1
    b_pop, T_pop = pop.b, pop.T
    if join and pop.stats:
        b_pop, T_pop = fit_between(pop.stats + [("", n, cbar, S)], pop.W)
    if np.isfinite(pop.nu) and k > 0:
        Wi = (pop.nu * pop.W + S) / (pop.nu + k)
        dir_pooled = float(pop.nu / (pop.nu + k))
    else:
        Wi = pop.W.copy()
        dir_pooled = 1.0
    # a scale-up heuristic on how far a player's mean sits from the population's: a player whose own mean lies
    # further out than T expects gets T scaled up by the moment estimate s = d2 / L (never below 1), so an unusual
    # player is pooled less. Not a fitted heavy-tailed prior: d2 is spread over all L directions
    A = T_pop + Wi / n
    gap = cbar - b_pop
    d2 = float(gap @ np.linalg.solve(A, gap))
    scale = max(1.0, d2 / L) if heavy else 1.0
    T = scale * T_pop
    A = T + Wi / n
    K = np.linalg.solve(A, T).T
    mean = b_pop + K @ gap
    V = T - K @ T
    V = 0.5 * (V + V.T)
    Vd, lam, table = own_directions(pop, r_own - r_own.mean(axis=0)) if own else (np.zeros((len(pop.m), 0)),
                                                                                    np.zeros(0), [])
    return Personal(mean, V, Wi, n, float(1.0 - np.trace(K) / L), dir_pooled, offset, offset_var, Vd, lam, table,
                    scale)


def carry_over(c: np.ndarray, groups: np.ndarray, W: np.ndarray) -> float:
    """How much of a swing's departure from the player's own mean the NEXT swing shares (0 to 0.95): the lag-one
    correlation of departures in W's own units, pooled over players (swings in their given order), with the
    -1/(n - 1) bias of departures from a sample mean taken off."""
    groups = np.asarray(groups)
    Wi = np.linalg.inv(W)
    num = den = 0.0
    for g in dict.fromkeys(groups.tolist()):
        cg = c[groups == g]
        n = len(cg)
        if n < 3:
            continue
        d = cg - cg.mean(axis=0)
        cross = np.einsum("ij,jk,ik->i", d[1:], Wi, d[:-1])
        own = 0.5 * (np.einsum("ij,jk,ik->i", d[1:], Wi, d[1:]) + np.einsum("ij,jk,ik->i", d[:-1], Wi, d[:-1]))
        num += float(np.sum(cross + own / (n - 1)))
        den += float(np.sum(own * (1.0 + 1.0 / (n - 1))))
    if den <= 0:
        return 0.0
    return float(np.clip(num / den, 0.0, 0.95))
