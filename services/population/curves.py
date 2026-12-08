"""Leave one player out: error against own hits for four learners, and "the prior is worth N hits". Owner: aryan.

For each held-out player the population model is fitted on the other players only: their hits, their body
metrics, the standardising of features and of body metrics, every setting. The held-out player's hits are put
in a random order; the last `test` of them are the test hits and never touch a fit. For each n on the grid the
four learners see the player's first n hits:

    own        model.learners.Ridge's recipe on those n hits alone (what Ghost does today; none under 3 hits)
    prior      the population prior N(W z, Sigma_u + what is unknown about W z), ignoring the n hits
    prior_own  that prior updated by the n hits (the conjugate posterior, the noise re-read from the residuals)
    pooled     one least-squares line through every other player's hits and these n, as if one player

The error is the root mean squared error on the test hits, per player. A learning curve is the median over
held-out players at each n. "The prior is worth N hits" is read off two curves: the prior's error (prior_own at
n = 0) is a level, and N is the first n where the own curve, made non-increasing, comes down to that level,
with straight lines between grid points. If the own curve is already at or below the level at its first point,
N is that point (an upper bound); if it never comes down to it, N is reported as more than the largest n tried
and never extrapolated. The interval resamples held-out players with replacement (BOOTSTRAPS times) and takes
the 10th and 90th percentiles; a resample that never crosses counts as infinitely many hits.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from population import model, own
from population.body import ZScaler

ARMS: tuple[str, ...] = ("own", "prior", "prior_own", "pooled")
BOOTSTRAPS = 400
INTERVAL = 0.8
FIT_TOL = 1e-8
FIT_STEPS = 600


def nanmedian(a: np.ndarray, axis: int | None = None) -> np.ndarray:
    """np.nanmedian without the warning for a column that is all nan (it stays nan: no answer there)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmedian(a, axis=axis)


class CurvesError(ValueError):
    """The learning curves can't be built from this input; the message says what to change."""


@dataclass
class Curves:
    """Every held-out player's test error for every learner at every n. label is MOCK for simulated players."""

    grid: tuple[int, ...]
    err: dict[str, np.ndarray]  # arm -> (players, G), nan where the learner gives no answer
    coverage: np.ndarray  # (players, G) share of test hits inside prior_own's 80% predictive interval
    tau2: np.ndarray  # (players, d) each fold's fitted diagonal of Sigma_u
    W: np.ndarray  # (players, d, q) each fold's fitted W
    max_decrease: float  # the largest drop in any fold's EM log-likelihood trace
    steps: int
    label: str = "MOCK"
    alpha_edge: dict[str, float] = field(default_factory=dict)  # own ridge fits whose penalty hit the grid's ends
    notes: list[str] = field(default_factory=list)

    def median(self, arm: str) -> np.ndarray:
        return nanmedian(self.err[arm], axis=0)


def _isotonic_down(y: np.ndarray) -> np.ndarray:
    """The closest non-increasing curve to y (pool adjacent violators), nan entries left out and kept nan."""
    y = np.asarray(y, float)
    out = np.full_like(y, math.nan)
    idx = np.flatnonzero(np.isfinite(y))
    if not idx.size:
        return out
    vals, wts, sizes = [], [], []
    for v in y[idx]:
        vals.append(float(v))
        wts.append(1.0)
        sizes.append(1)
        while len(vals) > 1 and vals[-2] < vals[-1]:
            w = wts[-2] + wts[-1]
            v2 = (vals[-2] * wts[-2] + vals[-1] * wts[-1]) / w
            s = sizes[-2] + sizes[-1]
            vals, wts, sizes = vals[:-2] + [v2], wts[:-2] + [w], sizes[:-2] + [s]
    out[idx] = np.repeat(vals, sizes)
    return out


def crossing(curve: np.ndarray, grid: tuple[int, ...], level: float) -> tuple[float, str]:
    """The first n where a learning curve (made non-increasing) comes down to level: (n, how it was read).
    how: "interpolated", "at or before the first point" (n is the first grid point with an answer, an upper
    bound) or "never" (n is inf: the curve stays above level up to the largest n tried)."""
    c = _isotonic_down(curve)
    ok = np.isfinite(c)
    if not ok.any() or not math.isfinite(level):
        return math.inf, "never"
    x, c = np.asarray(grid, float)[ok], c[ok]
    below = np.flatnonzero(c <= level)
    if not below.size:
        return math.inf, "never"
    g = int(below[0])
    if g == 0:
        return float(x[0]), "at or before the first point"
    y0, y1 = c[g - 1], c[g]
    frac = 1.0 if y0 == y1 else (y0 - level) / (y0 - y1)
    return float(x[g - 1] + frac * (x[g] - x[g - 1])), "interpolated"


@dataclass
class Worth:
    """"The prior is worth N hits", with its interval and how it was read off."""

    n: float
    how: str
    lo: float
    hi: float
    level: float  # the prior's median test error (prior_own at n = 0)
    never_share: float  # the share of bootstrap resamples whose own curve never came down to the level
    label: str = "MOCK"

    def text(self) -> str:
        def f(v: float) -> str:
            return f"> {self.grid_max:g}" if not math.isfinite(v) else f"{v:.1f}"
        return f"{f(self.n)} hits (80%: {f(self.lo)} to {f(self.hi)})"

    grid_max: float = math.nan


def worth(cv: Curves, rng: np.random.Generator, bootstraps: int = BOOTSTRAPS) -> Worth:
    """Read "the prior is worth N hits" off the curves, with a bootstrap over held-out players."""
    if cv.grid[0] != 0:
        raise CurvesError("the grid must start at n = 0 (the prior's own error is the level)")
    own_err, prior_err = cv.err["own"], cv.err["prior_own"][:, 0]
    P = own_err.shape[0]

    def one(rows: np.ndarray) -> tuple[float, str, float]:
        level = float(nanmedian(prior_err[rows]))
        curve = nanmedian(own_err[rows], axis=0)
        n, how = crossing(curve, cv.grid, level)
        return n, how, level

    n, how, level = one(np.arange(P))
    boots = np.array([one(rng.integers(0, P, size=P))[0] for _ in range(bootstraps)])
    lo, hi = np.percentile(boots, [50.0 * (1 - INTERVAL), 100.0 - 50.0 * (1 - INTERVAL)], method="lower")
    return Worth(n=n, how=how, lo=float(lo), hi=float(hi), level=level, never_share=float(np.mean(~np.isfinite(boots))),
                 label=cv.label, grid_max=float(cv.grid[-1]))


def _rmse(pred: np.ndarray, y: np.ndarray) -> np.ndarray:
    return np.sqrt(np.mean((pred - y) ** 2, axis=-1))


def _fold_z(M: np.ndarray | None, P: int) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """(Z of the others (P folds, P - 1, q), z of the held-out player (P, q)), standardised on the others only."""
    keep = np.array([[q for q in range(P) if q != p] for p in range(P)])
    if M is None:
        return np.ones((P, P - 1, 1)), np.ones((P, 1)), []
    M = np.asarray(M, float)
    scalers = [ZScaler.fit(M[keep[p]]) for p in range(P)]
    kept = {s.keep for s in scalers}
    if len(kept) != 1:
        raise CurvesError("the body metrics that vary differ between folds; give every player every metric")
    Zo = np.stack([scalers[p].z(M[keep[p]]) for p in range(P)])
    zn = np.stack([scalers[p].z(M[p:p + 1])[0] for p in range(P)])
    notes = [] if Zo.shape[-1] == M.shape[1] + 1 else [f"{M.shape[1] + 1 - Zo.shape[-1]} body metrics dropped "
                                                        "(missing or the same for every training player)"]
    return Zo, zn, notes


def lopo_arrays(X: np.ndarray, y: np.ndarray, M: np.ndarray | None, grid: tuple[int, ...], test: int,
                *, shrink: bool = True, shared_noise: bool = False, tol: float = FIT_TOL,
                max_steps: int = FIT_STEPS, label: str = "MOCK") -> Curves:
    """Leave one player out for players with the same number of hits, all folds fitted in one batched call.

    X (P, n, d) design rows whose column 0 is 1 (features already in the model's units: simulated players
    are drawn standardised, so no scaler is learned); y (P, n); M (P, metrics) raw body metrics or None.
    The hits are used in the order given (simulated hits are in random order already): the first n - test
    are the pool, the last `test` the test hits."""
    X, y = np.asarray(X, float), np.asarray(y, float)
    P, n, d = X.shape
    if P < 3:
        raise CurvesError("leaving one player out needs at least three players")
    pool = n - test
    grid = tuple(g for g in grid if g <= pool)
    if test < 2 or len(grid) < 2 or grid[0] != 0:
        raise CurvesError(f"{n} hits per player leave too few for a grid starting at 0 and {test} test hits")
    keep = np.array([[q for q in range(P) if q != p] for p in range(P)])
    A_all = np.swapaxes(X, -1, -2) @ X
    b_all = np.einsum("pnd,pn->pd", X, y)
    c_all = (y ** 2).sum(-1)
    st = model.Stats(n=np.full((P, P - 1), float(n)), A=A_all[keep], b=b_all[keep], c=c_all[keep])
    Zo, zn, notes = _fold_z(M, P)
    f = model.fit(st, Zo, shrink=shrink if Zo.shape[-1] > 1 else False, shared_noise=shared_noise,
                  accelerate=True, tol=tol, max_steps=max_steps)
    m0, S0 = model.prior_for(f, zn)
    Xt, yt = X[:, pool:], y[:, pool:]
    err = {a: np.full((P, len(grid)), math.nan) for a in ARMS}
    cover = np.full((P, len(grid)), math.nan)
    A_rest, b_rest = A_all[keep].sum(1), b_all[keep].sum(1)
    low: list[np.ndarray] = []
    high: list[np.ndarray] = []
    for g, k in enumerate(grid):
        Xk, yk = X[:, :k], y[:, :k]
        A, b, c = np.swapaxes(Xk, -1, -2) @ Xk, np.einsum("pnd,pn->pd", Xk, yk), (yk ** 2).sum(-1)
        m, V, s2, nu = model.posterior(m0, S0, A, b, c, np.full(P, float(k)), f.nu0, f.s0_2)
        err["prior_own"][:, g] = _rmse(np.einsum("ptd,pd->pt", Xt, m), yt)
        err["prior"][:, g] = _rmse(np.einsum("ptd,pd->pt", Xt, m0), yt)
        _, lo, hi = model.predictive(m, V, Xt, s2, nu, level=0.8)
        cover[:, g] = np.mean((yt >= lo) & (yt <= hi), axis=-1)
        err["pooled"][:, g] = _rmse(np.einsum("ptd,pd->pt", Xt, own.pooled(A_rest + A, b_rest + b)), yt)
        if k >= own.MIN_OWN_HITS:
            r = own.ridge(Xk[..., 1:], yk[..., None])
            err["own"][:, g] = _rmse(r.predict(Xt[..., 1:])[..., 0], yt)
            low.append(r.alpha[..., 0] <= own.ALPHAS[0] * k * (1 + 1e-9))
            high.append(r.alpha[..., 0] >= own.ALPHAS[-1] * k * (1 - 1e-9))
    edge = {"low": float(np.mean(low)), "high": float(np.mean(high)), "fits": int(np.size(low))} if low else {}
    return Curves(grid=grid, err=err, coverage=cover, tau2=f.tau2, W=f.W, max_decrease=f.max_decrease,
                  steps=f.steps, label=label, notes=notes, alpha_edge=edge)


@dataclass
class Player:
    """One player's hits for one outcome, in their own units, and their body metrics (may be all nan)."""

    name: str
    X: np.ndarray  # (n, F) features
    y: np.ndarray  # (n,)
    metrics: np.ndarray  # (metrics,)
    label: str = "MEASURED"


def lopo_players(players: list[Player], grid: tuple[int, ...], test_share: float, rng: np.random.Generator,
                 *, use_metrics: bool = True, min_players_for_metrics: int = 8, shrink: bool = True,
                 tol: float = FIT_TOL, max_steps: int = FIT_STEPS) -> tuple[Curves, list[dict[str, Any]]]:
    """Leave one player out on real or table-built players (any number of hits each), one fold at a time.

    Every fold fits model.Scaler on the other players' hits only, standardises body metrics on the other
    players only (and uses them only when at least min_players_for_metrics players train), and never sees the
    held-out player's hits. The own learner is the repo's own Ridge class. Returns the curves and one record
    per fold (how many hits each part used)."""
    P = len(players)
    if P < 2:
        raise CurvesError("leaving one player out needs at least two players")
    G = len(grid)
    err = {a: np.full((P, G), math.nan) for a in ARMS}
    cover = np.full((P, G), math.nan)
    tau2s, Ws, worst, steps, notes, folds = [], [], 0.0, 0, [], []
    for p, held in enumerate(players):
        others = [q for i, q in enumerate(players) if i != p]
        sc = model.Scaler.fit(np.concatenate([q.X for q in others]), np.concatenate([q.y for q in others]))
        st = model.Stats.from_players([sc.design(q.X) for q in others], [sc.y(q.y) for q in others])
        metrics_on = use_metrics and len(others) >= min_players_for_metrics
        if metrics_on:
            zsc = ZScaler.fit(np.stack([q.metrics for q in others]))
            Z, z_new = zsc.z(np.stack([q.metrics for q in others])), zsc.z(held.metrics[None])[0]
        else:
            Z, z_new = np.ones((len(others), 1)), np.ones(1)
        f = model.fit(st, Z, shrink=shrink if Z.shape[1] > 1 else False, accelerate=True, tol=tol,
                      max_steps=max_steps)
        worst, steps = max(worst, f.max_decrease), steps + f.steps
        tau2s.append(f.tau2)
        Ws.append(f.W)
        m0, S0 = model.prior_for(f, z_new)
        order = rng.permutation(len(held.y))
        n_test = max(2, int(round(test_share * len(order))))
        test_idx, pool_idx = order[-n_test:], order[:-n_test]
        Dt, yt = sc.design(held.X[test_idx]), held.y[test_idx]
        pool_D, pool_y = sc.design(held.X[pool_idx]), sc.y(held.y[pool_idx])
        A_rest, b_rest = st.A.sum(0), st.b.sum(0)
        for g, k in enumerate(grid):
            if k > len(pool_idx):
                continue
            D, ys = pool_D[:k], pool_y[:k]
            A, b, c = D.T @ D, D.T @ ys, float(ys @ ys)
            m, V, s2, nu = model.posterior(m0, S0, A, b, c, float(k), f.nu0, f.s0_2)
            err["prior_own"][p, g] = float(_rmse(sc.y_back(Dt @ m), yt))
            err["prior"][p, g] = float(_rmse(sc.y_back(Dt @ m0), yt))
            _, lo, hi = model.predictive(m, V, Dt, s2, nu, level=0.8)
            cover[p, g] = float(np.mean((yt >= sc.y_back(lo)) & (yt <= sc.y_back(hi))))
            err["pooled"][p, g] = float(_rmse(sc.y_back(Dt @ own.pooled(A_rest + A, b_rest + b)), yt))
            if k >= own.MIN_OWN_HITS:
                rf = own.repo_ridge(held.X[pool_idx][:k], held.y[pool_idx][:k])
                err["own"][p, g] = float(_rmse(rf.mean(held.X[test_idx]), yt))
        folds.append({"held_out": held.name, "train_players": len(others),
                      "train_hits": int(sum(len(q.y) for q in others)), "pool_hits": int(len(pool_idx)),
                      "test_hits": int(n_test), "body_metrics_used": bool(metrics_on and Z.shape[1] > 1)})
    if any(not fo["body_metrics_used"] for fo in folds) and use_metrics:
        notes.append(f"body metrics used only when at least {min_players_for_metrics} players train")
    label = "MOCK" if any(q.label == "MOCK" for q in players) else "PREDICTED"
    same = len({w.shape for w in Ws}) == 1
    Wall = np.stack(Ws) if same else np.array(Ws, dtype=object)  # folds may keep different body metrics
    return Curves(grid=tuple(grid), err=err, coverage=cover, tau2=np.stack(tau2s), W=Wall, max_decrease=worst,
                  steps=steps, label=label, notes=notes), folds


__all__ = ["ARMS", "BOOTSTRAPS", "Curves", "CurvesError", "INTERVAL", "Player", "Worth", "crossing", "lopo_arrays",
           "lopo_players", "nanmedian", "worth"]
