"""Ridge regression, a k-nearest-neighbours baseline, and scoring with whole blocks held out. Owner: aryan.

Pure numpy. Everything that learns from data is fitted on the training rows only, inside each fold:
1. loudness: each feature's straight-line fit on loudness L, F = b0 + b1 L, is removed (the residual is kept), so
   a louder or quieter hit does not read as a contact change (spec, step 2);
2. scaling: each residual column is centred and divided by its spread;
3. the setting: the ridge penalty (17 values, 1e-3 to 1e5) or the neighbour count (5, 10, 20, 40) is chosen by
   leaving one training block out at a time. A choice at the end of its grid is counted and reported.
Scoring leaves one whole block out at a time (a block's hits share a phone spot, string tension and microphone),
pools every held-out prediction, and computes
    R^2 = 1 - sum (y - y_hat)^2 / sum (y - mean y)^2      (contact distance from the sweet spot)
    AUC = P(score of an off-centre hit > score of a clean hit), ties counted half (Mann-Whitney)
with "off-centre" meaning a labelled distance over 4 cm. The score is the held-out prediction less its fold's
intercept (the training blocks' mean label). The intercept is the same for every hit of a held-out block and says
nothing about any hit, but it is lower when the held-out block's own labels are higher (the overall mean is
fixed), so pooled raw predictions rank blocks against their labels. On development seeds that widened the null
AUC's spread; this was changed before the plan was committed (docs/frontier/SOUNDPRINT.md, section 2), and
validate still prints the raw pooled AUC as REPORT rows (S2p, S5p).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from soundprint.core import OFF_CENTRE_M, SoundprintError

ALPHAS = tuple(float(a) for a in np.logspace(-3, 5, 17))
NEIGHBOURS = (5, 10, 20, 40)


class ModelError(SoundprintError):
    """Too few hits or blocks to fit or score."""


@dataclass(frozen=True)
class Prep:
    """The loudness lines and the scaling, fitted on training rows."""

    b0: np.ndarray
    b1: np.ndarray
    mu: np.ndarray
    sd: np.ndarray
    loudness: bool

    def apply(self, X: np.ndarray, L: np.ndarray) -> np.ndarray:
        R = X - (self.b0 + np.outer(L, self.b1)) if self.loudness else X
        return (R - self.mu) / self.sd


def fit_prep(X: np.ndarray, L: np.ndarray, loudness: bool = True) -> Prep:
    p = X.shape[1]
    if loudness:
        A = np.column_stack([np.ones(len(L)), L])
        coef, *_ = np.linalg.lstsq(A, X, rcond=None)
        b0, b1 = coef[0], coef[1]
        R = X - A @ coef
    else:
        b0, b1, R = np.zeros(p), np.zeros(p), X
    mu = R.mean(axis=0)
    sd = R.std(axis=0)
    sd = np.where(sd > 1e-12, sd, 1.0)
    return Prep(b0=b0, b1=b1, mu=mu, sd=sd, loudness=loudness)


def ridge_path(Z: np.ndarray, y: np.ndarray, alphas: tuple[float, ...]) -> tuple[np.ndarray, float]:
    """Ridge weights for every penalty (rows of the result) on centred, scaled Z, and the intercept (mean y)."""
    ybar = float(y.mean())
    s, V = np.linalg.eigh(Z.T @ Z)
    r = V.T @ (Z.T @ (y - ybar))
    W = np.array([V @ (r / (s + a)) for a in alphas])
    return W, ybar


def _folds(groups: np.ndarray) -> list[np.ndarray]:
    return [groups == g for g in np.unique(groups)]


def _inner_best(X: np.ndarray, L: np.ndarray, y: np.ndarray, groups: np.ndarray, method: str,
                loudness: bool) -> tuple[int, bool]:
    """Index of the best setting by leaving one training block out, and whether it sits at the end of the grid."""
    grid = ALPHAS if method == "ridge" else NEIGHBOURS
    sse = np.zeros(len(grid))
    for test in _folds(groups):
        tr = ~test
        prep = fit_prep(X[tr], L[tr], loudness)
        Ztr, Zte = prep.apply(X[tr], L[tr]), prep.apply(X[test], L[test])
        if method == "ridge":
            W, ybar = ridge_path(Ztr, y[tr], grid)
            pred = ybar + Zte @ W.T  # (n_test, n_grid)
        else:
            pred = np.column_stack([knn_predict(Ztr, y[tr], Zte, k) for k in grid])
        sse += ((pred - y[test, None]) ** 2).sum(axis=0)
    best = int(np.argmin(sse))
    return best, best in (0, len(grid) - 1)


def knn_predict(Ztr: np.ndarray, ytr: np.ndarray, Zte: np.ndarray, k: int) -> np.ndarray:
    k = min(k, len(ytr))
    d2 = (Zte**2).sum(1)[:, None] - 2.0 * Zte @ Ztr.T + (Ztr**2).sum(1)[None, :]
    idx = np.argpartition(d2, k - 1, axis=1)[:, :k]
    return ytr[idx].mean(axis=1)


@dataclass
class Fitted:
    """A model fitted on every given row (for predicting new hits)."""

    method: str
    prep: Prep
    setting: float
    at_edge: bool
    w: np.ndarray | None = None
    b: float = 0.0
    Ztr: np.ndarray | None = None
    ytr: np.ndarray | None = None

    def predict(self, X: np.ndarray, L: np.ndarray) -> np.ndarray:
        Z = self.prep.apply(np.atleast_2d(X), np.atleast_1d(L))
        if self.method == "ridge":
            return self.b + Z @ self.w
        return knn_predict(self.Ztr, self.ytr, Z, int(self.setting))


def fit(X: np.ndarray, L: np.ndarray, y: np.ndarray, groups: np.ndarray, method: str = "ridge",
        loudness: bool = True) -> Fitted:
    """Fit on these rows; the setting is chosen by leaving one of these rows' blocks out at a time."""
    if method not in ("ridge", "knn"):
        raise ModelError(f"unknown method {method!r}: use 'ridge' or 'knn'")
    if len(np.unique(groups)) < 2:
        raise ModelError("at least two blocks are needed to choose the model's setting by leaving a block out")
    best, edge = _inner_best(X, L, y, groups, method, loudness)
    prep = fit_prep(X, L, loudness)
    Z = prep.apply(X, L)
    if method == "ridge":
        W, ybar = ridge_path(Z, y, (ALPHAS[best],))
        return Fitted("ridge", prep, ALPHAS[best], edge, w=W[0], b=ybar)
    return Fitted("knn", prep, float(NEIGHBOURS[best]), edge, Ztr=Z, ytr=y.copy())


@dataclass
class Scored:
    """Held-out predictions for every row (each from a model that never saw that row's block)."""

    y: np.ndarray
    pred: np.ndarray
    groups: np.ndarray
    offset: np.ndarray  # per row: the mean label of the training blocks that predicted it (the fold's intercept)
    settings: list[float] = field(default_factory=list)
    at_edge: int = 0

    @property
    def r2(self) -> float:
        return r_squared(self.y, self.pred)

    @property
    def auc(self) -> float:
        """Hits ranked by prediction less the fold's intercept (see the module docstring)."""
        return auc(self.y > OFF_CENTRE_M, self.pred - self.offset)

    @property
    def auc_pooled(self) -> float:
        """Hits ranked by the raw pooled predictions, fold intercepts included (REPORT only)."""
        return auc(self.y > OFF_CENTRE_M, self.pred)

    def balanced_accuracy(self, threshold: float = OFF_CENTRE_M) -> float:
        pos = self.y > threshold
        call = self.pred > threshold
        if pos.all() or (~pos).all():
            return float("nan")
        return 0.5 * (float(call[pos].mean()) + float((~call[~pos]).mean()))


def cross_validate(X: np.ndarray, L: np.ndarray, y: np.ndarray, groups: np.ndarray, method: str = "ridge",
                   loudness: bool = True) -> Scored:
    """Leave one block out at a time; everything is fitted inside the training blocks (see the docstring)."""
    blocks = np.unique(groups)
    if len(blocks) < 3:
        raise ModelError(f"{len(blocks)} block(s): scoring with a block held out needs at least 3 (two to choose the "
                         "setting inside each training fold)")
    pred = np.full(len(y), np.nan)
    offset = np.full(len(y), np.nan)
    settings, edges = [], 0
    for test in _folds(groups):
        m = fit(X[~test], L[~test], y[~test], groups[~test], method, loudness)
        pred[test] = m.predict(X[test], L[test])
        offset[test] = float(y[~test].mean())
        settings.append(m.setting)
        edges += int(m.at_edge)
    return Scored(y=y.copy(), pred=pred, groups=groups.copy(), offset=offset, settings=settings, at_edge=edges)


def r_squared(y: np.ndarray, pred: np.ndarray) -> float:
    ss = float(((y - y.mean()) ** 2).sum())
    if ss <= 0:
        return float("nan")
    return 1.0 - float(((y - pred) ** 2).sum()) / ss


def auc(positive: np.ndarray, score: np.ndarray) -> float:
    """Mann-Whitney AUC with ties counted half. NaN when one class is empty."""
    positive = np.asarray(positive, bool)
    score = np.asarray(score, float)
    n1, n0 = int(positive.sum()), int((~positive).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    order = np.argsort(score, kind="mergesort")
    ranks = np.empty(len(score))
    s = score[order]
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        ranks[order[i : j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return float((ranks[positive].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def shuffle_within_blocks(y: np.ndarray, groups: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    out = y.copy()
    for g in np.unique(groups):
        idx = np.nonzero(groups == g)[0]
        out[idx] = y[rng.permutation(idx)]
    return out


__all__ = ["ALPHAS", "Fitted", "ModelError", "NEIGHBOURS", "Prep", "Scored", "auc", "cross_validate", "fit",
           "fit_prep", "knn_predict", "r_squared", "ridge_path", "shuffle_within_blocks"]
