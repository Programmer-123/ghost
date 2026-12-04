"""Ridge for many target columns at once, penalty chosen by leave-one-block-out CV on training rows. Owner: aryan.

Everything that learns from data happens on the training rows only: the feature means and spreads, the penalty, the
weights. The intercept is not penalised. Written in the dual (kernel) form, so 9,996 features cost no more than
three, and vectorised over target columns, so a permutation test's hundreds of shuffled columns share one fit.

With Z the training features after scaling (each column mean 0, spread 1) and K = Z Z^T = U diag(s) U^T:

    fitted values  y_hat = mean(y) + U diag(s / (s + a)) U^T (y - mean(y))          (hat matrix H)
    held-out rows  y_new = mean(y) + K_new U diag(1 / (s + a)) U^T (y - mean(y))     (K_new = Z_new Z^T)
    block G left out, exactly:  e_G = (I - H_GG)^-1 (y_G - y_hat_G)

The penalty a is tried over GRID times trace(K) / n, so the grid scales with the number of features, and the value
with the smallest leave-one-block-out squared error is kept, separately for every column.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

GRID = 10.0 ** np.linspace(-4.0, 4.0, 13)  # penalties, as multiples of trace(K) / n (the mean squared row length)
EIG_TOL = 1e-10  # eigenvalues below this share of the largest are dropped as zero
CONSTANT_TOL = 1e-9  # a training column whose spread is below this (relative to its size) is treated as constant


class RidgeError(ValueError):
    """Training data the ridge can't fit."""


@dataclass(frozen=True)
class Scaler:
    """Each feature's training mean and spread; a constant column keeps spread 1 and so stays at 0."""

    mean: np.ndarray
    scale: np.ndarray

    def apply(self, Z: np.ndarray) -> np.ndarray:
        return (Z - self.mean) / self.scale


def fit_scaler(Z: np.ndarray) -> Scaler:
    """Means and spreads of the training rows Z (rows, features)."""
    mean = Z.mean(axis=0)
    sd = Z.std(axis=0)
    constant = sd <= CONSTANT_TOL * np.maximum(1.0, np.abs(mean))
    return Scaler(mean=mean, scale=np.where(constant, 1.0, sd))


@dataclass
class Decomposition:
    """One training set's kernel, ready for any number of target columns."""

    U: np.ndarray  # (n_train, r)
    s: np.ndarray  # (r,)
    level: float  # trace(K) / n_train: GRID is in multiples of this
    inner: list[np.ndarray]  # row indices (into the training rows) of each inner block
    K_new: np.ndarray | None  # (n_new, n_train) kernel between new rows and training rows, or None

    @property
    def rank(self) -> int:
        return int(self.s.size)


def decompose(Z_train: np.ndarray, groups_train: np.ndarray, Z_new: np.ndarray | None = None,
              scaler: Scaler | None = None) -> tuple[Decomposition, Scaler]:
    """Scale on the training rows, build the kernel and its eigen-decomposition."""
    Z_train = np.asarray(Z_train, dtype=float)
    if Z_train.ndim != 2 or Z_train.shape[0] < 3:
        raise RidgeError(f"ridge needs a 2-D feature table with at least 3 training rows, not shape {Z_train.shape}")
    if not np.isfinite(Z_train).all():
        raise RidgeError("a training feature is NaN or infinite: drop that row or column first")
    scaler = fit_scaler(Z_train) if scaler is None else scaler
    Zs = scaler.apply(Z_train)
    K = Zs @ Zs.T
    s, U = np.linalg.eigh(K)
    keep = s > EIG_TOL * max(float(s[-1]), 0.0)
    if not keep.any():
        U, s = np.zeros((Z_train.shape[0], 0)), np.zeros(0)
    else:
        U, s = U[:, keep], s[keep]
    groups_train = np.asarray(groups_train)
    inner = [np.flatnonzero(groups_train == g) for g in dict.fromkeys(groups_train.tolist())]
    if len(inner) < 2:
        raise RidgeError("the penalty is chosen by leaving one training block out at a time, so the training rows "
                         f"need at least 2 blocks, not {len(inner)}: record or keep more blocks")
    level = float(np.trace(K)) / Z_train.shape[0]
    K_new = None if Z_new is None else scaler.apply(np.asarray(Z_new, dtype=float)) @ Zs.T
    return Decomposition(U=U, s=s, level=level if level > 0 else 1.0, inner=inner, K_new=K_new), scaler


@dataclass
class CVResult:
    """The chosen penalty per column, its inner score, and predictions for the new rows."""

    alpha_index: np.ndarray  # (m,) index into GRID
    alpha: np.ndarray  # (m,) the penalty itself
    cv_mse: np.ndarray  # (len(GRID), m) leave-one-block-out mean squared error inside the training rows
    pred_new: np.ndarray | None  # (n_new, m)
    inner_pred: np.ndarray | None  # (n_train, m) each training row predicted with its inner block left out, if asked


def _inner_inverses(dec: Decomposition, f: np.ndarray, n: int) -> list[np.ndarray]:
    """(I - H_GG)^-1 for every inner block at one penalty (f = s / (s + a)); NaN where it can't be inverted."""
    out = []
    for rows in dec.inner:
        Ug = dec.U[rows]
        A = np.eye(rows.size) - (1.0 / n + (Ug * f) @ Ug.T)
        try:
            out.append(np.linalg.inv(A))
        except np.linalg.LinAlgError:
            out.append(np.full((rows.size, rows.size), np.nan))
    return out


def cross_validate(dec: Decomposition, Y_train: np.ndarray, grid: np.ndarray = GRID,
                   inner_pred: bool = False) -> CVResult:
    """Choose each column's penalty by exact leave-one-block-out CV and predict the new rows with it."""
    Y = np.asarray(Y_train, dtype=float)
    one_column = Y.ndim == 1
    if one_column:
        Y = Y[:, None]
    n, m = Y.shape
    if not np.isfinite(Y).all():
        raise RidgeError("a training target is NaN or infinite: drop that row first")
    ybar = Y.mean(axis=0)
    Yc = Y - ybar
    P = dec.U.T @ Yc  # (r, m)
    alphas = dec.level * np.asarray(grid, dtype=float)
    sse = np.empty((alphas.size, m))
    for a, alpha in enumerate(alphas):
        f = dec.s / (dec.s + alpha)
        R = Yc - dec.U @ (f[:, None] * P)  # training residuals
        total = np.zeros(m)
        for rows, M in zip(dec.inner, _inner_inverses(dec, f, n)):
            E = M @ R[rows]
            total += np.einsum("ij,ij->j", E, E)
        sse[a] = total
    sse = np.where(np.isfinite(sse), sse, np.inf)
    # On a tie the larger penalty wins: search the grid from the top down.
    best = alphas.size - 1 - np.argmin(sse[::-1], axis=0)
    pred_new = None
    if dec.K_new is not None:
        Q = dec.K_new @ dec.U  # (n_new, r)
        pred_new = np.empty((Q.shape[0], m))
        for a in np.unique(best):
            cols = np.flatnonzero(best == a)
            pred_new[:, cols] = ybar[cols] + Q @ (P[:, cols] / (dec.s + alphas[a])[:, None])
    inner = None
    if inner_pred:
        inner = np.empty((n, m))
        for a in np.unique(best):
            cols = np.flatnonzero(best == a)
            f = dec.s / (dec.s + alphas[a])
            R = Yc[:, cols] - dec.U @ (f[:, None] * P[:, cols])
            for rows, M in zip(dec.inner, _inner_inverses(dec, f, n)):
                inner[np.ix_(rows, cols)] = Y[np.ix_(rows, cols)] - M @ R[rows]
    cv_mse = sse / n
    if one_column:
        return CVResult(alpha_index=best, alpha=alphas[best], cv_mse=cv_mse[:, 0],
                        pred_new=None if pred_new is None else pred_new[:, 0],
                        inner_pred=None if inner is None else inner[:, 0])
    return CVResult(alpha_index=best, alpha=alphas[best], cv_mse=cv_mse, pred_new=pred_new, inner_pred=inner)


def fit_predict(Z_train: np.ndarray, Y_train: np.ndarray, groups_train: np.ndarray, Z_new: np.ndarray,
                grid: np.ndarray = GRID) -> CVResult:
    """Scale, decompose and cross-validate on the training rows, then predict Z_new."""
    dec, _ = decompose(Z_train, groups_train, Z_new)
    return cross_validate(dec, Y_train, grid)


@dataclass(frozen=True)
class RidgeModel:
    """One fitted column, in the primal form a single prediction needs: intercept + scaled features . weights."""

    scaler: Scaler
    weights: np.ndarray  # (features,)
    intercept: float
    alpha: float
    alpha_index: int

    def predict(self, Z: np.ndarray) -> np.ndarray:
        return self.intercept + self.scaler.apply(np.asarray(Z, dtype=float)) @ self.weights


def fit_model(Z_train: np.ndarray, y_train: np.ndarray, groups_train: np.ndarray,
              grid: np.ndarray = GRID) -> RidgeModel:
    """Fit one target column: penalty by inner leave-one-block-out CV, then weights on all training rows."""
    Z_train = np.asarray(Z_train, dtype=float)
    dec, scaler = decompose(Z_train, groups_train)
    cv = cross_validate(dec, np.asarray(y_train, dtype=float), grid)
    a = int(np.atleast_1d(cv.alpha_index)[0])
    alpha = float(np.atleast_1d(cv.alpha)[0])
    y = np.asarray(y_train, dtype=float)
    yc = y - y.mean()
    Zs = scaler.apply(Z_train)
    weights = Zs.T @ (dec.U @ ((dec.U.T @ yc) / (dec.s + alpha)))
    return RidgeModel(scaler=scaler, weights=weights, intercept=float(y.mean()), alpha=alpha, alpha_index=a)


__all__ = ["CVResult", "Decomposition", "GRID", "RidgeError", "RidgeModel", "Scaler", "cross_validate", "decompose",
           "fit_model", "fit_predict", "fit_scaler"]
