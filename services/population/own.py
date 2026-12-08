"""The own-data-only learner (the repo's Ridge, many fits at once) and the all-players-pooled fit. Owner: aryan.

Own-data-only is what Ghost does today: model.learners.Ridge on the player's own hits and nothing else. On
hit tables the pipeline calls that class itself. The simulations need hundreds of thousands of such fits,
so ridge() here is the same recipe written for stacks of arrays (own mean and spread, the penalty picked by
leave-one-out error from the same list of penalties, the first best one kept); a test holds it to the repo's
class. Both give a slope's uncertainty the same way, by reading the ridge fit as a Bayes fit:

    covariance of the standardised slopes = s^2 (Xs'Xs + alpha I)^-1,   s^2 = the leave-one-out mean squared error

All-players-pooled is one least-squares line through everybody's hits, as if they were one player.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from model.learners import FittedRidge
from model.learners import Ridge as RepoRidge

ALPHAS = RepoRidge.ALPHAS  # times the number of hits, as in the repo
MIN_OWN_HITS = 3  # below this the own-data-only learner gives no answer


class OwnError(ValueError):
    """The own-data-only fit can't run on this input; the message says what to change."""


@dataclass(frozen=True)
class RidgeFits:
    """A stack of ridge fits. K outcomes share each X; F features."""

    mu: np.ndarray  # (..., F) the hits' own mean
    sd: np.ndarray  # (..., F) and spread
    coef: np.ndarray  # (..., K, F) on standardised features
    intercept: np.ndarray  # (..., K)
    alpha: np.ndarray  # (..., K) the penalty chosen
    loo_mse: np.ndarray  # (..., K) its leave-one-out mean squared error
    slope: np.ndarray  # (..., K, F) outcome units per feature unit
    slope_var: np.ndarray  # (..., K, F) and its variance

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predictions for rows X (..., m, F): (..., m, K)."""
        Xs = (np.asarray(X, float) - self.mu[..., None, :]) / self.sd[..., None, :]
        return self.intercept[..., None, :] + np.einsum("...mf,...kf->...mk", Xs, self.coef)


def ridge(X: np.ndarray, Y: np.ndarray) -> RidgeFits:
    """The repo's Ridge.fit for stacks: X (..., n, F), Y (..., n, K). Every stack entry has the same n."""
    X, Y = np.asarray(X, float), np.asarray(Y, float)
    if X.ndim < 2 or Y.shape[:-1] != X.shape[:-1]:
        raise OwnError(f"ridge needs X (..., hits, features) and Y (..., hits, outcomes), got {X.shape} and {Y.shape}")
    n = X.shape[-2]
    if n < 2:
        raise OwnError("ridge needs at least two hits")
    mu, sd = X.mean(axis=-2), X.std(axis=-2)
    sd = np.where(sd > 1e-12, sd, 1.0)
    Xs = (X - mu[..., None, :]) / sd[..., None, :]
    ym = Y.mean(axis=-2)
    Yc = Y - ym[..., None, :]
    lam, Q = np.linalg.eigh(np.swapaxes(Xs, -1, -2) @ Xs)
    lam = np.maximum(lam, 0.0)
    T = Xs @ Q
    TtY = np.swapaxes(T, -1, -2) @ Yc  # (..., F, K)
    K, alphas = Y.shape[-1], ALPHAS * n
    w = 1.0 / (lam[..., None] + alphas)  # (..., F, alphas)
    h = np.clip((T ** 2) @ w + 1.0 / n, 0.0, 1.0 - 1e-9)  # (..., n, alphas); the intercept adds 1/n
    fitted = T @ (w[..., :, :, None] * TtY[..., :, None, :]).reshape(*w.shape[:-1], -1)  # (..., n, alphas * K)
    loo = (Yc[..., None, :] - fitted.reshape(*h.shape, K)) / (1.0 - h)[..., None]
    err = np.einsum("...nak,...nak->...ak", loo, loo) / n  # (..., alphas, K)
    pick = err.argmin(axis=-2)  # the first of equal penalties, as the repo keeps it
    best_err = np.take_along_axis(err, pick[..., None, :], axis=-2)[..., 0, :]
    best_alpha = alphas[pick]
    wk = 1.0 / (lam[..., None, :] + best_alpha[..., :, None])  # (..., K, F)
    coef = np.einsum("...jf,...kf,...fk->...kj", Q, wk, TtY)
    cov_diag = np.einsum("...jf,...kf->...kj", Q ** 2, wk)
    return RidgeFits(mu=mu, sd=sd, coef=coef, intercept=ym, alpha=best_alpha, loo_mse=best_err,
                     slope=coef / sd[..., None, :], slope_var=best_err[..., None] * cov_diag / sd[..., None, :] ** 2)


def repo_ridge(X: np.ndarray, y: np.ndarray) -> FittedRidge:
    """The repo's own Ridge on one player's hits (what the pipeline on hit tables uses)."""
    X, y = np.asarray(X, float), np.asarray(y, float)
    if X.ndim != 2 or len(X) != len(y) or len(y) < MIN_OWN_HITS:
        raise OwnError(f"the own-data-only fit needs at least {MIN_OWN_HITS} hits, got X {X.shape} and y {y.shape}")
    return RepoRidge().fit(X, y)


def bayes_cov(fit: FittedRidge, X: np.ndarray) -> np.ndarray:
    """The ridge fit read as a Bayes fit: the covariance of [intercept, standardised slopes], (F + 1, F + 1).
    X is the rows the fit was made on. The intercept (the mean outcome) is independent of the slopes."""
    X = np.asarray(X, float)
    n, F = X.shape
    Xs = (X - fit.mu) / fit.sd
    s2 = float(np.mean(fit.loo_resid ** 2))
    cov = np.zeros((F + 1, F + 1))
    cov[0, 0] = s2 / n
    cov[1:, 1:] = s2 * np.linalg.inv(Xs.T @ Xs + fit.alpha * np.eye(F))
    return cov


def pooled(A: np.ndarray, b: np.ndarray) -> np.ndarray:
    """One least-squares fit to everybody's hits at once: coefficients (..., d) from the summed x'x (..., d, d)
    and x'y (..., d). A whisker of ridge keeps it defined when the hits don't pin every coefficient down."""
    A, b = np.asarray(A, float), np.asarray(b, float)
    d = A.shape[-1]
    lam = 1e-9 * np.trace(A, axis1=-2, axis2=-1)[..., None, None] / d + 1e-12
    return np.linalg.solve(A + lam * np.eye(d), b[..., None])[..., 0]


__all__ = ["ALPHAS", "MIN_OWN_HITS", "OwnError", "RidgeFits", "bayes_cov", "pooled", "repo_ridge", "ridge"]
