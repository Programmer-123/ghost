"""Instrumental-variable estimators in numpy: two-stage least squares, LIML and a jackknife IV. Owner: aryan.

The setting.  y = X b + W g + u.  X (n, m) holds the features an instruction was aimed at. They are "endogenous":
a mishit can move X and u together, so least squares of y on X is biased. Z (n, q) holds the instruments (one
indicator per instructed block). W (n, w) holds controls that are taken as given (an intercept, a time trend).
Instruments are valid when they move X (the first stage) and reach y ONLY through X (the exclusion
restriction). An instruction that also moves a feature left out of X breaks the second condition.

Everything is computed after W is taken out of y, X and Z by least squares (Frisch-Waugh). With P the
projection onto what is left of Z, and M = I - P:

    k-class   b(k) = (X'(I - k M) X)^-1  X'(I - k M) y        k = 0 is least squares, k = 1 is 2SLS
    LIML      k = the smallest root of  det([y X]'[y X] - k [y X]' M [y X]) = 0   (1 when q = m)
    JIVE      each hit's first-stage fit leaves that hit out:  xhat_i = (P X - h_i x_i) / (1 - h_i),
              h_i = P_ii, then  b = (Xhat' X)^-1 Xhat' y   (the "improved" JIVE: W is taken out first)

2SLS is biased towards least squares by about (q - m) / (first-stage F * q) of the gap: many weak instruments
pull it back to the within slope. LIML and JIVE do not have that pull, at the price of wider scatter.

Standard errors here are the textbook ones from hit noise with equal variance. They do not hold block noise.
sargan() checks whether the instruments disagree with each other by more than hit noise allows.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import linalg as sla
from scipy import stats as st

from causal.core import CausalError


@dataclass(frozen=True)
class IVFit:
    name: str
    coef: np.ndarray  # (m,)
    se: np.ndarray  # (m,) hit noise only
    k: float | None  # the k of the k-class (None for JIVE)
    resid_sd: float


@dataclass(frozen=True)
class Parts:
    """y, X and Z with the controls W taken out, and the projection of X on Z."""

    y: np.ndarray
    X: np.ndarray
    Z: np.ndarray
    PX: np.ndarray  # P X
    Py: np.ndarray  # P y
    h: np.ndarray  # diag(P)
    dof: int  # n - w - m
    n: int
    q: int  # rank of what is left of Z


def _resid(W: np.ndarray, A: np.ndarray) -> np.ndarray:
    coef, *_ = np.linalg.lstsq(W, A, rcond=None)
    return A - W @ coef


def parts(y: np.ndarray, X: np.ndarray, Z: np.ndarray, W: np.ndarray | None = None) -> Parts:
    y = np.asarray(y, float).ravel()
    n = len(y)
    X = np.asarray(X, float).reshape(n, -1)
    Z = np.asarray(Z, float).reshape(n, -1)
    W = np.ones((n, 1)) if W is None else np.asarray(W, float).reshape(n, -1)
    yr, Xr, Zr = _resid(W, y), _resid(W, X), _resid(W, Z)
    U, s, _ = np.linalg.svd(Zr, full_matrices=False)
    Q = U[:, s > 1e-10 * max(s.max(), 1e-300)]  # an orthonormal basis of the instruments
    m, q = X.shape[1], Q.shape[1]
    if q < m:
        raise CausalError(f"{q} usable instruments cannot identify {m} slopes: an instruction must move each "
                          "feature it is used for, and no two features may share exactly the same blocks")
    dof = n - W.shape[1] - m
    if dof < 1:
        raise CausalError("too few hits for the number of features and controls in the instrument fit")
    return Parts(yr, Xr, Zr, Q @ (Q.T @ Xr), Q @ (Q.T @ yr), (Q ** 2).sum(axis=1), dof, n, q)


def _solve(A: np.ndarray, b: np.ndarray, what: str) -> np.ndarray:
    if np.linalg.cond(A) > 1e12:
        raise CausalError(f"{what}: the instruments do not move the features apart from one another, so the "
                          "slopes are not identified")
    return np.linalg.solve(A, b)


def k_class(p: Parts, k: float, name: str = "k-class") -> IVFit:
    MX = p.X - p.PX
    A = p.X.T @ p.X - k * (p.X.T @ MX)
    b = p.X.T @ p.y - k * (MX.T @ p.y)
    coef = _solve(A, b, name)
    u = p.y - p.X @ coef
    s2 = float(u @ u) / p.dof
    cov = s2 * np.linalg.inv(A)  # the textbook k-class covariance under equal-variance hit noise
    return IVFit(name, coef, np.sqrt(np.maximum(np.diag(cov), 0.0)), float(k), float(np.sqrt(s2)))


def liml_k(p: Parts) -> float:
    """The smallest root k of det(Y'Y - k Y'MY) = 0 with Y = [y X]: at least 1, and exactly 1 when q = m."""
    Y = np.column_stack([p.y, p.X])
    PY = np.column_stack([p.Py, p.PX])
    A = Y.T @ Y
    B = A - PY.T @ PY  # Y' M Y
    try:
        return float(sla.eigh(A, B, eigvals_only=True, subset_by_index=[0, 0])[0])
    except (sla.LinAlgError, ValueError) as exc:
        raise CausalError("LIML: the instruments explain the features exactly, which real data never does: "
                          "check for a feature copied into the instruments") from exc


def two_sls(p: Parts) -> IVFit:
    return k_class(p, 1.0, "2SLS")


def liml(p: Parts) -> IVFit:
    return k_class(p, liml_k(p), "LIML")


def jive(p: Parts) -> IVFit:
    if np.any(p.h > 1.0 - 1.5 / p.n):  # a one-hit indicator, after the intercept is taken out, has h = 1 - 1/n
        raise CausalError("JIVE: an instrument picks out a single hit, so that hit cannot be left out: a block "
                          "used as an instrument needs at least two hits")
    Xh = (p.PX - p.h[:, None] * p.X) / (1.0 - p.h)[:, None]
    A = Xh.T @ p.X
    coef = _solve(A, Xh.T @ p.y, "JIVE")
    u = p.y - p.X @ coef
    s2 = float(u @ u) / p.dof
    Ai = np.linalg.inv(A)
    return IVFit("JIVE", coef, np.sqrt(np.maximum(np.diag(s2 * Ai @ (Xh.T @ Xh) @ Ai.T), 0.0)), None,
                 float(np.sqrt(s2)))


def first_stage(p: Parts) -> dict[str, np.ndarray | float]:
    """How strongly the instruments move each feature: the F statistic of the instruments in each feature's own
    first stage and their partial R squared, plus the Cragg-Donald statistic for all features together (with
    one feature it equals that feature's F). F near 1 means the instruments carry noise only."""
    MX = p.X - p.PX
    dof = p.n - (p.n - p.dof - p.X.shape[1]) - p.q  # n - w - q
    if dof < 1:
        raise CausalError("too few hits to judge the first stage")
    explained = (p.PX ** 2).sum(axis=0)
    left = (MX ** 2).sum(axis=0)
    F = (explained / p.q) / (left / dof)
    S = MX.T @ MX / dof
    L = np.linalg.cholesky(S)
    Li = np.linalg.inv(L)
    G = Li @ (p.PX.T @ p.PX) @ Li.T / p.q
    return {"F": F, "partial_r2": explained / (explained + left), "cragg_donald": float(np.linalg.eigvalsh(G).min()),
            "instruments": p.q, "dof": dof}


def sargan(p: Parts, coef: np.ndarray) -> dict[str, float]:
    """Do the instruments agree with one another? n * R^2 of the IV residuals on the instruments, chi-squared
    with (q - m) degrees of freedom under hit noise alone. A large value means block noise, a drift that is not
    a straight line, or an instruction that reached the ball through something other than its target feature.
    With q = m there is nothing to compare: dof 0 and no p."""
    u = p.y - p.X @ coef
    Pu = p.Py - p.PX @ coef
    dof = p.q - p.X.shape[1]
    J = p.n * float(Pu @ Pu) / float(u @ u)
    return {"J": J, "dof": dof, "p": float(st.chi2.sf(J, dof)) if dof > 0 else float("nan"),
            "ratio": J / dof if dof > 0 else float("nan")}


__all__ = ["IVFit", "Parts", "first_stage", "jive", "k_class", "liml", "liml_k", "parts", "sargan", "two_sls"]
