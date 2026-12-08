"""The solver's linear algebra: a banded matrix with a dense border, factorised without ever filling in. Owner: aryan.

The normal equations of a swing have this shape (x = per-frame unknowns, s = shared ones):

    [ A   B ] [x]   [a]        A: n x n, symmetric, banded (a frame only talks to the next frame)
    [ B^T C ] [s] = [c]        B: n x k dense, C: k x k dense, k small (bone lengths, mounting, bias)

A = L L^T by LAPACK's banded Cholesky. Then Y = L^-1 B and the small Schur complement S = C - Y^T Y give

    s = S^-1 (c - Y^T L^-1 a)        x = L^-T (L^-1 a - Y s)

The covariance of a few numbers f = G^T [x; s] (the Laplace approximation's read-offs) needs only forward
substitutions, because cov = G^T H^-1 G = W^T W + T^T S^-1 T with W = L^-1 G_x and T = G_s - Y^T W. The whole
inverse is never formed.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import cho_factor, cho_solve, cholesky_banded, lapack

from fusion.config import FusionError


class NotPositiveDefinite(FusionError):
    """The matrix has a direction no factor says anything about (or the damping is too small)."""


class BorderedBand:
    """A symmetric positive-definite matrix [[A, B], [B^T, C]], A banded, held factorised."""

    def __init__(self, ab: np.ndarray, B: np.ndarray, C: np.ndarray) -> None:
        """ab: (u + 1, n) the lower band of A (ab[i - j, j] = A[i, j]); B: (n, k); C: (k, k)."""
        self.n, self.k = ab.shape[1], C.shape[0]
        try:
            self.cb = np.asfortranarray(cholesky_banded(ab, lower=True, check_finite=False))
        except np.linalg.LinAlgError as err:
            raise NotPositiveDefinite("the banded part is not positive definite") from err
        self.Y = self._forward(np.asfortranarray(B)) if self.k else np.zeros((self.n, 0))
        self.S = None
        if self.k:
            S = C - self.Y.T @ self.Y
            try:
                self.S = cho_factor(S, lower=True, check_finite=False)
            except np.linalg.LinAlgError as err:
                raise NotPositiveDefinite("the shared part is not positive definite") from err

    def _forward(self, rhs: np.ndarray, first: int = 0) -> np.ndarray:
        """L^-1 rhs, for a right-hand side that is zero above row `first` (only the rows from there are given)."""
        x, info = lapack.dtbtrs(self.cb[:, first:], rhs, uplo="L", trans="N", diag="N")
        if info != 0:
            raise NotPositiveDefinite("the banded triangular solve failed")
        return x

    def _backward(self, rhs: np.ndarray) -> np.ndarray:
        x, info = lapack.dtbtrs(self.cb, rhs, uplo="L", trans="T", diag="N")
        if info != 0:
            raise NotPositiveDefinite("the banded triangular solve failed")
        return x

    def solve(self, rhs: np.ndarray) -> np.ndarray:
        """The solution of the whole system for one right-hand side of length n + k."""
        w = self._forward(np.asfortranarray(rhs[:self.n, None]))[:, 0]
        if not self.k:
            return self._backward(np.asfortranarray(w[:, None]))[:, 0]
        s = cho_solve(self.S, rhs[self.n:] - self.Y.T @ w, check_finite=False)
        x = self._backward(np.asfortranarray((w - self.Y @ s)[:, None]))[:, 0]
        return np.concatenate([x, s])

    def covariance(self, Gx: np.ndarray, Gs: np.ndarray, first: int = 0) -> np.ndarray:
        """G^T H^-1 G for columns G = [Gx; Gs], where Gx's rows start at row `first` of the banded part and every
        row of the banded part before or after them is zero. Gx: (rows, f); Gs: (k, f). Returns (f, f)."""
        f = Gx.shape[1]
        if Gx.shape[0] == 0 or first >= self.n:  # nothing in the banded part: only the border's own block
            return Gs.T @ cho_solve(self.S, Gs, check_finite=False) if self.k else np.zeros((f, f))
        tail = np.zeros((self.n - first, f), order="F")
        tail[:Gx.shape[0]] = Gx
        W = self._forward(tail, first)
        cov = W.T @ W
        if self.k:
            T = Gs - self.Y[first:].T @ W
            cov = cov + T.T @ cho_solve(self.S, T, check_finite=False)
        return cov

    def log_det(self) -> float:
        """The log of the matrix's determinant."""
        out = 2.0 * float(np.sum(np.log(self.cb[0])))
        if self.k:
            out += 2.0 * float(np.sum(np.log(np.diag(self.S[0]))))
        return out


def dense(ab: np.ndarray, B: np.ndarray, C: np.ndarray) -> np.ndarray:
    """The same matrix written out in full (for tests and small problems only)."""
    u, n = ab.shape[0] - 1, ab.shape[1]
    k = C.shape[0]
    H = np.zeros((n + k, n + k))
    for d in range(u + 1):
        i = np.arange(d, n)
        H[i, i - d] = ab[d, :n - d]
        H[i - d, i] = ab[d, :n - d]
    H[:n, n:], H[n:, :n], H[n:, n:] = B, B.T, C
    return H


__all__ = ["BorderedBand", "NotPositiveDefinite", "dense"]
