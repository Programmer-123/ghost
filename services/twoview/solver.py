"""A small damped Gauss-Newton solver shared by the path, racket and ball fits. Owner: aryan.

It minimises  sum_j rho(|r_j|) + (x - x_ref)' P (x - x_ref) / 2-style quadratic priors, where the
caller's `assemble(x)` returns the weighted residuals, their Jacobian and the robust cost. A step is
kept only if the cost falls; otherwise the damping grows (Levenberg-Marquardt). The solver stops when
the step is far smaller than the estimate's own standard deviation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from twoview.errors import FitError

HUBER_K = 2.5
Assemble = Callable[[np.ndarray], tuple[np.ndarray, np.ndarray, float]]


def huber(r: np.ndarray, robust: bool, k: float = HUBER_K) -> tuple[np.ndarray, float]:
    """Weights (n,) and total cost for whitened residual pairs (n, 2) under the Huber loss (or plain squares)."""
    size = np.linalg.norm(r, axis=1)
    if not robust:
        return np.ones(len(r)), float(size @ size)
    far = size > k
    cost = float(np.sum(np.where(far, 2 * k * size - k * k, size * size)))
    return np.where(far, k / np.maximum(size, 1e-12), 1.0), cost


@dataclass
class Solution:
    """Where the solver stopped, with the pieces the covariance and the sensitivities need."""

    x: np.ndarray
    cov: np.ndarray  # inverse of the normal matrix: the stated covariance
    cov_err: np.ndarray  # the spread of the estimate round a fixed truth: the smoothness brake is not counted as data
    J: np.ndarray = field(repr=False)
    cost: float
    iterations: int
    converged: bool


def solve(assemble: Assemble, x0: np.ndarray, P: np.ndarray, x_ref: np.ndarray, max_iter: int = 20,
          what: str = "fit", P_soft: np.ndarray | None = None) -> Solution:
    """Minimise the robust cost of `assemble` plus the quadratic prior (x - x_ref)' P (x - x_ref).

    P_soft is the part of P that is a smoothness brake and not knowledge about the truth. The stated
    covariance is inv(H) with H = J'J + P. The covariance of the estimate's error round a fixed, smooth truth
    is inv(H) (H - P_soft) inv(H): a little smaller, and what a Monte Carlo run of the simulator shows.
    """
    x = np.array(x0, float)

    def total(xx: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        r, J, c = assemble(xx)
        d = xx - x_ref
        return r, J, c + float(d @ P @ d)

    r, J, cost = total(x)
    lam, converged, it = 1e-7, False, 0
    for it in range(1, max_iter + 1):
        H = J.T @ J + P
        g = J.T @ r + P @ (x - x_ref)
        scale = np.diag(H).copy()
        scale[scale <= 0] = 1.0
        for _ in range(8):
            try:
                dx = -np.linalg.solve(H + lam * np.diag(scale), g)
            except np.linalg.LinAlgError:
                lam *= 100.0
                continue
            r_new, J_new, cost_new = total(x + dx)
            if np.isfinite(cost_new) and cost_new <= cost * (1 + 1e-12) + 1e-12:
                break
            lam *= 10.0
        else:
            break  # no downhill step: this is as good as it gets
        gain = float(-g @ dx)
        x, r, J, cost = x + dx, r_new, J_new, cost_new
        lam = max(lam / 5.0, 1e-9)
        if gain < 1e-3:
            converged = True
            break
    try:
        cov = np.linalg.inv(J.T @ J + P)
    except np.linalg.LinAlgError:
        raise FitError(f"the {what} is not determined by these detections (its normal matrix is singular). "
                       "It needs more detections, or detections from both cameras.") from None
    H_data = J.T @ J + P - (0.0 if P_soft is None else P_soft)
    return Solution(x=x, cov=cov, cov_err=cov @ H_data @ cov, J=J, cost=cost, iterations=it, converged=converged)
