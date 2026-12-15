"""Scores for forecasts and loops: Gaussian CRPS, 80% coverage, Wilson and bootstrap intervals. Owner: aryan.

CRPS of N(mu, sd) at y: sd [z (2 Phi(z) - 1) + 2 phi(z) - 1 / sqrt(pi)], z = (y - mu) / sd. With sd near 0 it is
|y - mu|, so the no-change forecast's CRPS is the mean |G|, and skill = 1 - CRPS / CRPS(no change).
"""

from __future__ import annotations

import math

import numpy as np
from scipy.stats import norm

from coachmodel import params as P


def crps_gauss(mu: np.ndarray, sd: np.ndarray, y: np.ndarray) -> np.ndarray:
    sd = np.maximum(np.asarray(sd, float), 1e-12)
    z = (np.asarray(y, float) - mu) / sd
    return sd * (z * (2.0 * norm.cdf(z) - 1.0) + 2.0 * norm.pdf(z) - 1.0 / math.sqrt(math.pi))


def covered(mu: np.ndarray, sd: np.ndarray, y: np.ndarray) -> np.ndarray:
    return np.abs(np.asarray(y, float) - mu) <= P.Z80 * np.asarray(sd, float)


def gauss_nll(mu: np.ndarray, sd: np.ndarray, y: np.ndarray) -> np.ndarray:
    sd = np.maximum(sd, 1e-9)
    return 0.5 * np.log(2.0 * math.pi * sd * sd) + 0.5 * ((y - mu) / sd) ** 2


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float, float]:
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    p = k / n
    mid = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return p, max(0.0, mid - half), min(1.0, mid + half)


def bootstrap_mean(x: np.ndarray, seed: int, n: int = P.BOOTSTRAP) -> tuple[float, float]:
    x = np.asarray(x, float)
    if len(x) == 0:
        return float("nan"), float("nan")
    r = np.random.default_rng([seed, P.PURPOSE["boot"], len(x)])
    means = x[r.integers(0, len(x), (n, len(x)))].mean(1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def p_better(mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    return norm.cdf(mu / np.maximum(sd, 1e-12))


def p_worse(mu: np.ndarray, sd: np.ndarray, delta: float = P.HARM_DELTA) -> np.ndarray:
    return norm.cdf((-delta - mu) / np.maximum(sd, 1e-12))
