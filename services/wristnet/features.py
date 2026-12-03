"""The baselines' features: the three watch numbers, summary statistics of the window, and PCA fitted in the fold. Owner: aryan.

    scalar     the three numbers Ghost reads at contact (model/data.py WATCH_FEATURES), straight from the hit table
    summary    per channel, in three sub-windows (-0.50 to -0.15 s, -0.15 to +0.05 s, +0.05 to +0.20 s): mean,
               spread, minimum and maximum, so 6 x 3 x 4 = 72 numbers; nothing is fitted
    pca        the window's 426 values scaled with the training rows' means and spreads, projected on the training
               rows' first 10 principal components (fitted inside each fold, like everything else)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from wristnet.windows import CHANNELS, CONTACT_INDEX, N_SAMPLES, RATE_HZ

SCALAR_COLUMNS = ("forearm_roll_deg", "roll_rate_dps", "heading_change_deg")  # model.data.WATCH_FEATURES
SUB_WINDOWS_S = ((-0.50, -0.15), (-0.15, 0.05), (0.05, 0.20))
STATS = ("mean", "sd", "min", "max")
PCA_COMPONENTS = 10


def _bounds() -> list[tuple[int, int]]:
    out = []
    for i, (a, b) in enumerate(SUB_WINDOWS_S):
        lo = CONTACT_INDEX + int(round(a * RATE_HZ))
        hi = CONTACT_INDEX + int(round(b * RATE_HZ)) + (1 if i == len(SUB_WINDOWS_S) - 1 else 0)
        out.append((lo, min(hi, N_SAMPLES)))
    return out


SUB_WINDOW_INDEX = tuple(_bounds())  # (0, 35), (35, 55), (55, 71)
SUMMARY_NAMES = tuple(f"{c}_{a:+.2f}_{b:+.2f}_{s}" for (a, b) in SUB_WINDOWS_S for c in CHANNELS for s in STATS)


def summary_features(X: np.ndarray) -> np.ndarray:
    """(windows, 72) mean, spread, min and max of each channel in each sub-window, in SUMMARY_NAMES order."""
    X = np.asarray(X, dtype=float)
    parts = []
    for lo, hi in SUB_WINDOW_INDEX:
        seg = X[:, :, lo:hi]
        parts.append(np.stack([seg.mean(axis=2), seg.std(axis=2), seg.min(axis=2), seg.max(axis=2)], axis=2))
    return np.concatenate([p.reshape(X.shape[0], -1) for p in parts], axis=1)


@dataclass(frozen=True)
class PCA:
    """Principal components of flattened windows, fitted on training rows only."""

    mean: np.ndarray
    scale: np.ndarray
    components: np.ndarray  # (k, 426)

    def scores(self, X: np.ndarray) -> np.ndarray:
        flat = np.asarray(X, dtype=float).reshape(len(X), -1)
        return ((flat - self.mean) / self.scale) @ self.components.T


def fit_pca(X_train: np.ndarray, k: int = PCA_COMPONENTS) -> PCA:
    """Scale each of the window's values by the training rows, then keep the first k principal directions."""
    flat = np.asarray(X_train, dtype=float).reshape(len(X_train), -1)
    mean = flat.mean(axis=0)
    sd = flat.std(axis=0)
    scale = np.where(sd > 1e-12 * np.maximum(1.0, np.abs(mean)), sd, 1.0)
    _, _, vt = np.linalg.svd((flat - mean) / scale, full_matrices=False)
    return PCA(mean=mean, scale=scale, components=vt[:min(k, vt.shape[0])])


__all__ = ["PCA", "PCA_COMPONENTS", "SCALAR_COLUMNS", "STATS", "SUB_WINDOWS_S", "SUB_WINDOW_INDEX", "SUMMARY_NAMES",
           "fit_pca", "summary_features"]
