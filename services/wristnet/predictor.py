"""One deployable wrist model: MiniRocket fitted on training windows, then ridge; one window predicts in milliseconds. Owner: aryan.

Report only: nothing in the coach, the trial runner, the measuring code or the trials' model imports this.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from wristnet import minirocket as mr
from wristnet import ridge


@dataclass(frozen=True)
class WristModel:
    """A fitted MiniRocket transform and the ridge on its features, for one target."""

    transform: mr.MiniRocket
    ridge: ridge.RidgeModel
    target: str
    n_train: int

    @classmethod
    def fit(cls, X: np.ndarray, y: np.ndarray, groups: np.ndarray, target: str = "wall_y_m",
            num_features: int = mr.NUM_FEATURES, seed: int = 0, grid: np.ndarray = ridge.GRID) -> "WristModel":
        """Biases from these windows, scaling and the penalty (leave-one-block-out) from these rows."""
        X = mr.check_windows(X)
        y = np.asarray(y, dtype=float)
        if y.shape != (len(X),) or not np.isfinite(y).all():
            raise ridge.RidgeError(f"need one finite target per window: {len(X)} windows, targets of shape {y.shape}")
        transform = mr.fit(X, num_features=num_features, seed=seed)
        F = mr.transform(X, transform)
        return cls(transform=transform, ridge=ridge.fit_model(F, y, np.asarray(groups), grid), target=target,
                   n_train=len(X))

    def features(self, X: np.ndarray) -> np.ndarray:
        return mr.transform(X, self.transform)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """PREDICTED target for each window (windows, 6, 71)."""
        return self.ridge.predict(self.features(X))


__all__ = ["WristModel"]
