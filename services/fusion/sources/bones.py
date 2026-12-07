"""The skeleton as a source: bone lengths that never change, and where the frame's origin is. Owner: aryan.

Every bone says |p_a - p_b| = L in every frame, to 2 mm. The 12 lengths L are unknowns shared by all frames,
with a weak prior at the robust median of the raw lengths. The swing file's frame is hip-centred by
construction, so the middle of the two hips is tied to the origin as well.
"""

from __future__ import annotations

import numpy as np

from fusion.config import BONES, L_HIP, R_HIP, SLOT
from fusion.layout import BlockSpec, Factor, FactorSource, Layout, State

N_SOLVED = 12


class BoneSource(FactorSource):
    """Constant bone lengths (shared unknowns "L") and the hip centre at the origin."""

    name = "bones"

    def __init__(self, lengths: np.ndarray, sd: float = 0.002, prior_sd: float = 0.05,
                 hip_centre_sd: float | None = 0.001) -> None:
        """lengths: (12,) the prior's centre for each bone, in the order of config.BONES."""
        self.lengths = np.asarray(lengths, dtype=float)
        self.sd, self.prior_sd, self.hip_centre_sd = float(sd), float(prior_sd), hip_centre_sd

    def blocks(self, times: np.ndarray, start: State) -> list[BlockSpec]:
        return [BlockSpec("L", self.lengths[:, None].copy())]

    def factors(self, layout: Layout) -> list[Factor]:
        K, B = layout.K, len(BONES)
        frame = np.repeat(np.arange(K), B)
        bone = np.tile(np.arange(B), K)
        a = frame * N_SOLVED + np.array([SLOT[x] for x, _ in BONES])[bone]
        b = frame * N_SOLVED + np.array([SLOT[y] for _, y in BONES])[bone]

        def residual(pa: np.ndarray, pb: np.ndarray, L: np.ndarray) -> np.ndarray:
            return np.linalg.norm(pa - pb, axis=1, keepdims=True) - L

        def jacobian(pa: np.ndarray, pb: np.ndarray, L: np.ndarray) -> tuple[np.ndarray, ...]:
            d = pa - pb
            unit = (d / np.linalg.norm(d, axis=1, keepdims=True))[:, None, :]
            return unit, -unit, -np.ones((len(d), 1, 1))

        def curvature(pa: np.ndarray, pb: np.ndarray, L: np.ndarray, weight: np.ndarray
                      ) -> dict[tuple[int, int], np.ndarray]:
            # The second derivative of |pa - pb| is (I - u u^T) / |pa - pb|, with opposite signs across the ends.
            d = pa - pb
            n = np.linalg.norm(d, axis=1, keepdims=True)
            u = d / n
            bend = (weight / n)[:, :, None] * (np.eye(3) - u[:, :, None] * u[:, None, :])
            return {(0, 0): bend, (0, 1): -bend, (1, 1): bend}

        prior = self.lengths[:, None]
        every = np.arange(B)
        out = [Factor("bones", ("p", "p", "L"), (a, b, bone), residual=residual, jacobian=jacobian, sd=self.sd,
                      curvature=curvature),
               Factor("bone_prior", ("L",), (every,), residual=lambda L: L - prior,
                      jacobian=lambda L: (np.ones((B, 1, 1)),), sd=self.prior_sd, linear=True)]
        if self.hip_centre_sd is not None:
            k = np.arange(K) * N_SOLVED
            half = np.broadcast_to(0.5 * np.eye(3), (K, 3, 3))
            out.append(Factor("hip_centre", ("p", "p"), (k + SLOT[L_HIP], k + SLOT[R_HIP]),
                              residual=lambda pl, pr: 0.5 * (pl + pr), jacobian=lambda pl, pr: (half, half),
                              sd=float(self.hip_centre_sd), linear=True))
        return out
