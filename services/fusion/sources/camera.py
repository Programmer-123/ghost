"""The camera as a source: the pose model's 3D joints, far noisier along the camera's depth axis. Owner: aryan.

Each joint the pose model found in a frame says z = p + n. The noise n has standard deviation sd_plane across
the image (x and y of the swing file's frame) and kappa times that along the depth axis (z), scaled up for a
joint the model was unsure of. Huber's loss stops a wild joint from dragging the answer. A missing joint adds
nothing.

With the depth-bias option each joint also carries a slowly wandering depth error b (a first-order Markov
process: b_next = phi b + noise), and the camera then says z_depth = p_depth + b + n.
"""

from __future__ import annotations

import numpy as np

from fusion.config import FusionError
from fusion.layout import BlockSpec, Factor, FactorSource, Layout, State

N_SOLVED = 12


class CameraSource(FactorSource):
    """The pose model's joints for the 12 solved joints."""

    name = "camera"

    def __init__(self, z: np.ndarray, sd: np.ndarray, huber: float | None = 2.5,
                 depth_bias_sd: float = 0.0, depth_bias_tau_s: float = 0.05) -> None:
        """z: (K, 12, 3) joints, NaN where missing. sd: (K, 12, 3) each number's noise standard deviation.
        depth_bias_sd > 0 turns the wandering depth error on: its size (m) and its correlation time (s)."""
        self.z = np.asarray(z, dtype=float)
        self.sd = np.asarray(sd, dtype=float)
        if self.z.ndim != 3 or self.z.shape[1:] != (N_SOLVED, 3) or self.sd.shape != self.z.shape:
            raise FusionError(f"the camera source needs joints and noise of shape (frames, 12, 3), not {self.z.shape} "
                              f"and {self.sd.shape}")
        self.huber = huber
        self.depth_bias_sd = float(depth_bias_sd)
        self.depth_bias_tau_s = float(depth_bias_tau_s)

    def blocks(self, times: np.ndarray, start: State) -> list[BlockSpec]:
        if self.depth_bias_sd <= 0.0:
            return []
        # Start the wandering error where it explains the depth the starting joints leave over (within 3 of its
        # own sd), so that the solver does not begin with every joint looking like an outlier in depth.
        gap = self.z[..., 2] - start["p"].reshape(len(times), N_SOLVED, 3)[..., 2]
        gap = np.clip(np.nan_to_num(gap), -3.0 * self.depth_bias_sd, 3.0 * self.depth_bias_sd)
        return [BlockSpec("db", gap.reshape(-1, 1), per_frame=N_SOLVED)]

    def factors(self, layout: Layout) -> list[Factor]:
        K = layout.K
        seen = np.isfinite(self.z).all(axis=2)
        k, j = np.nonzero(seen)
        e = k * N_SOLVED + j
        z, sd = self.z[k, j], self.sd[k, j]
        eye = np.broadcast_to(np.eye(3), (len(e), 3, 3))
        if self.depth_bias_sd <= 0.0:
            return [Factor("camera", ("p",), (e,), residual=lambda p: p - z, jacobian=lambda p: (eye,), sd=sd,
                           huber=self.huber, linear=True)]
        depth = np.zeros((len(e), 3, 1))
        depth[:, 2, 0] = 1.0

        def residual(p: np.ndarray, b: np.ndarray) -> np.ndarray:
            r = p - z
            r[:, 2] += b[:, 0]
            return r

        out = [Factor("camera", ("p", "db"), (e, e), residual=residual, jacobian=lambda p, b: (eye, depth), sd=sd,
                      huber=self.huber, linear=True)]
        # The wandering depth error: b[k + 1] = phi b[k] + noise, started from its long-run spread.
        dt = np.diff(layout.times)
        phi = np.repeat(np.exp(-dt / self.depth_bias_tau_s), N_SOLVED)[:, None]
        e0 = np.arange((K - 1) * N_SOLVED)
        ones = np.ones((len(e0), 1, 1))
        out.append(Factor("depth_bias_walk", ("db", "db"), (e0, e0 + N_SOLVED),
                          residual=lambda a, b: b - phi * a, jacobian=lambda a, b: (-phi[:, :, None] * ones, ones),
                          sd=self.depth_bias_sd * np.sqrt(1.0 - phi * phi), linear=True))
        first = np.arange(N_SOLVED)
        out.append(Factor("depth_bias_start", ("db",), (first,), residual=lambda b: b,
                          jacobian=lambda b: (np.ones((N_SOLVED, 1, 1)),), sd=self.depth_bias_sd, linear=True))
        return out
