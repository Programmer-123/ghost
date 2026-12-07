"""The time basis for one swing: smooth bumps over contact-aligned time, and the ridge fit. Owner: aryan.

A swing's joint coordinate over the window (BEFORE_S before contact to AFTER_S after, the window
coach/own_swing.py uses) is written as a weighted sum of N_BASIS Gaussian bumps:

    q(tau) = sum_k w_k * phi_k(tau),    tau = seconds from contact

The bumps are evenly spaced Gaussians, each one gap wide, with one centre beyond each end of the window so
that a joint that stands still or moves on a straight line is still drawn exactly (measured: a constant to
0.2% and a 6 Hz wave to 1% of its size). Inside the code the bumps are mixed into an orthonormal set (the
same family of curves, written down another way), so that the noise a fit carries over from the frames is
close to the same size in every weight. The factor model's diagonal noise term assumes exactly that.

The fit is ridge regression on the swing's frames at their own times:

    w = argmin  sum_frames (y_t - phi(tau_t) . w)^2  +  lam * integral q''(tau)^2 dtau  +  RIDGE * |w|^2

The ridge is on roughness, so a stretch with few frames is bridged by a smooth curve, never pulled to
zero. lam comes from the swing's own frame rate: it halves a wiggle at half that rate (the fastest thing the
frames can show) and leaves slower movement almost alone. At 240 frames a second that is far above anything
the bumps can draw, so the fit is plain least squares. At a broadcast clip's 25 frames a second it acts like
a smooth curve through the frames, as proshape/dense.py draws. Uneven frames (every frame near contact,
every 4th outside) and joints missing in some frames need nothing special: each joint is fitted on the
frames that have it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from coach.own_swing import AFTER_S, BEFORE_S

TAU_MIN, TAU_MAX = -BEFORE_S, AFTER_S  # seconds from contact: the averaged ghost's window
N_BASIS = 16
WIDTH = 1.0  # a bump's standard deviation, in gaps between neighbouring centres
PAD_GAPS = 1  # centres beyond each end of the window
SMOOTH_SHARE = 0.5  # the roughness ridge halves a wiggle at this share of the swing's frame rate
RIDGE = 1e-9  # a plain ridge, only so the solve is never singular
FINE = 1301  # points of the fine grid the orthonormal mix and the roughness are worked out on


class BasisError(ValueError):
    """The basis can't be built or a fit can't be made from the frames given."""


@dataclass(frozen=True)
class Basis:
    """k Gaussian bumps over [tau_min, tau_max], mixed to be orthonormal over the window."""

    k: int = N_BASIS
    tau_min: float = TAU_MIN
    tau_max: float = TAU_MAX
    width: float = WIDTH
    centres: np.ndarray = field(init=False, repr=False, compare=False)
    sd: float = field(init=False, repr=False, compare=False)
    mix: np.ndarray = field(init=False, repr=False, compare=False)  # (k, k): raw bumps @ mix = orthonormal curves
    rough: np.ndarray = field(init=False, repr=False, compare=False)  # (k, k): integral of phi'' phi''^T

    def __post_init__(self) -> None:
        if self.k < 2 * PAD_GAPS + 4 or not self.tau_max > self.tau_min or self.width <= 0:
            raise BasisError(f"a basis needs at least {2 * PAD_GAPS + 4} bumps, a window with tau_max after tau_min, "
                             "and a positive width")
        gap = (self.tau_max - self.tau_min) / (self.k - 1 - 2 * PAD_GAPS)
        centres = np.linspace(self.tau_min - PAD_GAPS * gap, self.tau_max + PAD_GAPS * gap, self.k)
        sd = self.width * gap
        object.__setattr__(self, "centres", centres)
        object.__setattr__(self, "sd", sd)
        fine = np.linspace(self.tau_min, self.tau_max, FINE)
        g = self._raw(fine)
        e, v = np.linalg.eigh(g.T @ g / FINE)
        if e.min() <= 1e-12 * e.max():
            raise BasisError("the bumps overlap so much that they are no longer independent: use a smaller width")
        order = np.argsort(e)[::-1]  # smoothest curve first
        mix = v[:, order] / np.sqrt(e[order])
        object.__setattr__(self, "mix", mix)
        z = (fine[:, None] - centres[None, :]) / sd
        g2 = g * (z * z - 1.0) / (sd * sd)  # second derivative of each bump
        step = (self.tau_max - self.tau_min) / (FINE - 1)
        object.__setattr__(self, "rough", mix.T @ (g2.T @ g2 * step) @ mix)

    def _raw(self, tau: np.ndarray) -> np.ndarray:
        z = (np.asarray(tau, dtype=float)[:, None] - self.centres[None, :]) / self.sd
        return np.exp(-0.5 * z * z)

    def phi(self, tau: np.ndarray | float) -> np.ndarray:
        """(frames, k): every basis curve at these times (seconds from contact)."""
        return self._raw(np.atleast_1d(np.asarray(tau, dtype=float))) @ self.mix

    def inside(self, tau: np.ndarray) -> np.ndarray:
        """Which times fall in the window."""
        tau = np.asarray(tau, dtype=float)
        return (tau >= self.tau_min - 1e-9) & (tau <= self.tau_max + 1e-9)

    def lam(self, tau: np.ndarray) -> float:
        """The roughness ridge for frames at these times: a half-strength cut at SMOOTH_SHARE of their rate."""
        tau = np.asarray(tau, dtype=float)
        span = float(tau.max() - tau.min()) if tau.size > 1 else 0.0
        if span <= 0:
            raise BasisError("a fit needs frames at two or more different times")
        rate = (tau.size - 1) / span
        return rate / (2.0 * np.pi * SMOOTH_SHARE * rate) ** 4

    def normal(self, tau: np.ndarray, phi: np.ndarray | None = None) -> np.ndarray:
        """The matrix a fit solves with: phi^T phi + lam * roughness + RIDGE."""
        phi = self.phi(tau) if phi is None else phi
        return phi.T @ phi + self.lam(tau) * self.rough + RIDGE * np.eye(self.k)

    def fit(self, tau: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Weights (k, columns) for values y (frames, columns) at times tau. Every value must be finite."""
        phi = self.phi(tau)
        y = np.asarray(y, dtype=float)
        if y.ndim != 2 or len(y) != len(phi):
            raise BasisError(f"a fit needs one row of values per frame time, not {y.shape} for {len(phi)} times")
        return np.linalg.solve(self.normal(tau, phi), phi.T @ y)

    def weight_noise(self, tau: np.ndarray) -> np.ndarray:
        """(k, k): the covariance of a fit's weights for independent frame noise of variance 1 at these times."""
        phi = self.phi(tau)
        a = np.linalg.inv(self.normal(tau, phi))
        return a @ (phi.T @ phi) @ a

    def spec(self) -> dict[str, float | int]:
        return {"k": self.k, "tau_min": self.tau_min, "tau_max": self.tau_max, "width": self.width}


def grid(rate_hz: float = 240.0, tau_min: float = TAU_MIN, tau_max: float = TAU_MAX) -> np.ndarray:
    """An even time base over the window, with contact (tau = 0) on a grid point."""
    lo, hi = int(np.ceil(tau_min * rate_hz - 1e-9)), int(np.floor(tau_max * rate_hz + 1e-9))
    return np.arange(lo, hi + 1) / float(rate_hz)


def max_gap_s(tau: np.ndarray, tau_min: float = TAU_MIN, tau_max: float = TAU_MAX) -> float:
    """The longest stretch of the window with no frame, in seconds, the two ends included."""
    tau = np.sort(np.asarray(tau, dtype=float))
    tau = tau[(tau >= tau_min - 1e-9) & (tau <= tau_max + 1e-9)]
    if tau.size == 0:
        return float(tau_max - tau_min)
    return float(np.max(np.diff(np.concatenate([[tau_min], tau, [tau_max]]))))
