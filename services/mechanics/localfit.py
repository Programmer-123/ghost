"""One linear operator for every value and every rate in the kinetic chain: a local quadratic fit. Owner: aryan.

A swing file's frames are not evenly spaced (every frame near contact, every 4th one further out), so a
rate can't come from frame number / fps. Here a quadratic in time is fitted by least squares to the frames
within a window around each moment we ask about. Its value is the smoothed position and its slope is the
rate:

    x(t) ~ c0 + c1 (t - at) + c2 (t - at)^2     over the frames with |t - at| < half window
    value = c0,  rate = c1

Each frame is weighted by 1 - u^2, with u its distance from `at` as a share of the half window, so a frame
fades out as it leaves the window and the result moves smoothly with `at`. Where frames are sparse the
window widens until MIN_POINTS frames carry weight.

c0 and c1 are sums of the samples with weights that depend on the frame times alone. So the operator is two
matrices, S and D, and the same two serve every joint, every axis and every noise draw:

    D (a + b) = D a + D b                        exactly, to rounding

That is why the parts of the hand's velocity still add up to the whole after smoothing and with noise.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from mechanics.errors import MechanicsError

DEFAULT_HALF_WINDOW_S = 0.018  # 9 frames at 240 fps: narrow, so a fast-changing speed is not flattened at contact
MIN_POINTS = 4  # frames that must carry weight in every fit: one more than a quadratic needs
WIDEN = 1.25  # a window widened for sparse frames reaches this far past its MIN_POINTS-th nearest frame
EDGE_TOL_S = 1e-9


class LocalFitError(MechanicsError):
    """The frame times can't carry a local fit: too few frames, times out of order, or a moment outside them."""


@dataclass(frozen=True)
class LocalFit:
    """The fit at each moment in `at`: S @ x is the value and D @ x the rate of any series x sampled at `t`."""

    t: np.ndarray  # (n,) frame times, seconds
    at: np.ndarray  # (m,) the moments asked about, seconds
    S: np.ndarray  # (m, n) value of the fitted quadratic
    D: np.ndarray  # (m, n) its slope, per second
    half_window_s: np.ndarray  # (m,) the half window used (wider where the frames are sparse)
    points: np.ndarray  # (m,) how many frames carried weight

    def value(self, x: np.ndarray, axis: int = 0) -> np.ndarray:
        """The fitted value of x at each moment; x has the frames along `axis`, which becomes the moments."""
        return _apply(self.S, x, axis)

    def rate(self, x: np.ndarray, axis: int = 0) -> np.ndarray:
        """The fitted rate of change of x, per second, at each moment."""
        return _apply(self.D, x, axis)


def _apply(M: np.ndarray, x: np.ndarray, axis: int) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    if x.shape[axis] != M.shape[1]:
        raise LocalFitError(f"the series has {x.shape[axis]} samples along axis {axis} but the fit was made for "
                            f"{M.shape[1]} frames: pass the series sampled at the fit's own frame times")
    return np.moveaxis(np.tensordot(M, x, axes=(1, axis)), 0, axis)


def local_fit(t: np.ndarray, at: np.ndarray | float, half_window_s: float = DEFAULT_HALF_WINDOW_S,
              min_points: int = MIN_POINTS) -> LocalFit:
    """The local quadratic fit of series sampled at times `t`, at the moments `at` (all in seconds).

    t: (n,) increasing frame times, evenly spaced or not. at: the moments wanted, inside t's span.
    half_window_s: frames closer than this carry weight. Where fewer than min_points do, the window widens to
    WIDEN times the distance to the min_points-th nearest frame.
    """
    t = np.asarray(t, dtype=float)
    at = np.atleast_1d(np.asarray(at, dtype=float))
    if t.ndim != 1 or at.ndim != 1:
        raise LocalFitError("frame times and the moments asked about must each be one list of seconds")
    if not (np.isfinite(half_window_s) and half_window_s > 0):
        raise LocalFitError(f"the half window must be a positive number of seconds, not {half_window_s!r}")
    if min_points < 3:
        raise LocalFitError("a quadratic needs at least 3 frames: set min_points to 3 or more")
    if t.size < 3:
        raise LocalFitError(f"a local quadratic fit needs at least 3 frames, and there are {t.size}")
    if not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
        raise LocalFitError("frame times must be finite and increasing: sort the frames and drop repeated times")
    if at.size == 0 or not np.isfinite(at).all():
        raise LocalFitError("the moments asked about must be finite numbers of seconds")
    if at.min() < t[0] - EDGE_TOL_S or at.max() > t[-1] + EDGE_TOL_S:
        raise LocalFitError(f"a moment asked about ({at.min():.4f} to {at.max():.4f} s) lies outside the frames "
                            f"({t[0]:.4f} to {t[-1]:.4f} s): a fit can't be carried past the last frame")
    dt = t[None, :] - at[:, None]  # (m, n)
    k = min(int(min_points), t.size)
    kth = np.partition(np.abs(dt), k - 1, axis=1)[:, k - 1]  # distance to the k-th nearest frame
    h = np.maximum(float(half_window_s), WIDEN * kth)
    u = dt / h[:, None]
    w = np.clip(1.0 - u * u, 0.0, None)
    moments, wu = [], w
    for _ in range(5):  # sums of w u^p for p = 0..4, by repeated multiplying (far quicker than u ** p)
        moments.append(wu.sum(axis=1))
        wu = wu * u
    m0, m1, m2, m3, m4 = moments
    normal = np.stack([np.stack([m0, m1, m2], axis=1), np.stack([m1, m2, m3], axis=1),
                       np.stack([m2, m3, m4], axis=1)], axis=1)  # (m, 3, 3)
    try:
        inv = np.linalg.inv(normal)
    except np.linalg.LinAlgError as exc:
        raise LocalFitError("the frames around a moment can't carry a quadratic (they may all share one time)") from exc
    basis = np.stack([w, w * u, w * u * u], axis=1)  # (m, 3, n)
    coef = inv @ basis  # (m, 3, n): the fitted c0, c1 h and c2 h^2 as sums over the samples
    return LocalFit(t=t, at=at, S=coef[:, 0, :], D=coef[:, 1, :] / h[:, None], half_window_s=h,
                    points=(w > 0).sum(axis=1))


__all__ = ["DEFAULT_HALF_WINDOW_S", "MIN_POINTS", "LocalFit", "LocalFitError", "local_fit"]
