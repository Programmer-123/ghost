"""The watch's gyro between camera frames: a smooth interpolant, integrated, with clipping handled. Owner: aryan.

The watch gives about 100 turning-rate samples a second; the camera gives 240 frames. Between two frame times
the rotation the watch saw is the integral of its rate. We put a cubic spline through the samples (one before
contact, one after: the impact is a jolt no spline should smooth across), and multiply up exp(rate * dt) over
two half steps per frame gap.

Clipping. A sample at or above 98% of the sensor's range on an axis is thrown away for that axis. Across the
hole the rate is a spline through the good samples on both sides, never below the clipping level between two
clipped samples (the watch told us the rate was at least that there, and only there), and its error is given
an ASSUMED standard deviation of a tenth of the range. That
error is the same sign right through a hole, so each frame gap inside an n-gap hole carries sqrt(n) times it:
the stated doubt then grows with the length of the hole, as it should.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.interpolate import CubicSpline

from racket import so3
from racket.keypoints import GyroData

CLIP_FRACTION = 0.98
GUARD_S = 0.005  # samples this close to contact are left out: the clocks agree to about 3 ms
GAP_SD_FRACTION = 0.10  # ASSUMED error of the rate inside a clipped hole, as a share of the sensor's range
SUBSTEPS = 2


class GyroError(ValueError):
    """Gyro samples that cannot be used."""


def clipped(omega: np.ndarray, full_scale: float) -> np.ndarray:
    """(N, 3) True where a sample is at or above 98% of the sensor's range."""
    return np.abs(np.asarray(omega, float)) >= CLIP_FRACTION * full_scale


@dataclass
class GyroTrack:
    """One swing's gyro, ready to be read at any time. Build it with GyroTrack.build."""

    t: np.ndarray
    omega: np.ndarray
    full_scale: float
    t_contact: float
    step: float
    bad: np.ndarray  # (N, 3) clipped samples
    splines: dict  # (side, axis) -> spline
    fillers: dict  # axis -> spline through the good samples on both sides of contact
    span: tuple[float, float]

    @staticmethod
    def build(gyro: GyroData, t_contact: float) -> "GyroTrack":
        t, om = np.asarray(gyro.t, float), np.asarray(gyro.omega, float)
        if len(t) < 8 or om.shape != (len(t), 3):
            raise GyroError(f"the gyro stream needs at least 8 samples of 3 rates; got {om.shape}")
        if np.any(np.diff(t) <= 0):
            raise GyroError("gyro sample times must increase; sort the watch stream and drop repeats")
        bad = clipped(om, gyro.full_scale)
        splines, fillers = {}, {}
        for axis in range(3):
            good = ~bad[:, axis]
            for side, pick in ((-1, t < t_contact - GUARD_S), (1, t > t_contact + GUARD_S)):
                use = good & pick
                splines[(side, axis)] = _spline(t[use], om[use, axis])
            fillers[axis] = _spline(t[good], om[good, axis]) if np.any(bad[:, axis]) else None
        return GyroTrack(t=t, omega=om, full_scale=float(gyro.full_scale), t_contact=float(t_contact),
                         step=float(np.median(np.diff(t))), bad=bad, splines=splines, fillers=fillers,
                         span=(float(t[0]), float(t[-1])))

    def in_hole(self, t: np.ndarray) -> np.ndarray:
        """(n, 3) True where time t lies within one sample step of a clipped sample on that axis."""
        t = np.asarray(t, float)
        out = np.zeros(t.shape + (3,), bool)
        for axis in range(3):
            tb = self.t[self.bad[:, axis]]
            if len(tb):
                out[..., axis] = np.min(np.abs(t[..., None] - tb), axis=-1) < self.step
        return out

    def between_clipped(self, t: np.ndarray) -> np.ndarray:
        """(n, 3) True where t lies between two clipped samples that follow each other on that axis: only there
        is the rate known to be at least the clipping level."""
        t = np.asarray(t, float)
        out = np.zeros(t.shape + (3,), bool)
        for axis in range(3):
            tb = self.t[self.bad[:, axis]]
            if len(tb) < 2:
                continue
            i = np.clip(np.searchsorted(tb, t), 1, len(tb) - 1)
            out[..., axis] = (t >= tb[i - 1]) & (t <= tb[i]) & (tb[i] - tb[i - 1] < 1.5 * self.step)
        return out

    def rate(self, t: np.ndarray, side: int) -> np.ndarray:
        """The measured rate (watch axes, rad/s) at times t on the watch's clock; side -1 before contact, +1 after."""
        t = np.asarray(t, float)
        out = np.zeros(t.shape + (3,))
        hole = self.in_hole(t)
        inside = self.between_clipped(t)
        for axis in range(3):
            out[..., axis] = self.splines[(side, axis)](t)
            if self.fillers[axis] is not None and np.any(hole[..., axis]):
                sign = np.sign(np.sum(self.omega[self.bad[:, axis], axis])) or 1.0
                floor = np.where(inside[..., axis], CLIP_FRACTION * self.full_scale, 0.0)
                fill = np.clip(sign * self.fillers[axis](t), floor, 2.0 * self.full_scale) * sign
                out[..., axis] = np.where(hole[..., axis], fill, out[..., axis])
        return out

    def clipped_fraction(self, lo: float, hi: float, n: int = 101) -> float:
        """The share of the time from lo to hi during which any axis was clipped."""
        return float(np.mean(np.any(self.in_hole(np.linspace(lo, hi, n)), axis=-1)))


def _spline(t: np.ndarray, y: np.ndarray):
    if len(t) >= 4:
        return CubicSpline(t, y, extrapolate=True)
    if len(t) >= 2:
        return lambda x, t=t, y=y: np.interp(x, t, y)
    value = float(y[0]) if len(t) else 0.0
    return lambda x, value=value: np.full(np.shape(x), value)


def preintegrate(track: GyroTrack, ta: np.ndarray, tb: np.ndarray, side: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """The watch-frame rotation from ta to tb for each interval: (J, 3, 3).

    theta = [bias (3, rad/s), clock offset (s), scale error (3)]. The true watch rate at video time t is taken
    to be (measured(t + offset) - bias) / (1 + scale).
    """
    bias, offset, scale = theta[:3], theta[3], theta[4:7]
    dR = np.broadcast_to(np.eye(3), (len(ta), 3, 3)).copy()
    h = (tb - ta) / SUBSTEPS
    for i in range(SUBSTEPS):
        tm = ta + (i + 0.5) * h + offset
        rate = np.zeros((len(ta), 3))
        for s in (-1, 1):
            pick = side == s
            if np.any(pick):
                rate[pick] = track.rate(tm[pick], s)
        dR = dR @ so3.exp((rate - bias) / (1.0 + scale) * h[:, None])
    return dR


def preintegrate_jac(track: GyroTrack, ta: np.ndarray, tb: np.ndarray, side: np.ndarray,
                     theta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The rotations and how they move with theta: eta[j, :, i] is the right-hand turn per unit of theta[i].

    With dR = exp(a_1) exp(a_2) ..., a change da_i turns dR on the right by (exp(a_i+1) ...)^T Jr(a_i) da_i.
    Bias and scale enter a_i directly; the clock offset enters through the rate's slope (a central difference).
    """
    bias, offset, scale = theta[:3], theta[3], theta[4:7]
    h = (tb - ta) / SUBSTEPS
    eps = 1e-4

    def rates(shift: float) -> list[np.ndarray]:
        out = []
        for i in range(SUBSTEPS):
            tm = ta + (i + 0.5) * h + offset + shift
            rate = np.zeros((len(ta), 3))
            for s in (-1, 1):
                pick = side == s
                if np.any(pick):
                    rate[pick] = track.rate(tm[pick], s)
            out.append(rate)
        return out

    mid, hi, lo = rates(0.0), rates(eps), rates(-eps)
    gain = 1.0 / (1.0 + scale)
    steps = [(r - bias) * gain * h[:, None] for r in mid]
    eta = np.zeros((len(ta), 3, 7))
    tail = np.broadcast_to(np.eye(3), (len(ta), 3, 3)).copy()  # the product of the later steps
    for i in range(SUBSTEPS - 1, -1, -1):
        P = np.swapaxes(tail, -1, -2) @ so3.jr(steps[i])
        eta[:, :, 0:3] += -P * (gain * h[:, None])[:, None, :]
        eta[:, :, 3] += np.einsum("nij,nj->ni", P, (hi[i] - lo[i]) / (2 * eps) * gain * h[:, None])
        eta[:, :, 4:7] += -P * (steps[i] * gain)[:, None, :]
        tail = so3.exp(steps[i]) @ tail
    return tail, eta


def interval_sd(track: GyroTrack, ta: np.ndarray, tb: np.ndarray, offset: float, noise: float,
                floor: float) -> tuple[np.ndarray, np.ndarray]:
    """Standard deviation (rad) of each interval's rotation about each watch axis, and which are in a hole.

    noise: white noise per sample (rad/s). floor: what the spline itself gets wrong per interval (rad).
    """
    dt = tb - ta
    base = np.sqrt(noise ** 2 * track.step * dt + floor ** 2)
    hole = track.in_hole(0.5 * (ta + tb) + offset)
    sd = np.repeat(base[:, None], 3, axis=1)
    for axis in range(3):
        h = hole[:, axis]
        if not np.any(h):
            continue
        # count the intervals in each run of clipped intervals: the error is shared along a run
        run = np.zeros(len(dt))
        start = 0
        while start < len(dt):
            if not h[start]:
                start += 1
                continue
            end = start
            while end + 1 < len(dt) and h[end + 1]:
                end += 1
            run[start:end + 1] = end - start + 1
            start = end + 1
        sd[h, axis] = np.sqrt(base[h] ** 2 + run[h] * (GAP_SD_FRACTION * track.full_scale * dt[h]) ** 2)
    return sd, hole


__all__ = ["CLIP_FRACTION", "GAP_SD_FRACTION", "GUARD_S", "GyroError", "GyroTrack", "clipped", "interval_sd",
           "preintegrate", "preintegrate_jac"]
