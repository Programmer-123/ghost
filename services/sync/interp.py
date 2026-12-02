"""Any watch quantity at any phone time, with an honest uncertainty.

    watch_at(phone_t, fit, t_watch, values, rms_s)

maps the phone time onto the watch clock with the fitted line, then interpolates the
watch samples linearly. The uncertainty has two parts:

- timing: the mapping could be off by time_unc_s = sqrt(line_unc(t)^2 + rms^2). line_unc
  is the fitted line's own uncertainty at that moment (it grows away from the middle of
  the events, faster when the drift was held rather than fitted). rms is the scatter of
  the events about the line. Counting all of that scatter as clock error is cautious: part
  of it is just how finely each knock and each sound could be timed.
  A quantity changing at rate v' then carries |v'| x time_unc_s.
- interpolation: a straight line between samples dt apart misses a curve by at most
  |v''| dt^2 / 8.

The two add in quadrature. Times outside the watch recording come back as NaN.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from sync.clocks import ClockFit
from wrist.load import Recording


@dataclass
class WatchValue:
    value: np.ndarray  # the quantity at each phone time (NaN outside the recording)
    unc: np.ndarray  # one-sigma uncertainty, same units
    watch_t: np.ndarray  # the watch-clock time each phone time maps to
    time_unc_s: np.ndarray  # how far the mapping itself could be off


def time_unc_s(fit: ClockFit, phone_t: float | np.ndarray, rms_s: float | None = None) -> np.ndarray:
    rms = fit.sigma_s if rms_s is None else rms_s
    t = np.atleast_1d(np.asarray(phone_t, float))
    return np.sqrt(np.array([fit.line_unc_s(float(x)) for x in t]) ** 2 + rms**2)


def watch_at(phone_t: float | np.ndarray, fit: ClockFit, t_watch: np.ndarray, values: np.ndarray,
             rms_s: float | None = None) -> WatchValue:
    """values: (N,) or (N, k) samples on the watch clock at t_watch (increasing)."""
    t_watch = np.asarray(t_watch, float)
    v = np.asarray(values, float)
    one_d = v.ndim == 1
    v2 = v[:, None] if one_d else v
    pt = np.atleast_1d(np.asarray(phone_t, float))
    wt = np.asarray(fit.to_watch(pt), float)
    dt = float(np.median(np.diff(t_watch)))
    slope = np.gradient(v2, t_watch, axis=0)
    curv = np.gradient(slope, t_watch, axis=0)
    tu = time_unc_s(fit, pt, rms_s)
    inside = (wt >= t_watch[0]) & (wt <= t_watch[-1])
    out_v = np.full((pt.size, v2.shape[1]), np.nan)
    out_u = np.full_like(out_v, np.nan)
    for k in range(v2.shape[1]):
        val = np.interp(wt, t_watch, v2[:, k])
        s = np.abs(np.interp(wt, t_watch, slope[:, k]))
        # The curvature term uses the biggest curvature on either side, not the interpolated one.
        idx = np.clip(np.searchsorted(t_watch, wt), 1, t_watch.size - 1)
        c = np.maximum(np.abs(curv[idx - 1, k]), np.abs(curv[idx, k]))
        unc = np.sqrt((s * tu) ** 2 + (c * dt**2 / 8.0) ** 2)
        out_v[inside, k] = val[inside]
        out_u[inside, k] = unc[inside]
    if one_d:
        out_v, out_u = out_v[:, 0], out_u[:, 0]
    return WatchValue(value=out_v, unc=out_u, watch_t=wt, time_unc_s=tu)


def turn_dps_at(fit: ClockFit, rec: Recording, window_s: float = 0.15) -> Callable[[float], float | None]:
    """A function: phone time -> the forearm's fastest turn (deg/s) within window_s on the watch; None outside it.

    This is what acoustic.events.label_events(watch_turn_dps=...) uses to tell a feed (arm
    slow) from a drive (arm swinging).
    """
    t = np.asarray(rec.t, float)
    speed = np.degrees(np.linalg.norm(np.asarray(rec.gyro, float), axis=1))

    def at(phone_t: float) -> float | None:
        w = float(fit.to_watch(phone_t))
        if w < t[0] - window_s or w > t[-1] + window_s:
            return None
        a, b = np.searchsorted(t, [w - window_s, w + window_s])
        return float(speed[a:b].max()) if b > a else None

    return at
