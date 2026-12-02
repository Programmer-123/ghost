"""Does the watch's attitude lag its rotation rate? (audit H4)

Contact is timed from the knock in the acceleration, and forearm roll is read from the
attitude (the quaternions). The attitude comes out of Core Motion's sensor-fusion filter,
which may run behind the raw rotation rate. At 1,500 degrees a second, 3 ms of lag is 4.5
degrees of roll, so the bench measures it.

The attitude's own turning speed (the angle between neighbouring quaternions over their
time step, placed at the step's midpoint) is compared with the length of the rotation-rate
vector during the fast swings. The attitude's speed is shifted in 0.5 ms steps (by
interpolation) until it lines up best with the rotation rate (Pearson correlation). A
positive lag means the attitude is late. The two describe the same motion, so with no lag
they match sample for sample.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from wrist.load import Recording

MIN_SWING_DPS = 360.0  # the same line wrist.sync uses for a swing
PAD_S = 0.3  # around each fast stretch
MAX_LAG_S = 0.1
STEP_S = 0.0005
MIN_R = 0.9  # below this the two don't describe the same motion well enough to time one against the other
ROLL_RATE_DPS = 1500.0  # the audit's worked example


def attitude_speed_dps(t: np.ndarray, quat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(midpoint times, turning speed in deg/s) between neighbouring attitude samples."""
    rot = Rotation.from_quat(quat)
    step = (rot[:-1].inv() * rot[1:]).magnitude()
    dt = np.diff(t)
    return t[:-1] + dt / 2, np.degrees(step / dt)


def best_lag(t: np.ndarray, ref: np.ndarray, t_other: np.ndarray, other: np.ndarray, mask: np.ndarray,
             max_lag_s: float = MAX_LAG_S, step_s: float = STEP_S) -> tuple[float, float]:
    """(lag, r): `other` read at t + lag lines up best with `ref` at t, over the masked samples."""
    lags = np.arange(-max_lag_s, max_lag_s + step_s / 2, step_s)
    a = ref[mask] - ref[mask].mean()
    rs = np.full(lags.size, -1.0)
    for i, lag in enumerate(lags):
        b = np.interp(t[mask] + lag, t_other, other)
        b = b - b.mean()
        den = float(np.sqrt((a * a).sum() * (b * b).sum()))
        if den > 0:
            rs[i] = float((a * b).sum() / den)
    k = int(np.argmax(rs))
    lag = float(lags[k])
    if 0 < k < lags.size - 1:  # a parabola through the peak and its neighbours
        y0, y1, y2 = rs[k - 1], rs[k], rs[k + 1]
        den = y0 - 2 * y1 + y2
        if den < 0:
            lag += 0.5 * (y0 - y2) / den * step_s
    return lag, float(rs[k])


def attitude_lag(rec: Recording, min_dps: float = MIN_SWING_DPS, pad_s: float = PAD_S) -> dict | None:
    """The attitude's lag behind the rotation rate over the fast swings; None without quaternions or swings."""
    if rec.quat is None:
        return None
    speed = np.degrees(np.linalg.norm(rec.gyro, axis=1))
    fast = speed >= min_dps
    if fast.sum() < 3:
        return None
    pad = int(round(pad_s * rec.rate_hz))
    mask = np.convolve(fast.astype(float), np.ones(2 * pad + 1), mode="same") > 0
    mask[:pad] = mask[-pad:] = False  # keep the shifted reads inside the recording
    t_mid, att = attitude_speed_dps(rec.t, rec.quat)
    lag, r = best_lag(rec.t, speed, t_mid, att, mask)
    peak = float(speed.max())
    return {
        "lag_ms": round(1000 * lag, 2),
        "r": round(r, 3),
        "trusted": r >= MIN_R,
        "fastest_dps": round(peak, 0),
        "roll_error_deg_at_fastest": round(abs(lag) * peak, 2),
        "roll_error_deg_at_1500": round(abs(lag) * ROLL_RATE_DPS, 2),
        "samples": int(mask.sum()),
        "method": "attitude turning speed against |rotation rate| over the fast swings, Pearson r, 0.5 ms steps",
    }


__all__ = ["attitude_lag", "attitude_speed_dps", "best_lag"]
