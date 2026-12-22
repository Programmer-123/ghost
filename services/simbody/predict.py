"""What each simulated body says a change is worth. Report only: SIMULATED numbers, never advice.

Owner: aryan.
"""
from __future__ import annotations

import numpy as np

from .body import MPH, run
from .fit import Player

D = np.pi / 180
# The launch state in terms a coach uses. Each row moves (hip, sho, arm, reach, bat) and their rates.
FEATURES = ("turned_back", "separation", "arm_back", "reach", "bat_lag", "hip_speed", "arm_speed", "reach_speed",
            "bat_speed")
UNITS = np.array([D, D, D, 0.01, D, 10 * D, 10 * D, 0.1, 10 * D])
# named changes a coach could ask for, as feature steps
FIXES = {
    "turn the whole body 5 deg further back": (0, 5.0),
    "5 deg more hip-shoulder separation": (1, 5.0),
    "arms 5 deg further back behind the chest": (2, 5.0),
    "hands 3 cm closer to the body": (3, -3.0),
    "bat 10 deg further round behind": (4, 10.0),
    "hips 50 deg/s faster at the start": (5, 5.0),
}


def features(state, rate):
    """Launch state -> the nine features, in UNITS. Bigger = more turned back, more gap, more reach, more speed."""
    hip, sho, arm, rad, bat = state
    dh, ds, da, dr, db = rate
    return np.array([-hip, -(sho - hip), -(arm - sho), rad, -(bat - arm), dh, da - ds, dr, db - da]) / UNITS


def from_features(f, sho_rate):
    f = np.asarray(f) * UNITS
    hip = -f[0]
    sho = hip - f[1]
    arm = sho - f[2]
    bat = arm - f[4]
    return (np.array([hip, sho, arm, f[3], bat]),
            np.array([f[5], sho_rate, sho_rate + f[6], f[7], sho_rate + f[6] + f[8]]))


def speed(pl: Player, state, rate, params=None) -> float:
    """Bat speed (mph) when this body launches from another state with the same muscles.

    The passive tissue keeps the player's usual gaps, so launching with more gap stretches it.
    """
    p = pl.params if params is None else params
    return run(state, rate, p, pl.consts, pl.contact_bat, pl.ss, pl.usual)[0] * MPH


def retimed_speed(pl: Player, state, rate) -> float:
    """The same, after the player relearns when each muscle switches on (strength unchanged, 30 ms either way)."""
    from scipy.optimize import minimize

    def loss(d):
        p = pl.params.copy()
        p[5:] += np.clip(d, -0.03, 0.03)
        v = speed(pl, state, rate, p)
        return -(v if np.isfinite(v) else 0.0) + 2000.0 * float(np.sum(np.asarray(d) ** 2))

    r = minimize(loss, np.zeros(5), method="Powell", bounds=[(-0.03, 0.03)] * 5, options={"maxfev": 250, "xtol": 1e-4})
    return speed(pl, state, rate, pl.params + np.r_[np.zeros(5), r.x])


def slopes(pl: Player) -> np.ndarray:
    """mph per UNIT of each feature, by central difference."""
    f0 = features(pl.state, pl.rate)
    out = np.empty(len(f0))
    for k in range(len(f0)):
        h = 2.0
        up, dn = f0.copy(), f0.copy()
        up[k] += h
        dn[k] -= h
        out[k] = (speed(pl, *from_features(up, pl.rate[1])) - speed(pl, *from_features(dn, pl.rate[1]))) / (2 * h)
    return out


__all__ = ["FEATURES", "FIXES", "features", "from_features", "speed", "slopes", "retimed_speed"]
