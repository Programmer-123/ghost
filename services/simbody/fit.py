"""Give each simulated body one real player's size, average swing and muscles. Report only.

Owner: aryan. A player's fit sees only their average swing, never how their speed changes from swing to swing.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from .body import MPH, constants, run

START = np.array([250.0, 250.0, 150.0, 200.0, 20.0, 0.0, 0.0, 0.02, 0.05, 0.03])
LOW = np.array([5.0, 5.0, 5.0, 1.0, 0.5, -0.15, -0.10, -0.05, -0.05, -0.05])
HIGH = np.array([5000.0, 3000.0, 1500.0, 1500.0, 300.0, 0.10, 0.10, 0.12, 0.14, 0.14])
SCALE = np.array([0.10, 0.10, 0.10, 0.03, 0.17])  # rad, m: what counts as one unit of path error
SPEED_UNIT = 0.7  # m/s
TIME_UNIT = 0.005
PRIOR_LOG, PRIOR_ON = 0.35, 0.02  # spread of strengths (log) and switch-on times (s) between players


@dataclass
class Player:
    user: int
    mean_speed: float  # mph
    state: np.ndarray
    rate: np.ndarray
    path: np.ndarray
    contact_bat: float
    t_contact: float
    ss: float
    consts: np.ndarray
    size: float
    params: np.ndarray | None = None
    speed_err: float = np.nan
    path_err: float = np.nan
    usual: np.ndarray | None = None  # shoulder turn every 10 ms, or empty for clock-cued muscles


def average(swings, cue: str = "turn") -> Player:
    s = swings
    n = int(round(np.median([len(x.path) for x in s])))
    path = np.mean([np.column_stack([np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(x.path)), x.path[:, j])
                                     for j in range(5)]) for x in s], axis=0)

    def m(f):
        return np.mean([getattr(x, f) for x in s], axis=0)

    state = m("state")
    turn = np.maximum.accumulate(path[:, 1]) + 1e-4 * np.arange(n)
    return Player(usual=turn if cue == "turn" else np.zeros(0), user=s[0].user, mean_speed=float(m("speed")),
                  state=state, rate=m("rate"), path=path,
                  contact_bat=float(m("contact")[4]), t_contact=float(m("t_contact")), ss=float(m("ss_radius")),
                  consts=constants(m("mass"), m("height"), m("bat_mass"), m("bat_len"), m("tilt"), state),
                  size=float(m("mass") * m("height") / 144.0))


def _x(p):
    return np.r_[np.log(p[:5]), p[5:]]


def _p(x):
    return np.r_[np.exp(x[:5]), x[5:]]


def fit(pl: Player, prior: np.ndarray, weight: float = 1.0, starts: int = 3) -> Player:
    """Least squares on the average path, time to contact and speed, pulled towards the group's muscles."""
    pri = _x(prior)
    pri[:5] += np.log(pl.size)
    spread = np.r_[np.full(5, PRIOR_LOG), np.full(5, PRIOR_ON)]

    def res(x):
        v, t, path = run(pl.state, pl.rate, _p(x), pl.consts, pl.contact_bat, pl.ss, pl.usual)
        k = len(pl.path)
        got = path[:k]
        e = np.where(np.isfinite(got), (got - pl.path) / SCALE, 3.0)
        # past contact the simulated path stops: hold the last error rather than a cliff
        vv = v if np.isfinite(v) else 10.0
        return np.r_[np.clip(e, -5, 5).ravel() / np.sqrt(k), (vv * MPH - pl.mean_speed) / (SPEED_UNIT * MPH),
                     (t - pl.t_contact) / TIME_UNIT, weight * (x - pri) / spread]

    best = None
    rng = np.random.default_rng(pl.user)
    for i in range(starts):
        x0 = np.clip(pri + (rng.normal(size=10) * spread * 0.7 if i else 0), _x(LOW), _x(HIGH))
        r = least_squares(res, x0, bounds=(_x(LOW), _x(HIGH)), diff_step=1e-3, max_nfev=80)
        if best is None or r.cost < best.cost:
            best = r
    pl.params = _p(best.x)
    v, t, path = run(pl.state, pl.rate, pl.params, pl.consts, pl.contact_bat, pl.ss, pl.usual)
    k = min(len(pl.path), int(np.isfinite(path[:, 0]).sum()))
    pl.speed_err = float(v * MPH - pl.mean_speed)
    pl.path_err = float(np.degrees(np.sqrt(np.mean((path[:k] - pl.path[:k])[:, [0, 1, 2, 4]] ** 2))))
    return pl
