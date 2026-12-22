"""The frozen test: does the simulated body predict real swing-to-swing changes, and whose? Report only.

Owner: aryan. Bars were committed before the 65 locked players were read. See docs/frontier/SIMBODY.md.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np

from .fit import HIGH, LOW, START, average, fit
from .predict import FEATURES, FIXES, features, retimed_speed, slopes, speed

BARS = {
    "G0_speed_err_mph": 1.5, "G0_path_err_deg": 10.0,
    "T1_r": 0.20, "T1_gain": 0.02,
    "T2_p": 0.05, "T2_gain": 0.01,
    "T3_min_clear": 3, "T3_max_wrong": 1,
    "POWER": 0.80,
}
RIDGE = 5.0
FOLDS = 10
SEED = 20261222


@dataclass
class Table:
    x: np.ndarray  # launch features minus the player's own mean
    z: np.ndarray  # contact height and depth minus own mean (where the ball was)
    y: np.ndarray  # measured bat speed minus own mean, mph
    sim: np.ndarray  # simulated bat speed minus own mean, same muscles
    retimed: np.ndarray
    slope: np.ndarray  # players x features, mph per unit
    row: np.ndarray  # player index of each swing


def _fit(a):
    return fit(average(a[0]), a[1], a[2])


def build(swings, prior=None, workers=4):
    """Fit one body per player. prior None learns the group's muscles from these players; else it is reused."""
    by: dict[int, list] = {}
    for s in swings:
        by.setdefault(s.user, []).append(s)
    by = {u: v for u, v in by.items() if len(v) >= 3}
    with ProcessPoolExecutor(workers) as ex:
        if prior is None:
            prior = START
            for i in range(5):
                ps = list(ex.map(_fit, [(v, prior, 0.3 if i < 4 else 1.0) for v in by.values()], chunksize=2))
                prior = np.clip(np.median([np.r_[p.params[:5] / p.size, p.params[5:]] for p in ps], axis=0), LOW, HIGH)
        players = list(ex.map(_fit, [(v, prior, 1.0) for v in by.values()], chunksize=2))
        rows = list(ex.map(_rows, zip(players, by.values()), chunksize=2))
    cat = [np.concatenate([r[k] for r in rows]) for k in range(5)]
    return players, prior, Table(*cat, slope=np.array([r[5] for r in rows]),
                                 row=np.concatenate([np.full(len(r[2]), i) for i, r in enumerate(rows)]))


def _rows(a):
    pl, ss = a
    f = np.array([features(s.state, s.rate) for s in ss])
    z = np.array([[s.height_c * 10, s.depth_c * 10] for s in ss])
    y = np.array([s.speed for s in ss])
    h = np.array([speed(pl, s.state, s.rate) for s in ss])
    r = np.array([retimed_speed(pl, s.state, s.rate) for s in ss])

    def c(v):
        return np.nan_to_num(v - np.nanmean(v, axis=0))

    return c(f), c(z), c(y), c(h), c(r), slopes(pl)


def _ridge(a, y, lam=RIDGE):
    s = np.sqrt(np.mean(a**2, axis=0)) + 1e-9
    b = np.linalg.solve((a / s).T @ (a / s) + lam * np.eye(a.shape[1]), (a / s).T @ y)
    return b / s


def folds(n, seed=SEED):
    f = np.arange(n) % FOLDS
    np.random.default_rng(seed).shuffle(f)
    return f


def oof(a, y, row, fold):
    out = np.empty(len(y))
    for k in range(FOLDS):
        te = fold[row] == k
        out[te] = a[te] @ _ridge(a[~te], y[~te])
    return out


def personal(t: Table, slope=None):
    """What each body says beyond the average body."""
    s = t.slope if slope is None else slope
    s = np.nan_to_num(s, nan=0.0)
    return np.sum((s - s.mean(0))[t.row] * t.x, axis=1)


def coef_last(a, y):
    """Plain least-squares t value of the last column."""
    q = a[:, :-1]
    e = a[:, -1] - q @ np.linalg.lstsq(q, a[:, -1], rcond=None)[0]
    r = y - q @ np.linalg.lstsq(q, y, rcond=None)[0]
    g = (e @ r) / (e @ e)
    return float(g), float(g * np.sqrt(e @ e) / np.sqrt(np.mean((r - g * e) ** 2)))


def permuted_p(t: Table, y, n=1000, seed=SEED):
    """Give every player somebody else's body. One-sided."""
    base = np.column_stack([t.x, t.z])
    g, tv = coef_last(np.column_stack([base, personal(t)]), y)
    rng = np.random.default_rng(seed)
    null = [coef_last(np.column_stack([base, personal(t, t.slope[rng.permutation(len(t.slope))])]), y)[1]
            for _ in range(n)]
    return g, tv, float((1 + np.sum(np.array(null) >= tv)) / (n + 1))


def _boot(fn, row, n=2000, seed=SEED):
    rng = np.random.default_rng(seed)
    ids = [np.flatnonzero(row == i) for i in range(row.max() + 1)]
    v = [fn(np.concatenate([ids[j] for j in rng.integers(0, len(ids), len(ids))])) for _ in range(n)]
    return [float(q) for q in np.percentile(v, [2.5, 97.5])]


def power(t: Table, noise: float, scale=1.0, n=60, seed=SEED) -> float:
    """Planted worlds: the personal part is real at `scale` times the simulator's size. How often do we see it?"""
    rng = np.random.default_rng(seed)
    hit = 0
    for _ in range(n):
        y = scale * personal(t) + rng.normal(0, noise, len(t.y))
        for i in range(t.row.max() + 1):
            y[t.row == i] -= y[t.row == i].mean()
        hit += permuted_p(t, y, 100, int(rng.integers(1 << 30)))[2] < BARS["T2_p"]
    return hit / n


def judge(players, t: Table) -> dict:
    y, base = t.y, np.column_stack([t.x, t.z])
    fold = folds(len(players))
    out: dict = {"players": len(players), "swings": len(y), "bars": BARS}
    err = float(np.sqrt(np.mean([p.speed_err**2 for p in players])))
    path = float(np.median([p.path_err for p in players]))
    out["G0"] = dict(speed_err_mph=err, path_err_deg=path,
                     ok=err <= BARS["G0_speed_err_mph"] and path <= BARS["G0_path_err_deg"])

    def gain(col):
        b0, b1 = oof(base, y, t.row, fold), oof(np.column_stack([base, col]), y, t.row, fold)

        def f(i):
            return 1 - np.sqrt(np.mean((y[i] - b1[i]) ** 2) / np.mean((y[i] - b0[i]) ** 2))

        return float(f(np.arange(len(y)))), _boot(f, t.row)

    b0 = oof(base, y, t.row, fold)
    out["simple_rule"] = dict(r=float(np.corrcoef(b0, y)[0, 1]),
                              error_cut=float(1 - np.sqrt(np.mean((y - b0) ** 2) / np.mean(y**2))))
    for name, s in (("T1", t.sim), ("T1_retimed", t.retimed)):
        r = float(np.corrcoef(s, y)[0, 1])
        ci = _boot(lambda i, s=s: np.corrcoef(s[i], y[i])[0, 1], t.row)
        g, gci = gain(s)
        out[name] = dict(r=r, r_ci=ci, gain=g, gain_ci=gci,
                         ok=bool(r >= BARS["T1_r"] and ci[0] > 0 and g >= BARS["T1_gain"] and gci[0] > 0))
    g, tv, p = permuted_p(t, y)
    ga, gci = gain(personal(t))
    out["T2"] = dict(coef=g, t=tv, p=p, gain=ga, gain_ci=gci, size_mph=float(personal(t).std()),
                     ok=bool(g > 0 and p < BARS["T2_p"] and ga >= BARS["T2_gain"]))
    b = np.linalg.lstsq(base, y, rcond=None)[0]
    ci = np.array([_boot(lambda i, k=k: np.linalg.lstsq(base[i], y[i], rcond=None)[0][k], t.row, 500)
                   for k in range(6)])
    med = np.nanmedian(t.slope, axis=0)
    out["T3"] = dict(fixes={n: dict(real=float(b[k] * d), real_ci=sorted([float(ci[k, 0] * d), float(ci[k, 1] * d)]),
                                    sim=float(med[k] * d)) for n, (k, d) in FIXES.items()})
    clear = [k for k in range(6) if ci[k, 0] * ci[k, 1] > 0]
    wrong = [FEATURES[k] for k in clear if med[k] * b[k] < 0]
    out["T3"].update(clear=len(clear), wrong=wrong,
                     ok=len(clear) >= BARS["T3_min_clear"] and len(wrong) <= BARS["T3_max_wrong"])
    noise = float(np.sqrt(np.sum((y - base @ b) ** 2) / (len(y) - len(players) - base.shape[1])))
    out["noise_mph"] = noise
    out["power"] = {str(s): power(t, noise, s) for s in (1.0, 2.0)}
    out["useful"] = bool(out["G0"]["ok"] and out["T1"]["ok"] and out["T2"]["ok"])
    return out
