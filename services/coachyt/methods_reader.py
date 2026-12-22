"""One reader for every question: it learns which readings of the body speak for which measurement. Owner: aryan.

The question is a signed list of measurements (`lines2`): plus where the fault measures higher, minus where lower. The
clip is a list of readings, each as "how far from the usual for this stroke". The answer is question x table x
readings. The table starts as "each measurement speaks for itself" and is pulled back towards that, so with little
data it is the plain measurement, and with more data it learns that a low hip also shows in the knee. Turning the
question round flips the answer, by construction.

It learns from single stills where it can: a clear answer at second 3.2 is matched with the body at second 3.2.
"""

from __future__ import annotations

import warnings

import numpy as np

from coachyt import folds, run, score, signals
from coachyt.lab import Side, Spare, method
from coachyt.methods_odd import balanced, fit_odd
from coachyt.methods_signals import KNOWS
from coachyt.pack import FPS

KINDS = (*signals.SIDED, *signals.PLAIN)
KIND_AT = {k: i for i, k in enumerate(KINDS)}
HALF = 5  # frames either side of a still
AT_MOVES = signals.READ.index("moves")


def usual_over_time(s: Side, least: int = 40) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """(middle, spread) of every measurement for each place, from every third frame of these clips."""
    out, t = {}, s.time[s.own][:, ::3].astype(np.float32)
    place, sport = s.place[s.own], s.sport[s.own]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for p in range(len(run.SPORTS) * len(run.FAMILIES)):
            use = place == p
            if use.sum() < least:
                use = sport == p // len(run.FAMILIES)
            if use.sum() < least:
                use = np.ones(len(place), bool)
            lo, mid, hi = np.nanpercentile(t[use].reshape(-1, t.shape[2]), (25, 50, 75), axis=0)
            out[p] = mid, np.maximum((hi - lo) / 1.35, 1e-3)
    return out


def away_over_time(s: Side, usual: dict) -> np.ndarray:
    """(rows, frames, columns) in spreads from the usual, NaN where unseen."""
    mid = np.stack([usual[p][0] for p in s.place])[:, None]
    wide = np.stack([usual[p][1] for p in s.place])[:, None]
    return np.clip((s.time.astype(np.float32) - mid) / wide, -4, 4)


def signed(lines: np.ndarray) -> np.ndarray:
    """(rows, columns): +1 where the fault measures higher, -1 where lower, shared out over the named ones."""
    out = np.zeros((len(lines), len(signals.COLUMNS)), np.float32)
    for i, ms in enumerate(lines):
        for c, m, way in ms:
            if m != "moves":
                out[i, signals.AT_COL[c]] += way / len(ms)
    return out


def cross(q: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Question x readings, flattened, only where the question names something."""
    return (q[:, :, None] * np.nan_to_num(z)[:, None, :]).reshape(len(q), -1)


def windows(s: Side) -> dict[str, np.ndarray]:
    """Which frames to read, one weight per frame: around each clear still, and the moments of the strokes."""
    return {}


def _at_stills(s: Side, z: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(row, readings around the still, 1 fault or 0 fix) for every clear still."""
    row, got, y = [], [], []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for i, k in zip(*np.nonzero(np.isfinite(s.stills[:, :, 1]))):
            at = int(round(float(s.stills[i, k, 0]) * FPS))
            part = z[i, max(0, at - HALF):at + HALF + 1]
            if len(part) and np.isfinite(part[:, 0]).any():
                row.append(i)
                got.append(np.nanmean(part, 0))
                y.append(int(s.stills[i, k, 1]))
    return np.array(row, int), np.array(got, np.float32).reshape(-1, z.shape[2]), np.array(y, int)


def _reader(size: int, only_stills: bool, pulls=(10.0, 30.0, 100.0, 300.0)):
    def f(train: Side, test: Side, spare: Spare, seed: int) -> dict[str, np.ndarray]:
        usual = usual_over_time(train)
        za, zb = away_over_time(train, usual), away_over_time(test, usual)
        row, near, y = _at_stills(train, za)
        qa, qb = signed(train.lines2), signed(test.lines2)
        named = np.abs(qa[row]).sum(1) > 0
        row, near, y = row[named], near[named], y[named]
        n = len(signals.COLUMNS)
        start = np.eye(n).ravel() * 0.5
        x = cross(qa[row], near)
        used = np.abs(x).sum(0) > 0
        w = balanced(y, train.w[row] / np.bincount(row, minlength=len(train))[row])
        val = folds.held_back(list(train.group[row]), np.ones(len(row), bool), salt=str(seed))
        best = (-1.0, 0.0)
        for pull in pulls:
            c = fit_dual(x[~val][:, used], y[~val], w[~val], pull, start[used])
            best = max(best, (score.auc(x[val][:, used] @ c, y[val]), pull))
        table = start.copy()
        table[used] = fit_dual(x[:, used], y, w, best[1], start[used])
        speak = np.einsum("rc,cd,rtd->rt", qb, table.reshape(n, n), np.nan_to_num(zb), optimize=True)
        lean = over_clip(speak, test)
        p = 1 / (1 + np.exp(-lean))
        return {"fault": np.c_[1 - p, p]}
    return f


def fit_dual(a: np.ndarray, y: np.ndarray, w: np.ndarray, pull: float, start: np.ndarray, steps: int = 25
             ) -> np.ndarray:
    """fit_odd for many columns and few rows: the same answer, solved over the rows."""
    if a.shape[1] <= a.shape[0]:
        return fit_odd(a, y, w, np.full(a.shape[1], pull), start)
    k, u, base = a @ a.T / pull, np.zeros(len(a)), a @ start  # weights are start + a.T @ u / pull
    for _ in range(steps):
        s = base + k @ u
        p = 1 / (1 + np.exp(-np.clip(s, -30, 30)))
        h = np.maximum(w * p * (1 - p), 1e-9)
        new = np.linalg.solve(k + np.diag(1 / h), (k @ u) - (w * (p - y)) / h)
        if np.abs(new - u).max() < 1e-6:
            break
        u = new
    return start + a.T @ u / pull


def over_clip(speak: np.ndarray, s: Side) -> np.ndarray:
    """One number for the clip from the evidence at every frame: the middle over the clip, the strokes and the time
    at which the coach spoke, each counting once."""
    out = np.zeros(len(s))
    hand = signals.AT_COL["hand_speed:hitting"]
    for i in range(len(s)):
        ok = s.mask[i]
        if not ok.any():
            continue
        parts = [np.median(speak[i, ok])]
        found = signals.strokes(s.time[i, :, hand].astype(float))
        for m in ("back", "contact", "finish"):
            v = [speak[i, a:b][ok[a:b]].mean() for a, b in (f[m] for f in found) if ok[a:b].any()]
            if v:
                parts.append(np.median(v) / 3)
        if np.isfinite(s.said[i]).all():
            near = ok & (np.abs(np.arange(len(ok)) / FPS - s.said[i].mean()) <= np.ptp(s.said[i]) / 2 + 0.5)
            if near.any():
                parts.append(np.median(speak[i, near]))
        out[i] = np.sum(parts)
    return out


method("reader", knows=KNOWS)(_reader(0, True))
