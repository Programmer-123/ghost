"""Methods that know two numbers for each question: the body with the fault, and the body done right. Owner: aryan.

`lines3` holds, for each named measurement, the number expected with the fault and the number when right. The evidence
in a clip is how far its reading sits from the usual, towards the fault. Where the usual body sits between the two
numbers is known before any clip is seen, so it is kept in a column of its own (`near`), and the no-movement method
is told it too. Everything here changes sign when the question is turned round, but for one small thing: `extreme` is
how high the measurement gets for one question and how low it gets for the other.
"""

from __future__ import annotations

import warnings

import numpy as np

from coachyt import folds, score, signals
from coachyt.lab import Side, Spare, method, usual_over_time
from coachyt.methods_odd import PULL, balanced, fit_odd
from coachyt.methods_signals import away

KNOWS = ("place", "part", "lines2", "lines3")
WAYS = ("named", "ready", "back", "contact", "finish", "whole", "extreme", "spoken")
KINDS = {k: i for i, k in enumerate((*signals.SIDED, *signals.PLAIN))}
AT = {m: i for i, m in enumerate(signals.READ)}


def weights(ms: list[list], wide: np.ndarray) -> np.ndarray:
    """How much each named measurement counts: surer lines and wider gaps count more."""
    w = np.array([u * np.clip(abs(f - r) / wide[signals.AT_COL[c]], 0.3, 3) for c, m, f, r, u in ms])
    return w / w.sum()


def evidence(s: Side, z: np.ndarray, usual: dict) -> dict[str, np.ndarray]:
    """For each row: `lines2` and `lines3`, (rows, WAYS) how far the clip sits towards the fault; `near`, where the
    usual body sits; `each`, (rows, KINDS) the same split by measurement. Zero where nothing can be read."""
    n = len(s)
    out = {"lines2": np.nan_to_num(signals.directed(z, list(s.lines2))[:, :-1]), "lines3": np.zeros((n, len(WAYS))),
           "near": np.zeros((n, 1)), "each": np.zeros((n, len(KINDS)))}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for i, ms in enumerate(s.lines3):
            if not ms:
                continue
            mid, wide = usual[s.place[i]]
            w = weights(ms, wide)
            v = np.zeros((len(ms), len(WAYS)))
            for j, (c, m, fault, right, _) in enumerate(ms):
                k, way = signals.AT_COL[c], np.sign(fault - right)
                at = [AT[m], *(AT[a] for a in WAYS[1:6]), AT["high" if way > 0 else "low"], AT["spoken"]]
                v[j] = z[i, k, at] * way
                if m != "moves":
                    out["near"][i, 0] += w[j] * way * np.clip((mid[k] - (fault + right) / 2) / wide[k], -4, 4)
                out["each"][i, KINDS[c.split(":")[0]]] += w[j] * np.nan_to_num(np.nanmean(v[j, [0, 5, 6]]))
            ok = np.isfinite(v)
            out["lines3"][i] = (np.where(ok, v, 0) * w[:, None]).sum(0) / np.maximum((ok * w[:, None]).sum(0), 1e-6)
    return out


def _answer(lean: np.ndarray) -> dict[str, np.ndarray]:
    p = 1 / (1 + np.exp(-lean))
    return {"fault": np.c_[1 - p, p]}


def _plain(parts: tuple[str, ...]):
    def f(train: Side, test: Side, spare: Spare, seed: int) -> dict[str, np.ndarray]:
        e = evidence(test, away(train, test)[1], usual_over_time(train))
        return _answer(sum(e[p].mean(1) for p in parts))
    return f


def _learned(parts: tuple[str, ...], clear_only: bool = True):
    def f(train: Side, test: Side, spare: Spare, seed: int) -> dict[str, np.ndarray]:
        usual, (za, zb) = usual_over_time(train), away(train, test)
        a, b = (np.concatenate([evidence(s, z, usual)[p] for p in parts], 1) for s, z in ((train, za), (test, zb)))
        y = train.clear if clear_only else train.fault
        use = (y >= 0) & (np.abs(a).sum(1) > 0)
        val = folds.held_back(list(train.group), use, salt=str(seed))
        start = np.concatenate([np.full(k, 0.0 if p == "each" else 1.0 / k) for p, k in
                                ((p, {"near": 1, "each": len(KINDS)}.get(p, len(WAYS))) for p in parts)])
        best = (-1.0, PULL[0])
        for pull in PULL:
            fit = use & ~val
            c = fit_odd(a[fit], y[fit], balanced(y[fit], train.w[fit]), np.full(len(start), pull), start)
            best = max(best, (score.auc(a[val] @ c, y[val]), pull))
        c = fit_odd(a[use], y[use], balanced(y[use], train.w[use]), np.full(len(start), best[1]), start)
        return _answer(b @ c)
    return f


method("aim", knows=KNOWS)(_plain(("lines3",)))
method("aim_near", knows=KNOWS)(_plain(("lines3", "near")))
method("aim_both", knows=KNOWS)(_plain(("lines2", "lines3")))
method("aim_odd", knows=KNOWS)(_learned(("lines2", "lines3", "near")))
method("aim_odd_each", knows=KNOWS)(_learned(("lines2", "lines3", "near", "each")))
method("aim_odd_quiet", knows=KNOWS)(_learned(("lines2", "lines3", "each")))
