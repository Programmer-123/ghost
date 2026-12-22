"""Methods that must change their answer when the question is turned round. Owner: aryan.

Every question compares two pictures: the fault and the fix. If "elbow low" is the fault and the clip says 0.7, then
with "elbow high" as the fault the same clip has to say 0.3. A model without a constant term, fed only readings that
change sign with the question, obeys that (all but the `extreme` reading, which is the highest value for one question
and the lowest for the other, so there it is close and not exact). It cannot lean on "coaches mostly show the right
way", so its score is evidence from the body and nothing else.
"""

from __future__ import annotations

import numpy as np

from coachyt import folds, score, signals
from coachyt.lab import Side, Spare, method
from coachyt.methods_signals import KNOWS, away

PULL = (3.0, 10.0, 30.0, 100.0, 300.0)


def fit_odd(a: np.ndarray, y: np.ndarray, w: np.ndarray, pull: np.ndarray, start: np.ndarray, steps: int = 30
            ) -> np.ndarray:
    """Logistic regression without a constant, pulled towards `start` with strength `pull` (one per column)."""
    b = start.copy()
    for _ in range(steps):
        p = 1 / (1 + np.exp(-np.clip(a @ b, -30, 30)))
        g = a.T @ (w * (p - y)) + pull * (b - start)
        h = (a * (w * p * (1 - p))[:, None]).T @ a + np.diag(pull)
        step = np.linalg.solve(h, g)
        b -= step
        if np.abs(step).max() < 1e-5:
            break
    return b


def balanced(y: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Faults and fixes weigh the same in total: there are about four fixes for each fault."""
    w = w * (y >= 0)
    return w * np.where(y == 1, 0.5 / max(w[y == 1].sum(), 1e-6), 0.5 / max(w[y == 0].sum(), 1e-6)) * w.sum()


def columns(z: np.ndarray, lines: list[list], own: bool) -> np.ndarray:
    """The directed readings, unknown ones at 0. With `own`, also one column per measurement, so that the ones a
    phone skeleton reads badly can count for less."""
    d = np.nan_to_num(signals.directed(z, lines)[:, :-1])
    if not own:
        return d
    st, each = {s: i for i, s in enumerate(signals.READ)}, np.zeros((len(z), len(signals.SIDED) + len(signals.PLAIN)))
    kinds = {k: i for i, k in enumerate((*signals.SIDED, *signals.PLAIN))}
    for i, ms in enumerate(lines):
        for c, m, way in ms:
            v = [z[i, signals.AT_COL[c], st[k]] * way for k in (m, "whole", "high" if way > 0 else "low")]
            each[i, kinds[c.split(":")[0]]] += np.nanmean([*v, 0.0]) / len(ms)
    return np.c_[d, each]


def _odd(own: bool, clear_only: bool):
    def f(train: Side, test: Side, spare: Spare, seed: int) -> dict[str, np.ndarray]:
        za, zb = away(train, test)
        a, b = columns(za, list(train.lines2), own), columns(zb, list(test.lines2), own)
        y = train.clear if clear_only else train.fault
        use = (y >= 0) & (np.abs(a).sum(1) > 0)
        val = folds.held_back(list(train.group), use, salt=str(seed))
        k = len(signals.DIRECTED)
        start = np.r_[np.full(k, 1.0 / k), np.zeros(a.shape[1] - k)]
        best = (-1.0, None)
        for pull in PULL:
            strong = np.r_[np.full(k, pull), np.full(a.shape[1] - k, pull)]
            fit = use & ~val
            c = fit_odd(a[fit], y[fit], balanced(y[fit], train.w[fit]), strong, start)
            best = max(best, (score.auc(a[val] @ c, y[val]), pull), key=lambda t: t[0])
        strong = np.full(a.shape[1], best[1])
        c = fit_odd(a[use], y[use], balanced(y[use], train.w[use]), strong, start)
        p = 1 / (1 + np.exp(-b @ c))
        return {"fault": np.c_[1 - p, p]}
    return f


method("odd", knows=KNOWS)(_odd(False, False))
method("odd_clear", knows=KNOWS)(_odd(False, True))
method("odd_each", knows=KNOWS)(_odd(True, False))
method("odd_each_clear", knows=KNOWS)(_odd(True, True))
