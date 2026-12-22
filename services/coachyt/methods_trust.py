"""Learn how far each measurement can be trusted, and where. Owner: aryan.

Every named measurement of every question is one example: how far the clip sits towards the fault at each moment, which
measurement it is, how the camera saw the player and how well the joints were seen. Boosted trees learn from it, with
two rules built in: more towards the fault can never lower the answer, and turning the question round flips it.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from coachyt import folds, score, signals
from coachyt.lab import Side, Spare, method
from coachyt.methods_odd import balanced
from coachyt.methods_signals import KNOWS, away
from coachyt.pack import AT

KINDS = {k: i for i, k in enumerate((*signals.SIDED, *signals.PLAIN))}
MOMENT = {k: i for i, k in enumerate(signals.MOMENTS)}
_ARM, _LEG = (AT[13], AT[14], AT[15], AT[16]), (AT[25], AT[26], AT[27], AT[28])
SETTINGS = ({"max_leaf_nodes": 4, "learning_rate": 0.05}, {"max_leaf_nodes": 8, "learning_rate": 0.05})


def examples(s: Side, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(row of each example, columns): eight directed readings, their middle, then what is known about them."""
    row, out = [], []
    for i, ms in enumerate(s.lines2):
        for k, (c, m, way) in enumerate(ms):
            d = signals.directed(z[i:i + 1], [[[c, m, way]]])[0, :-1]
            if not np.isfinite(d).any():
                continue
            row.append(i)
            out.append([*d, np.nanmean(d), KINDS[c.split(":")[0]], MOMENT[m], k, len(ms), s.sport[i],
                        s.view[i], s.seen[i, _ARM].mean(), s.seen[i, _LEG].mean()])
    return np.array(row, int), np.array(out, np.float32).reshape(-1, len(signals.DIRECTED) + 9)


def turned(x: np.ndarray) -> np.ndarray:
    """The same examples with the question the other way round."""
    out = x.copy()
    out[:, :len(signals.DIRECTED) + 1] *= -1
    return out


def _model(rounds: int, kw: dict, seed: int) -> HistGradientBoostingClassifier:
    n = len(signals.DIRECTED) + 1
    kind = np.zeros(n + 8, bool)
    kind[[n, n + 1, n + 4]] = True
    return HistGradientBoostingClassifier(
        max_iter=rounds, min_samples_leaf=40, l2_regularization=5.0, max_features=0.5, early_stopping=False,
        random_state=seed, categorical_features=kind, monotonic_cst=[1] * n + [0] * 8, **kw)


def _logit(p: np.ndarray) -> np.ndarray:
    return np.log(np.clip(p, 1e-4, 1)) - np.log(np.clip(1 - p, 1e-4, 1))


def _per_row(v: np.ndarray, row: np.ndarray, n: int) -> np.ndarray:
    return np.bincount(row, v, n) / np.sqrt(np.maximum(np.bincount(row, minlength=n), 1))


def _trust(clear_only: bool):
    def f(train: Side, test: Side, spare: Spare, seed: int) -> dict[str, np.ndarray]:
        za, zb = away(train, test)
        (ra, a), (rb, b) = examples(train, za), examples(test, zb)
        y = (train.clear if clear_only else train.fault)[ra]
        ra, a, y = ra[y >= 0], a[y >= 0], y[y >= 0]
        w = balanced(y, train.w[ra] / np.bincount(ra, minlength=len(train))[ra])
        val = folds.held_back(list(train.group[ra]), np.ones(len(ra), bool), salt=str(seed))

        def fit(use: np.ndarray, rounds: int, kw: dict) -> HistGradientBoostingClassifier:
            x = np.concatenate([a[use], turned(a[use])])
            return _model(rounds, kw, seed).fit(x, np.r_[y[use], 1 - y[use]], sample_weight=np.r_[w[use], w[use]])

        best = (-1.0, 0, SETTINGS[0])
        for kw in SETTINGS:
            m = fit(~val, 160, kw)
            ways = zip(m.staged_predict_proba(a[val]), m.staged_predict_proba(turned(a[val])))
            for i, (p, q) in enumerate(ways, 1):
                if i % 20 == 0:
                    v = _per_row(_logit(p[:, 1]) - _logit(q[:, 1]), ra[val], len(train))
                    r = np.unique(ra[val])
                    truth = (train.clear if clear_only else train.fault)[r]
                    best = max(best, (score.auc(v[r], truth), i, kw), key=lambda t: t[0])
        m = fit(np.ones(len(ra), bool), best[1], best[2])
        v = _per_row((_logit(m.predict_proba(b)[:, 1]) - _logit(m.predict_proba(turned(b))[:, 1])) / 2, rb, len(test))
        p = 1 / (1 + np.exp(-v))
        return {"fault": np.c_[1 - p, p]}
    return f


method("trust", knows=KNOWS)(_trust(False))
method("trust_clear", knows=KNOWS)(_trust(True))
