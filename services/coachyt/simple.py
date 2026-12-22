"""The simple methods the network has to beat. Owner: aryan.

Never see the movement: shares of each answer by sport and stroke, and a linear model on sport, stroke, body part,
phase and the cue's words. See the movement: a linear model and boosted trees on the plain measurements.
Every setting is chosen on held-back channels, then the model is fitted again on all the training channels.
"""

from __future__ import annotations

import warnings

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

EPS = 1e-6
LINEAR_C = (0.001, 0.003, 0.01, 0.03, 0.1, 0.3)
TREES = ({"max_leaf_nodes": 6, "l2_regularization": 20.0}, {"max_leaf_nodes": 16, "l2_regularization": 50.0})


def log_loss_rows(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    return -np.log(np.clip(p[np.arange(len(y)), y], EPS, 1))


def shares(keys_train: list[np.ndarray], y: np.ndarray, w: np.ndarray, keys: list[np.ndarray], n: int,
           strength: float = 20.0) -> np.ndarray:
    """Answer shares, from general to specific. Each finer key is pulled towards the coarser one it sits in."""
    base = np.bincount(y, w, minlength=n) + 0.5
    p = np.repeat((base / base.sum())[None], len(keys[0]), 0)
    for kt, k in zip(keys_train, keys):
        m = int(max(kt.max(initial=0), k.max(initial=0))) + 1
        table = np.zeros((m, n))
        np.add.at(table, (kt, y), w)
        p = (table[k] + strength * p) / (table[k].sum(1, keepdims=True) + strength)
    return p


def onehot(codes: np.ndarray, n: int) -> np.ndarray:
    return np.eye(n, dtype=np.float32)[codes]


class Words:
    """Cue sentences to a few dozen numbers. Fitted on training channels only."""

    def __init__(self, texts: list[str], size: int = 48, seed: int = 0):
        self.tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=4000, sublinear_tf=True)
        try:
            x = self.tfidf.fit_transform(texts)
        except ValueError:  # too few repeated words to build a vocabulary
            self.tfidf, self.size = None, 1
            return
        self.size = max(1, min(size, min(x.shape) - 1))
        with np.errstate(all="ignore"):  # identical sentences have no spread to explain
            self.svd = TruncatedSVD(self.size, random_state=seed).fit(x)

    def __call__(self, texts: list[str]) -> np.ndarray:
        if self.tfidf is None:
            return np.zeros((len(texts), 1), np.float32)
        return (self.svd.transform(self.tfidf.transform(texts)) * 4).astype(np.float32)


def _full(model, x: np.ndarray, n: int) -> np.ndarray:
    """Probabilities with a column for every class, also the ones the training rows never had."""
    p = np.full((len(x), n), EPS)
    p[:, model.classes_.astype(int)] = model.predict_proba(x)
    return p / p.sum(1, keepdims=True)


class Linear:
    name = "linear"

    def __init__(self, c: float):
        self.c = c

    def fit(self, x, y, w):
        self.fill = np.nan_to_num(np.nanmedian(x, 0))
        z = np.where(np.isfinite(x), x, self.fill)
        self.scale = StandardScaler().fit(z)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            warnings.simplefilter("ignore", FutureWarning)  # newer scikit-learn renames C; older has only C
            self.model = LogisticRegression(C=self.c, max_iter=400).fit(self._z(x), y, sample_weight=w)
        return self

    def _z(self, x):
        return np.clip(self.scale.transform(np.where(np.isfinite(x), x, self.fill)), -5, 5)

    def predict(self, x, n):
        return _full(self.model, self._z(x), n)


class Trees:
    name = "trees"

    def __init__(self, rounds: int, **kw):
        self.model = HistGradientBoostingClassifier(learning_rate=0.06, max_iter=rounds, min_samples_leaf=30,
                                                    max_features=0.3, early_stopping=False, random_state=0, **kw)

    def fit(self, x, y, w):
        self.model.fit(x, y, sample_weight=w)
        return self

    def predict(self, x, n):
        return _full(self.model, x, n)


def tuned(kind: str, x, y, w, fit: np.ndarray, val: np.ndarray, n: int, rounds: int = 200):
    """Choose settings on the held-back rows, then fit on fit + val. Returns (model, held-back probabilities)."""
    best = (np.inf, None, None)
    if kind == "linear":
        for c in LINEAR_C:
            p = Linear(c).fit(x[fit], y[fit], w[fit]).predict(x[val], n)
            best = min(best, (float(np.average(log_loss_rows(p, y[val]), weights=w[val])), c, p), key=lambda b: b[0])
        model = Linear(best[1])
    else:
        for kw in TREES:
            m = Trees(rounds, **kw).fit(x[fit], y[fit], w[fit])
            for i, q in enumerate(m.model.staged_predict_proba(x[val]), 1):
                if i % 10:
                    continue
                p = np.full((int(val.sum()), n), EPS)
                p[:, m.model.classes_.astype(int)] = q
                loss = float(np.average(log_loss_rows(p, y[val]), weights=w[val]))
                best = min(best, (loss, (i, kw), p), key=lambda b: b[0])
        model = Trees(best[1][0], **best[1][1])
    both = fit | val
    return model.fit(x[both], y[both], w[both]), best[2]
