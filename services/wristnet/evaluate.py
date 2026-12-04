"""Held-out scoring on the same block folds for every model, with the within-block shuffle test. Owner: aryan.

Each model is fitted inside every training fold and scored on the rows it never saw:

    minirocket   MiniRocket features (biases from the training windows only), scaled on the training rows, ridge
    scalar       ridge on the three watch numbers
    summary      ridge on 72 summary statistics of the window
    pca          ridge on the window's first 10 principal components (fitted on the training windows)
    nine         ridge on the nine features the model already reads, when they are given
    nine+window  ridge on the nine, then MiniRocket ridge on what the nine leave (their inner held-out residuals)

R squared is pooled over every held-out row: 1 - sum (y - y_hat)^2 / sum (y - mean y)^2 (model/evaluate.scores).
The gain is R^2(minirocket) - R^2(scalar). Its p value shuffles the target within blocks B times and runs the
whole thing again on each shuffle: p = (1 + #{shuffled gain >= gain}) / (B + 1).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Sequence

import numpy as np

from model.evaluate import lobo
from wristnet import minirocket as mr
from wristnet import ridge
from wristnet.features import PCA_COMPONENTS, fit_pca, summary_features

MODELS = ("minirocket", "scalar", "summary", "pca", "nine", "nine+window")
GAIN_MODELS = ("minirocket", "scalar")


class EvaluationError(ValueError):
    """Inputs the evaluation can't use."""


Fold = tuple[np.ndarray, np.ndarray, str]  # (training rows, held-out rows, what is held out)


def block_folds(groups: np.ndarray) -> list[Fold]:
    """Leave one block out, in the order the blocks were played (model/evaluate.lobo)."""
    split = lobo(SimpleNamespace(groups=np.asarray(groups)))
    return [(np.asarray(tr), np.asarray(te), str(g)) for tr, te, g in split.folds]


def session_fold(is_test: np.ndarray, name: str = "test session") -> list[Fold]:
    """One fold: train on the rows where is_test is False, test on the rest (train Saturday, test Sunday)."""
    is_test = np.asarray(is_test, dtype=bool)
    if is_test.all() or not is_test.any():
        raise EvaluationError("a train-then-test split needs rows on both sides")
    return [(np.flatnonzero(~is_test), np.flatnonzero(is_test), name)]


@dataclass
class Data:
    """Everything the models read, one row per hit."""

    X: np.ndarray  # (n, 6, 71) windows
    scalars: np.ndarray  # (n, 3) the three watch numbers
    groups: np.ndarray  # (n,) block of each hit
    nine: np.ndarray | None = None  # (n, 9) the nine features, when known

    def __post_init__(self) -> None:
        n = len(self.X)
        if self.scalars.shape != (n, 3) or len(self.groups) != n:
            raise EvaluationError(f"windows, scalars and blocks disagree on the number of hits: {n}, "
                                  f"{self.scalars.shape}, {len(self.groups)}")
        if self.nine is not None and self.nine.shape != (n, 9):
            raise EvaluationError(f"the nine features must be ({n}, 9), not {self.nine.shape}")
        if not np.isfinite(self.scalars).all():
            raise EvaluationError("a watch number is missing: drop that hit first")


@dataclass
class Config:
    """The fixed settings of a run."""

    num_features: int = mr.NUM_FEATURES
    seed: int = 0
    grid: np.ndarray = field(default_factory=lambda: ridge.GRID.copy())
    pca_components: int = PCA_COMPONENTS


class Engine:
    """Held-out predictions for any number of target columns, on fixed folds.

    The MiniRocket convolution outputs are worked out once (minirocket.Prepared), and each fold's kernel
    decomposition is kept after its first use, so later target columns cost only the ridge itself.
    """

    def __init__(self, data: Data, config: Config | None = None, folds: Sequence[Fold] | None = None):
        self.data = data
        self.config = config or Config()
        self.folds = list(folds) if folds is not None else block_folds(data.groups)
        if not self.folds:
            raise EvaluationError("no folds to evaluate")
        self._prepared: mr.Prepared | None = None
        self._summary: np.ndarray | None = None
        self._dec: dict[str, list[ridge.Decomposition]] = {}

    @property
    def prepared(self) -> mr.Prepared:
        if self._prepared is None:
            self._prepared = mr.Prepared(self.data.X, num_features=self.config.num_features, seed=self.config.seed)
        return self._prepared

    def held_out_rows(self) -> np.ndarray:
        return np.unique(np.concatenate([te for _, te, _ in self.folds]))

    def _features(self, name: str, train: np.ndarray, test: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        d = self.data
        if name == "minirocket":
            prep = self.prepared
            F = prep.features(prep.fit(train))
            return F[train], F[test]
        if name == "scalar":
            return d.scalars[train], d.scalars[test]
        if name == "summary":
            if self._summary is None:
                self._summary = summary_features(d.X)
            return self._summary[train], self._summary[test]
        if name == "pca":
            pca = fit_pca(d.X[train], self.config.pca_components)
            return pca.scores(d.X[train]), pca.scores(d.X[test])
        if name == "nine":
            if d.nine is None:
                raise EvaluationError("the nine features were not given")
            return d.nine[train], d.nine[test]
        raise EvaluationError(f"unknown model {name!r}: choose from {MODELS}")

    def decomposition(self, name: str, k: int) -> ridge.Decomposition:
        """Fold k's scaled kernel for one feature set (worked out once)."""
        if name not in self._dec:
            self._dec[name] = []
        decs = self._dec[name]
        while len(decs) <= k:
            train, test, _ = self.folds[len(decs)]
            Ztr, Zte = self._features(name, train, test)
            decs.append(ridge.decompose(Ztr, self.data.groups[train], Zte)[0])
        return decs[k]

    def predict(self, Y: np.ndarray, models: Sequence[str]) -> dict[str, np.ndarray]:
        """(n, m) held-out predictions per model; rows never held out stay NaN."""
        Y = np.asarray(Y, dtype=float)
        if Y.ndim == 1:
            Y = Y[:, None]
        if Y.shape[0] != len(self.data.X):
            raise EvaluationError(f"targets have {Y.shape[0]} rows, the data {len(self.data.X)}")
        out = {name: np.full(Y.shape, np.nan) for name in models}
        for k, (train, test, _) in enumerate(self.folds):
            for name in models:
                if name == "nine+window":
                    first = ridge.cross_validate(self.decomposition("nine", k), Y[train], self.config.grid,
                                                 inner_pred=True)
                    assert first.inner_pred is not None and first.pred_new is not None
                    rest = ridge.cross_validate(self.decomposition("minirocket", k), Y[train] - first.inner_pred,
                                                self.config.grid)
                    assert rest.pred_new is not None
                    out[name][test] = first.pred_new + rest.pred_new
                else:
                    res = ridge.cross_validate(self.decomposition(name, k), Y[train], self.config.grid)
                    assert res.pred_new is not None
                    out[name][test] = res.pred_new
        return out


def r2_columns(Y: np.ndarray, pred: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """(m,) pooled held-out R squared of each column over rows (the same formula as model/evaluate.scores)."""
    y, p = Y[rows], pred[rows]
    sst = ((y - y.mean(axis=0)) ** 2).sum(axis=0)
    sse = ((y - p) ** 2).sum(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(sst > 0, 1.0 - sse / sst, np.nan)


def mae_columns(Y: np.ndarray, pred: np.ndarray, rows: np.ndarray) -> np.ndarray:
    return np.abs(Y[rows] - pred[rows]).mean(axis=0)


def within_block_permutations(groups: np.ndarray, B: int, rng: np.random.Generator) -> np.ndarray:
    """(B, n) row orders, each shuffling rows only within their own block."""
    groups = np.asarray(groups)
    perms = np.tile(np.arange(groups.size), (B, 1))
    for g in dict.fromkeys(groups.tolist()):
        rows = np.flatnonzero(groups == g)
        for b in range(B):
            perms[b, rows] = rows[rng.permutation(rows.size)]
    return perms


@dataclass
class GainTest:
    """Held-out scores of each model on the real (unshuffled) columns, the gain and its shuffle p value."""

    r2: dict[str, np.ndarray]  # model -> (k,)
    mae: dict[str, np.ndarray]  # model -> (k,)
    gain: np.ndarray  # (k,) R^2(first) - R^2(second) of the compared pair
    p: np.ndarray  # (k,) within-block shuffle p value of the gain (NaN when B = 0)
    null_gains: np.ndarray  # (k, B)
    compared: tuple[str, str]
    B: int
    n_held_out: int


def gain_test(engine: Engine, Y: np.ndarray, B: int, rng: np.random.Generator,
              compared: tuple[str, str] = GAIN_MODELS, report: Sequence[str] = ()) -> GainTest:
    """R^2 of every model on each column of Y, and the gain of compared[0] over compared[1] with its p value.

    The shuffled columns go through exactly the same folds, scaling, penalty choice and fits as the real ones.
    Models in `report` are scored on the real columns only.
    """
    Y = np.asarray(Y, dtype=float)
    if Y.ndim == 1:
        Y = Y[:, None]
    n, k = Y.shape
    rows = engine.held_out_rows()
    perms = within_block_permutations(engine.data.groups, B, rng) if B > 0 else np.zeros((0, n), dtype=int)
    Ybig = np.concatenate([Y] + [Y[perm] for perm in perms], axis=1)  # column b * k + j: shuffle b of column j
    preds = engine.predict(Ybig, list(dict.fromkeys(compared)))
    r2_big = {name: r2_columns(Ybig, preds[name], rows) for name in compared}
    gains = (r2_big[compared[0]] - r2_big[compared[1]]).reshape(B + 1, k)
    observed, null = gains[0], gains[1:].T  # (k,), (k, B)
    p = (1.0 + (null >= observed[:, None]).sum(axis=1)) / (B + 1.0) if B > 0 else np.full(k, np.nan)
    r2 = {name: r2_big[name][:k] for name in compared}
    mae = {name: mae_columns(Y, preds[name][:, :k], rows) for name in compared}
    extra = [m for m in report if m not in compared]
    if extra:
        more = engine.predict(Y, extra)
        for name in extra:
            r2[name] = r2_columns(Y, more[name], rows)
            mae[name] = mae_columns(Y, more[name], rows)
    return GainTest(r2=r2, mae=mae, gain=observed, p=p, null_gains=null, compared=compared, B=B,
                    n_held_out=int(rows.size))


# ---- the leak checks (bar W8) --------------------------------------------------------------------------------

def leaky_minirocket(engine: Engine, Y: np.ndarray, leak: str) -> np.ndarray:
    """Held-out MiniRocket predictions with one thing deliberately fitted on ALL rows: 'biases' or 'scaling'."""
    if leak not in ("biases", "scaling"):
        raise EvaluationError(f"leak must be 'biases' or 'scaling', not {leak!r}")
    prep, groups = engine.prepared, engine.data.groups
    Y = np.asarray(Y, dtype=float)
    pred = np.full(Y.shape, np.nan)
    every = np.arange(len(engine.data.X))
    F_all = prep.features(prep.fit(every)) if leak == "biases" else None
    for train, test, _ in engine.folds:
        if leak == "biases":
            assert F_all is not None
            dec, _ = ridge.decompose(F_all[train], groups[train], F_all[test])
        else:
            # Spreads from every row; centring stays on the training rows, as an unpenalised intercept does, so
            # the spreads are the only thing that leaks.
            F = prep.features(prep.fit(train))
            leaky = ridge.Scaler(mean=F[train].mean(axis=0), scale=ridge.fit_scaler(F).scale)
            dec, _ = ridge.decompose(F[train], groups[train], F[test], scaler=leaky)
        res = ridge.cross_validate(dec, Y[train], engine.config.grid)
        assert res.pred_new is not None
        pred[test] = res.pred_new
    return pred


def fold_fit(X: np.ndarray, y: np.ndarray, groups: np.ndarray, train: np.ndarray, config: Config
             ) -> tuple[mr.MiniRocket, ridge.RidgeModel]:
    """What one fold learns, from its training rows (the leak check perturbs everything else and compares)."""
    prep = mr.Prepared(X, num_features=config.num_features, seed=config.seed)
    transform = prep.fit(train)
    F = prep.features(transform)
    return transform, ridge.fit_model(F[train], y[train], groups[train], config.grid)


__all__ = ["Config", "Data", "Engine", "EvaluationError", "Fold", "GAIN_MODELS", "GainTest", "MODELS", "block_folds",
           "fold_fit", "gain_test", "leaky_minirocket", "mae_columns", "r2_columns", "session_fold",
           "within_block_permutations"]
