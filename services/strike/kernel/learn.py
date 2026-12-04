"""Held-out evaluation and the fitted model, by calling the repo's generic code on the kernel's arrays. Owner: aryan.

    evaluate   leave one block out for the average, ridge and the Gaussian process: model/evaluate.py's lobo,
               held_out_predictions and score_table, and its shuffle test (the outcomes shuffled over all strikes,
               the whole fit redone on every shuffle; p is the share of shuffles that score as well)
    shuffle    the shuffle test alone, for one learner (the checks run it hundreds of times)
    learn      the GP per outcome on every usable strike, and each feature's own 10th to 90th percentile range:
               what model/store.py's build makes for the smallest fix (the checks compare the two)

The learners (model/learners.py) and the evaluation functions are imported and called, never copied. The two models
that need sport-specific flight code (physics and grey box) are left out. Predictions are labelled PREDICTED on
MEASURED strikes and MOCK on MOCK ones.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from coach.hits import OWN_RANGE_PCT
from model.evaluate import LEARNED, SHUFFLED, SHUFFLES, Split, held_out_predictions, lobo, score_table, shuffle_test
from model.learners import GP, FittedGP
from strike.kernel.data import StrikeData, as_dataset
from strike.kernel.event import StrikeError, prediction_label

LEARNERS: tuple[str, ...] = ("average", "ridge", "gp")  # model/evaluate.py's generic learners, simplest first


@dataclass
class Evaluation:
    """Leave one block out on one StrikeData: predictions, scores and the shuffle test."""

    label: str  # the strikes' label
    predicted: str  # the predictions' label: PREDICTED on MEASURED strikes, MOCK on MOCK ones
    features: tuple[str, ...]
    outcomes: tuple[str, ...]
    rows: int
    split: Split  # model/evaluate.py's folds: (train rows, test rows, the block held out)
    predictions: dict[str, dict[str, np.ndarray]]  # {model: {"mean"|"low"|"high": (rows, outcomes)}}, NaN if none
    table: dict[str, dict[str, dict[str, Any]]]  # {model: {outcome: MAE, R squared, 80% coverage, ...}}
    shuffle: dict[str, dict[str, dict[str, Any]]]  # {model: {outcome: real MAE, p, shuffled MAEs}}
    report_only: bool = True

    def to_json(self) -> dict[str, Any]:
        """Everything but the prediction arrays, with labels."""
        return {"report_only": True, "label": self.label, "predicted": self.predicted,
                "features": list(self.features), "outcomes": list(self.outcomes), "rows": self.rows,
                "test": self.split.name, "skipped_folds": list(self.split.skipped),
                "folds": [{"held_out": name, "train_rows": int(len(tr)), "test_rows": int(len(te))}
                          for tr, te, name in self.split.folds],
                "table": self.table, "shuffle": self.shuffle}


def evaluate(data: StrikeData, models: Sequence[str] = LEARNERS, shuffles: int = SHUFFLES,
             seed: int = 0) -> Evaluation:
    """Leave one block out for these learners, scored on held-out strikes only, and the shuffle test for ridge
    and the GP (shuffles=0 skips it). The same calls, in the same order, as model/evaluate.py's evaluate."""
    unknown = [m for m in models if m not in LEARNERS]
    if unknown:
        raise StrikeError(f"the kernel has no learner {unknown}; its learners are {', '.join(LEARNERS)}")
    ds = as_dataset(data)
    split = lobo(ds)
    preds = held_out_predictions(ds, split, tuple(models))
    shuffle = {m: shuffle_test(ds, split, m, shuffles, seed) for m in SHUFFLED if m in models} if shuffles else {}
    return Evaluation(label=data.label, predicted=prediction_label(data.label), features=data.features,
                      outcomes=data.outcomes, rows=data.n, split=split, predictions=preds,
                      table=score_table(ds, preds), shuffle=shuffle)


def shuffle(data: StrikeData, model: str = LEARNED, shuffles: int = SHUFFLES,
            seed: int = 0) -> dict[str, dict[str, Any]]:
    """The shuffle test alone, for one learner, on leave one block out: {outcome: real MAE, p, ...}."""
    if model not in LEARNERS:
        raise StrikeError(f"the kernel has no learner {model!r}; its learners are {', '.join(LEARNERS)}")
    ds = as_dataset(data)
    return shuffle_test(ds, lobo(ds), model, shuffles, seed)


@dataclass
class Learned:
    """The model the smallest fix uses: a GP per outcome and the player's own range of each feature."""

    features: tuple[str, ...]
    outcomes: tuple[str, ...]
    gps: dict[str, FittedGP]
    own_ranges: dict[str, tuple[float, float]]  # feature -> (10th, 90th percentile) over the training strikes
    label: str  # the training strikes' label
    rows: int


def learn(data: StrikeData) -> Learned:
    """The GP fitted on every usable strike, one per outcome, and the own ranges (model/store.py's build)."""
    gp = GP()
    lo, hi = OWN_RANGE_PCT
    return Learned(features=data.features, outcomes=data.outcomes,
                   gps={c: gp.fit(data.X, data.Y[:, j]) for j, c in enumerate(data.outcomes)},
                   own_ranges={f: (float(np.percentile(data.X[:, j], lo)), float(np.percentile(data.X[:, j], hi)))
                               for j, f in enumerate(data.features)},
                   label=data.label, rows=data.n)


__all__ = ["LEARNED", "LEARNERS", "Evaluation", "Learned", "evaluate", "learn", "shuffle"]
