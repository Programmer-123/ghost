"""How the models are tested. Owner: aryan.

    leave one block out   each block is held out once (ten blocks on the data day, ten folds); every
                          model trains on the other blocks and predicts the held-out one
    one session on another   train on one session, test on another (claim C4: Saturday, then Sunday);
                          the hook for tomorrow, the same code with one fold
    scores                mean absolute error and R squared for each outcome and model, on held-out rows only,
                          and how often the 80% range holds the truth (coverage)
    shuffle test          the outcomes shuffled over all rows used, 1,000 times, the whole procedure refitted
                          each time (ridge and the GP): the share of shuffles that score as well as the real
                          outcomes is the p value
    ablation              camera features only, watch features only, both (claim C3)
    re-centre             optional, one session on another only: shift each prediction by the mean error on the
                          test day's first 10 hits, scored on the rest. A separate row, never mixed in.

Nothing is chosen on the rows a fold holds out: the feature list is fixed in data.py, the GP is the learned
model in advance (LEARNED), and its two settings, like ridge's penalty, are picked inside each fold from its
training rows alone. The rows each test held out are kept (not JSON), so store.py can check that none of them
trained the stored model.

R squared here is 1 - (squared error) / (spread of the held-out outcomes about their own mean). A model that
predicts the training average scores at or below 0 on held-out blocks, because a block's own mean is not in
its training rows.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from model.data import FEATURE_SETS, Dataset, ModelDataError
from model.learners import GP, AssumedPhysics, Average, GreyBox, Ridge

MODEL_ORDER = ("average", "physics", "ridge", "gp", "grey box")
SHUFFLED = ("ridge", "gp")  # refitted on every shuffle
SHUFFLES = 1000
MIN_TRAIN_ROWS = 5
RECENTRE_HITS = 10
LEARNED = "gp"  # the model the smallest fix and the agent use (learners.py says why)


@dataclass
class Split:
    name: str  # "leave one block out" or "train on A, test on B"
    folds: list[tuple[np.ndarray, np.ndarray, str]]  # (train rows, test rows, what is held out)
    skipped: list[str] = field(default_factory=list)


def lobo(ds: Dataset) -> Split:
    """Leave one block out: one fold per block, in the order the blocks were played."""
    order = list(dict.fromkeys(ds.groups.tolist()))
    folds, skipped = [], []
    for g in order:
        test = np.flatnonzero(ds.groups == g)
        train = np.flatnonzero(ds.groups != g)
        if len(train) < MIN_TRAIN_ROWS:
            skipped.append(f"{g}: only {len(train)} training rows")
            continue
        folds.append((train, test, g))
    if not folds:
        raise ModelDataError("leave one block out needs at least two blocks with enough rows; "
                             f"blocks: {dict(zip(*np.unique(ds.groups, return_counts=True)))}")
    return Split("leave one block out", folds, skipped)


def combine(train: Dataset, test: Dataset) -> tuple[Dataset, Split]:
    """One dataset holding both, and the one-fold split that trains on the first and tests on the second.

    When one side left a feature out on purpose (model/data.py: hand speed in a 4K60 session) both use the features
    every row has, and counts["left_out"] says which; any other difference in features is refused."""
    left = {**train.counts.get("left_out", {}), **test.counts.get("left_out", {})}
    if train.features != test.features and set(train.features) ^ set(test.features) <= set(left):
        shared = tuple(f for f in train.features if f in test.features)
        train, test = train.with_features(shared), test.with_features(shared)
    if train.features != test.features or train.outcomes != test.outcomes:
        raise ModelDataError("the two sessions must use the same features and outcomes")
    both = replace(train, rows=train.rows + test.rows, X=np.vstack([train.X, test.X]), Y=np.vstack([train.Y, test.Y]),
                   groups=np.concatenate([np.array([f"train/{g}" for g in train.groups]),
                                          np.array([f"test/{g}" for g in test.groups])]),
                   sessions=train.sessions + test.sessions,
                   label=train.label if train.label == test.label else f"{train.label} + {test.label}",
                   counts={"train": train.counts, "test": test.counts, **({"left_out": left} if left else {})},
                   tables={**train.tables, **test.tables})
    n = train.n
    name = f"train on {', '.join(train.sessions)}, test on {', '.join(test.sessions)}"
    return both, Split(name, [(np.arange(n), np.arange(n, both.n), ", ".join(test.sessions))])


def _geometry_of(ds: Dataset):
    first = next(iter(ds.tables.values())).geometry if ds.tables else None

    def geo(row: dict[str, Any]) -> Any:
        t = ds.tables.get(str(row.get("session")))
        return t.geometry if t is not None else first
    return geo


def held_out_predictions(ds: Dataset, split: Split, models: tuple[str, ...] = MODEL_ORDER,
                         sessions_dir: Any = None) -> dict[str, dict[str, np.ndarray]]:
    """{model: {"mean"|"low"|"high": (n, outcomes)}}, NaN on rows a model did not predict (rows in no test
    fold, a hit with no skeleton for physics, a launch the flight can't carry for grey box)."""
    n, k = ds.Y.shape
    out = {m: {p: np.full((n, k), np.nan) for p in ("mean", "low", "high")} for m in models}
    geo = _geometry_of(ds)
    learners = {"average": Average(), "ridge": Ridge(), "gp": GP()}
    for train, test, _ in split.folds:
        for m in models:
            if m in learners:
                for j in range(k):
                    fit = learners[m].fit(ds.X[train], ds.Y[train, j])
                    mean, lo, hi = fit.predict(ds.X[test])
                    out[m]["mean"][test, j], out[m]["low"][test, j], out[m]["high"][test, j] = mean, lo, hi
            elif m == "grey box":
                gb = GreyBox().fit(ds.X[train], [ds.rows[i] for i in train])
                if gb is None:
                    continue
                pred = gb.predict(ds.X[test], [ds.rows[i] for i in test], geo)
                for j, c in enumerate(ds.outcomes):
                    if c in pred:
                        out[m]["mean"][test, j], out[m]["low"][test, j], out[m]["high"][test, j] = pred[c]
    if "physics" in models and sessions_dir is not None:
        phys = AssumedPhysics(sessions_dir)
        tested = np.unique(np.concatenate([t for _, t, _ in split.folds]))
        for i in tested:
            p = phys.predict_row(ds.rows[i], geo(ds.rows[i]))
            if p is not None:
                out["physics"]["mean"][i] = [p.get(c, np.nan) for c in ds.outcomes]
    return out


def scores(y: np.ndarray, mean: np.ndarray, low: np.ndarray | None = None,
           high: np.ndarray | None = None) -> dict[str, Any]:
    """Mean absolute error, R squared and 80% coverage over the rows that have a prediction."""
    ok = np.isfinite(mean) & np.isfinite(y)
    n = int(ok.sum())
    if n == 0:
        return {"n": 0, "mae": None, "r2": None, "coverage": None}
    err = y[ok] - mean[ok]
    tot = float(((y[ok] - y[ok].mean()) ** 2).sum())
    out = {"n": n, "mae": float(np.abs(err).mean()),
           "r2": None if tot <= 0 else float(1.0 - (err ** 2).sum() / tot), "coverage": None}
    if low is not None and high is not None:
        rng = ok & np.isfinite(low) & np.isfinite(high)
        if rng.any():
            out["coverage"] = float(((y[rng] >= low[rng]) & (y[rng] <= high[rng])).mean())
            out["coverage_n"] = int(rng.sum())
    return out


def score_table(ds: Dataset, preds: dict[str, dict[str, np.ndarray]]) -> dict[str, dict[str, dict[str, Any]]]:
    """{model: {outcome: scores}}, each with the average's MAE on the same rows and whether the model beats it."""
    table: dict[str, dict[str, dict[str, Any]]] = {}
    avg = preds.get("average")
    for m, p in preds.items():
        table[m] = {}
        for j, c in enumerate(ds.outcomes):
            s = scores(ds.Y[:, j], p["mean"][:, j], p["low"][:, j], p["high"][:, j])
            if avg is not None and s["n"]:
                rows = np.isfinite(p["mean"][:, j])
                base = scores(ds.Y[rows, j], avg["mean"][rows, j])
                s["average_mae_same_rows"] = base["mae"]
                s["beats_average"] = None if m == "average" or base["mae"] is None else bool(s["mae"] < base["mae"])
            table[m][c] = s
    return table


def shuffle_test(ds: Dataset, split: Split, model: str, shuffles: int = SHUFFLES,
                 seed: int = 0) -> dict[str, dict[str, Any]]:
    """{outcome: {real_mae, p, shuffled MAE median and 5th percentile}} for ridge or the GP, the whole fit
    (penalty or kernel settings included) redone on every shuffle."""
    learner = {"ridge": Ridge(), "gp": GP(), "average": Average()}[model]
    rng = np.random.default_rng(seed)
    n, k = ds.Y.shape
    perms = np.array([rng.permutation(n) for _ in range(shuffles)])  # (shuffles, n)
    tested = np.zeros(n, dtype=bool)
    for _, test, _ in split.folds:
        tested[test] = True
    out = {}
    for j, c in enumerate(ds.outcomes):
        y = ds.Y[:, j]
        real = np.full(n, np.nan)
        fake = np.full((n, shuffles), np.nan)
        Yp = y[perms].T  # (n, shuffles)
        for train, test, _ in split.folds:
            both = np.column_stack([y[train], Yp[train]])
            pred = learner.predict_batch(ds.X[train], both, ds.X[test])
            real[test] = pred[:, 0]
            fake[test] = pred[:, 1:]
        real_mae = float(np.abs(y[tested] - real[tested]).mean())
        fake_mae = np.abs(Yp[tested] - fake[tested]).mean(axis=0)
        out[c] = {"real_mae": real_mae, "p": float((1 + (fake_mae <= real_mae).sum()) / (shuffles + 1)),
                  "shuffled_mae_median": float(np.median(fake_mae)),
                  "shuffled_mae_p05": float(np.percentile(fake_mae, 5)), "shuffles": shuffles}
    return out


def ablation(ds: Dataset, split: Split, models: tuple[str, ...] = ("average", "ridge", "gp")) -> dict[str, Any]:
    """{feature set: {"features": [...], model: {outcome: scores}}} for camera only, watch only and both.
    A set with none of its features in the data is left out with the reason."""
    out: dict[str, Any] = {}
    for name, feats in FEATURE_SETS.items():
        have = tuple(f for f in feats if f in ds.features)
        if not have:
            out[name] = {"features": [], "why": "none of these features are in the data"}
            continue
        sub = ds.with_features(have)
        preds = held_out_predictions(sub, split, models)
        out[name] = {"features": list(have), **score_table(sub, preds)}
    return out


def recentre(ds: Dataset, split: Split, preds: dict[str, dict[str, np.ndarray]], model: str = LEARNED,
             hits: int = RECENTRE_HITS) -> dict[str, Any] | None:
    """One session on another only: the model shifted by its mean error on the test day's first `hits` hits,
    scored on the hits after them, beside the same model unshifted on the same hits. None for other splits."""
    if len(split.folds) != 1:
        return None
    test = split.folds[0][1]
    if len(test) <= hits:
        return {"why": f"the test session has {len(test)} usable hits, not more than {hits}"}
    first, rest = test[:hits], test[hits:]
    out: dict[str, Any] = {"model": model, "first_hits": hits, "scored_hits": int(len(rest))}
    for j, c in enumerate(ds.outcomes):
        m = preds[model]["mean"][:, j]
        shift = float(np.nanmean(ds.Y[first, j] - m[first]))
        out[c] = {"shift": shift, "recentred": scores(ds.Y[rest, j], m[rest] + shift),
                  "plain": scores(ds.Y[rest, j], m[rest])}
    return out


def evaluate(ds: Dataset, split: Split, *, shuffles: int = SHUFFLES, sessions_dir: Any = None,
             models: tuple[str, ...] = MODEL_ORDER, do_ablation: bool = True, seed: int = 0) -> dict[str, Any]:
    """Everything the report shows for one split."""
    preds = held_out_predictions(ds, split, models, sessions_dir)
    out: dict[str, Any] = {
        "test": split.name, "label": ds.label, "sessions": list(ds.sessions), "features": list(ds.features),
        "outcomes": list(ds.outcomes), "rows": ds.n, "counts": ds.counts,
        "folds": [{"held_out": name, "train_rows": int(len(tr)), "test_rows": int(len(te))} for tr, te, name in split.folds],
        "skipped_folds": split.skipped, "table": score_table(ds, preds),
    }
    if shuffles:
        out["shuffle"] = {m: shuffle_test(ds, split, m, shuffles, seed) for m in SHUFFLED if m in models}
    if do_ablation:
        out["ablation"] = ablation(ds, split)
    out["recentre"] = recentre(ds, split, preds) if LEARNED in models else None
    out["_preds"] = preds  # arrays for the plots; not JSON
    out["_y"] = ds.Y
    tested = sorted({int(i) for _, test, _ in split.folds for i in test})
    out["_held_out_rows"] = [ds.rows[i] for i in tested]  # the rows scored; store.py checks none trained its model
    return out


__all__ = ["LEARNED", "MODEL_ORDER", "SHUFFLES", "Split", "ablation", "combine", "evaluate", "held_out_predictions",
           "lobo", "recentre", "score_table", "scores", "shuffle_test"]
