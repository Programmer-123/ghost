"""The simple methods, as entries in the lab. Owner: aryan."""

from __future__ import annotations

import numpy as np

from coachyt import measures
from coachyt.lab import ANSWERS, Side, Spare, fit_simple, method, told


def away(train: Side, test: Side) -> tuple[np.ndarray, np.ndarray]:
    """Every measurement as "how far from the usual for this stroke", the usual coming from the training side only."""
    both = np.concatenate([train.table, test.table])
    places = [np.r_[train.place, test.place], np.r_[train.sport, test.sport]]
    z = measures.usual(both, places, np.arange(len(both)) < len(train))
    return z[:len(train)], z[len(train):]


@method("measured", knows=("place", "part", "lines"))
def measured(train: Side, test: Side, spare: Spare, seed: int) -> dict[str, np.ndarray]:
    """Nothing is learned: how far the clip sits in its fault's direction."""
    z = away(train, test)[1]
    lean = np.tanh(np.nan_to_num(measures.average(measures.directed(z, list(test.lines)))) / 2)
    return {"fault": np.c_[1 - lean, 1 + lean] / 2}


def _with_lines(kind: str, clip: bool):
    def f(train: Side, test: Side, spare: Spare, seed: int) -> dict[str, np.ndarray]:
        (za, zb), knows = away(train, test), ("place", "part", "lines")
        cols = [np.c_[told(s, knows), measures.directed(z, list(s.lines))] for s, z in ((train, za), (test, zb))]
        if clip:
            cols = [np.c_[c, s.feats] for c, s in zip(cols, (train, test))]
        return {"fault": fit_simple(kind, cols[0], train.fault, train.w, train.group, cols[1], 2, seed)}
    return f


for _kind in ("linear", "trees"):
    method(f"{_kind}_lines", knows=("place", "part", "lines"))(_with_lines(_kind, False))
    method(f"{_kind}_lines_clip", knows=("place", "part", "lines"))(_with_lines(_kind, True))


@method("trees_clip")
def trees_clip(train: Side, test: Side, spare: Spare, seed: int) -> dict[str, np.ndarray]:
    """The plain measurements into trees, for every question, without being told how the fault shows."""
    a, b = (np.c_[told(s, ("place", "part")), s.feats] for s in (train, test))
    out = {"fault": fit_simple("trees", a, train.fault, train.w, train.group, b, 2, seed)}
    mine = train.take(np.flatnonzero(train.own))
    a, b = (np.c_[told(s, ("place",)), s.feats] for s in (mine, test))
    for q in ("body", "phase"):
        out[q] = fit_simple("trees", a, getattr(mine, q), mine.w, mine.group, b, ANSWERS[q], seed)
    return out
