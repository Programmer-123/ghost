"""Methods that read the second menu of measurements at the moments of the stroke. Owner: aryan."""

from __future__ import annotations

import numpy as np

from coachyt import measures, signals
from coachyt.lab import Side, Spare, fit_simple, method, told

KNOWS = ("place", "part", "lines2")


def away(train: Side, test: Side) -> tuple[np.ndarray, np.ndarray]:
    """Every reading as "how far from the usual for this stroke". The usual comes from the training side only."""
    both = np.concatenate([train.read, test.read])
    places = [np.r_[train.place, test.place], np.r_[train.sport, test.sport]]
    z = measures.usual(both, places, np.arange(len(both)) < len(train))
    return z[:len(train)], z[len(train):]


@method("read2", knows=KNOWS)
def read2(train: Side, test: Side, spare: Spare, seed: int) -> dict[str, np.ndarray]:
    """Nothing is learned: how far the clip sits towards its fault, over all the ways of reading it."""
    d = signals.directed(away(train, test)[1], list(test.lines2))[:, :-1]
    ok = np.isfinite(d)
    lean = np.tanh(np.where(ok, d, 0).sum(1) / np.maximum(ok.sum(1), 1) / 2)
    return {"fault": np.c_[1 - lean, 1 + lean] / 2}


@method("read2_named", knows=KNOWS)
def read2_named(train: Side, test: Side, spare: Spare, seed: int) -> dict[str, np.ndarray]:
    """Nothing is learned: only the measurement and the moment the line names."""
    lean = np.tanh(np.nan_to_num(signals.directed(away(train, test)[1], list(test.lines2))[:, 0]) / 2)
    return {"fault": np.c_[1 - lean, 1 + lean] / 2}


@method("both_menus", knows=("place", "part", "lines", "lines2"))
def both_menus(train: Side, test: Side, spare: Spare, seed: int) -> dict[str, np.ndarray]:
    """Nothing is learned: the first and the second menu, averaged where both can say something."""
    z1 = np.concatenate([train.table, test.table])
    places = [np.r_[train.place, test.place], np.r_[train.sport, test.sport]]
    z1 = measures.usual(z1, places, np.arange(len(z1)) < len(train))[len(train):]
    d = np.c_[measures.average(measures.directed(z1, list(test.lines))),
              np.nanmean(np.c_[signals.directed(away(train, test)[1], list(test.lines2))[:, :-1],
                               np.zeros(len(test))], 1)]
    ok = np.isfinite(d)
    lean = np.tanh(np.where(ok, d, 0).sum(1) / np.maximum(ok.sum(1), 1) / 2)
    return {"fault": np.c_[1 - lean, 1 + lean] / 2}


def _learned(kind: str):
    def f(train: Side, test: Side, spare: Spare, seed: int) -> dict[str, np.ndarray]:
        za, zb = away(train, test)
        a, b = (np.c_[told(s, KNOWS), signals.directed(z, list(s.lines2))] for s, z in ((train, za), (test, zb)))
        return {"fault": fit_simple(kind, a, train.fault, train.w, train.group, b, 2, seed)}
    return f


for _kind in ("linear", "trees"):
    method(f"{_kind}_read2", knows=KNOWS)(_learned(_kind))
