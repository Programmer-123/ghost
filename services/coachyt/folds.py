"""Splits that keep every channel on one side, and the scored rows. Owner: aryan."""

from __future__ import annotations

import collections
import hashlib

import numpy as np

SINGLE = ("coach_demo", "student", "pro_player")
PLAYING = ("student", "pro_player")
CONFIDENCE = {"high": 1.0, "medium": 0.8, "low": 0.5}


def _h(text: str) -> str:
    return hashlib.sha1(text.encode()).hexdigest()


def assign(groups: list[str], heavy: list[bool], k: int = 5) -> np.ndarray:
    """Fold number of every row. Whole groups only; the biggest groups are placed first, each in the lightest fold.

    `heavy` marks the scarce rows (faults). They count five times, so every fold gets a fair share of them.
    """
    size: dict[str, float] = collections.defaultdict(float)
    for g, h in zip(groups, heavy):
        size[g] += 5.0 if h else 1.0
    load, home = [0.0] * k, {}
    for g in sorted(size, key=lambda g: (-size[g], _h(g))):
        home[g] = min(range(k), key=lambda i: (load[i], i))
        load[home[g]] += size[g]
    return np.array([home[g] for g in groups], int)


def held_back(groups: list[str], train: np.ndarray, share: float = 0.15, salt: str = "0") -> np.ndarray:
    """Rows of the training side whose whole channel is held back to choose settings, about `share` of the rows."""
    count = collections.Counter(g for g, t in zip(groups, train) if t)
    want, got, chosen = share * sum(count.values()), 0, set()
    order = sorted(count, key=lambda g: _h(salt + g))
    for g in [g for g in order if count[g] <= want / 2] or order[:1]:  # one huge channel must not fill the set
        if got >= want:
            break
        chosen.add(g)
        got += count[g]
    return np.array([bool(t) and g in chosen for g, t in zip(groups, train)])


def row_weights(rows: list[dict]) -> np.ndarray:
    """Training weight: how sure the checking model was, less for crowded clips and for looks that disagree."""
    w = [CONFIDENCE.get(r["confidence"], 0.5) * (1.0 if r["on_screen"] in SINGLE else 0.5)
         * (0.5 if r.get("agreed") is False else 1.0) for r in rows]
    return np.array(w, np.float32)
