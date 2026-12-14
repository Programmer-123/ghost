"""Small MOCK models and streams the tests share, made once per test run (nothing global is patched). Owner: aryan."""

from __future__ import annotations

import json
from dataclasses import replace
from functools import lru_cache
from typing import Any

import numpy as np

from wristlive import finder, modelfile, worlds
from wristnet.predictor import WristModel

SMALL = replace(worlds.MAIN, hits_per_block=4, practice=4, walks=4, pickups=4)


@lru_cache(maxsize=None)
def small_stream(seed: int = 4100, soft: bool = False) -> worlds.Stream:
    return worlds.simulate_stream(seed, replace(worlds.SOFT, hits_per_block=4, practice=4, walks=4, pickups=4)
                                  if soft else SMALL)


@lru_cache(maxsize=None)
def small_model(num_features: int = 336) -> tuple[WristModel, str]:
    """(a wristnet model fitted on a small MOCK stream's camera-timed windows, its exported JSON text)."""
    s = small_stream(4100)
    X = np.stack([s.window(e, e.t_s).data for e in s.hits])
    y = worlds.planted_wall(s, 0.25, np.random.default_rng(1))
    m = WristModel.fit(X, y, s.groups, num_features=num_features)
    return m, json.dumps(modelfile.export(m, finder.rule(), label="MOCK"))


def doc(num_features: int = 336) -> dict[str, Any]:
    return json.loads(small_model(num_features)[1])


@lru_cache(maxsize=None)
def held_out_windows() -> np.ndarray:
    """(n, 6, 71) float64 camera-timed windows from another small stream."""
    s = small_stream(4101)
    return np.stack([s.window(e, e.t_s).data for e in s.hits])
