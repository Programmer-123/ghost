"""MOCK sessions and confound grids from the racket sound model, measured through the repo's own sound analysis.
Owner: aryan.

A session is blocks of hits. Each hit is rendered as its own clip (synth.render), the repo's acoustic.onsets and
acoustic.events find the racket sound and pair it with its wall sound, and features.py measures the window at
that paired racket onset. A hit whose racket sound was not found and paired is dropped and counted. Every number
here is MOCK.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from soundprint import features as feat
from soundprint import synth
from soundprint.core import MOCK, SoundprintError


@dataclass
class Session:
    world: str
    seed: int
    X: np.ndarray  # features with the distance normalisation
    L: np.ndarray  # loudness referred to 5 m
    X_raw: np.ndarray  # features without the distance normalisation (geometry=False), to show what it buys
    L_raw: np.ndarray
    y: np.ndarray  # labelled distance from the sweet spot, m
    groups: np.ndarray
    n_total: int
    dropped: list[str] = field(default_factory=list)
    label: str = MOCK

    @property
    def n_used(self) -> int:
        return len(self.y)


def measure(world: synth.World, spec: synth.HitSpec, speed_mps: float | None = None,
            distance_m: float | None = None) -> tuple[np.ndarray, float, np.ndarray, float]:
    """(features, loudness, raw features, raw loudness) of one simulated hit, heard as asked."""
    audio = synth.render(world, spec, speed_mps=speed_mps, distance_m=distance_m)
    w, _ = synth.paired_racket_window(audio)
    path = synth.stated_path(world, spec, distance_m)
    x, loud = feat.features(w, path)
    xr, lr = feat.features(w, path, geometry=False)
    return x, loud, xr, lr


def session(world: synth.World, seed: int, blocks: int = 16, per_block: int = 40) -> Session:
    X, L, XR, LR, y, g, dropped = [], [], [], [], [], [], []
    for b in range(blocks):
        block = synth.draw_block(world, seed, b)
        for k in range(per_block):
            spec = synth.draw_hit(world, seed, block, k)
            try:
                x, loud, xr, lr = measure(world, spec)
            except SoundprintError as exc:
                dropped.append(f"block {b} hit {k}: {exc}")
                continue
            X.append(x), L.append(loud), XR.append(xr), LR.append(lr), y.append(spec.label_distance_m), g.append(b)
    return Session(world=world.name, seed=seed, X=np.array(X), L=np.array(L), X_raw=np.array(XR), L_raw=np.array(LR),
                   y=np.array(y), groups=np.array(g), n_total=blocks * per_block, dropped=dropped)


@dataclass
class Grid:
    """Predicted distance for fixed contacts heard at several speeds or phone distances (common random numbers)."""

    kind: str
    values: tuple[float, ...]
    moves: np.ndarray  # per contact: largest minus smallest predicted distance over the grid, m
    moves_raw: np.ndarray  # the same without the normalisation the check is about
    n_contacts: int
    dropped: int


def confound_grid(world: synth.World, seed: int, kind: str, values: tuple[float, ...], contacts: int,
                  model, model_raw) -> Grid:
    """S3 (kind "speed": ball speed over its range) or S4 (kind "distance": the phone moved). Each contact keeps
    every random number; only the speed or the distance changes. The phone's distance is stated exactly."""
    if kind not in ("speed", "distance"):
        raise SoundprintError(f"unknown grid {kind!r}")
    block = synth.draw_block(world, seed, 0)
    moves, moves_raw, dropped = [], [], 0
    for k in range(contacts):
        spec = synth.draw_hit(world, seed, block, k)
        preds, preds_raw = [], []
        try:
            for v in values:
                x, loud, xr, lr = (measure(world, spec, speed_mps=v) if kind == "speed"
                                   else measure(world, spec, distance_m=v))
                preds.append(float(model.predict(x, loud)[0]))
                preds_raw.append(float(model_raw.predict(xr if kind == "distance" else x,
                                                         lr if kind == "distance" else loud)[0]))
        except SoundprintError:
            dropped += 1
            continue
        moves.append(max(preds) - min(preds))
        moves_raw.append(max(preds_raw) - min(preds_raw))
    return Grid(kind=kind, values=tuple(values), moves=np.array(moves), moves_raw=np.array(moves_raw),
                n_contacts=contacts, dropped=dropped)


__all__ = ["Grid", "Session", "confound_grid", "measure", "session"]
