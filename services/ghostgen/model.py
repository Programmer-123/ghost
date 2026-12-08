"""One player's swing model: fitting it, rebuilding a swing from its contact features, and its record. Owner: aryan.

fit_model() turns a player's prepared swings (body.prepare) into a GhostModel: the factor model over their
weights, with its rank chosen by held-out likelihood, their bone lengths, the contact features of every
training swing measured on its own fitted curve (the evaluation task's ruler), each feature's own range (the
repo's 10th to 90th percentile rule) and the habit gate's contour.

The own range is measured on the SAME ruler a ghost is reported on: each training swing's own frames, put on
the player's bone lengths, measured by the hit table's formulas (own_features). So "the ghost may not leave the
player's own range" holds for the numbers make prints and measure.body reads off the written file.

rebuild() answers the evaluation task: given ONLY a swing's contact features, the most likely whole swing
under the model. It is the edit (edit.py) started from the mean swing.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from coach.hits import OWN_RANGE_MIN_HITS, OWN_RANGE_PCT, percentile
from coach.own_swing import scales
from ghostgen import MOCK, PREDICTED, REPORT_ONLY, SOURCE, body, edit
from ghostgen import factor as fa
from ghostgen import features as ft
from ghostgen.basis import Basis

MIN_SWINGS = 12  # fewer swings than this and no model is fitted


class ModelError(ValueError):
    """A swing model can't be fitted or used as asked."""


@dataclass
class GhostModel:
    basis: Basis
    factor: fa.Factor
    hand: str
    height_m: float | None
    torso_m: float  # the player's median hip-centre to shoulder-centre distance, metres
    bones: dict[tuple[int, int], float]  # the player's bone lengths, metres
    ids: list[str]  # the swings it was fitted on
    feats: np.ndarray  # (swings, len(features.FEATURES)) each training swing's contact features on its fitted curve
    own_range: dict[str, tuple[float, float]]  # on the ghost's ruler: own frames on the player's bones
    scale: dict[str, float]
    contour: float
    gate_level: float = fa.GATE_LEVEL
    rank_table: list[dict[str, Any]] = field(default_factory=list)
    left_out: list[tuple[str, str]] = field(default_factory=list)
    mock: bool = False
    session: str | None = None

    @property
    def label(self) -> str:
        return MOCK if self.mock else PREDICTED

    def to_dict(self) -> dict[str, Any]:
        return {"source": SOURCE, "label": self.label, "report_only": REPORT_ONLY, "session": self.session,
                "basis": self.basis.spec(), "hand": self.hand, "height_m": self.height_m, "torso_m": self.torso_m,
                "rank": self.factor.q, "swings": self.factor.n, "em_iters": self.factor.iters,
                "mu": self.factor.mu.tolist(), "B": self.factor.B.tolist(), "psi": self.factor.psi.tolist(),
                "bones_m": [[int(a), int(b), float(v)] for (a, b), v in self.bones.items()], "ids": list(self.ids),
                "features": list(ft.FEATURES), "feats": [[None if not np.isfinite(v) else float(v) for v in row]
                                                         for row in self.feats],
                "own_range": {k: [float(v[0]), float(v[1])] for k, v in self.own_range.items()},
                "scale": {k: float(v) for k, v in self.scale.items()}, "contour": self.contour,
                "gate_level": self.gate_level, "rank_table": self.rank_table,
                "left_out": [[a, b] for a, b in self.left_out], "mock": self.mock}

    @staticmethod
    def from_dict(d: dict[str, Any]) -> "GhostModel":
        try:
            basis = Basis(int(d["basis"]["k"]), float(d["basis"]["tau_min"]), float(d["basis"]["tau_max"]),
                          float(d["basis"]["width"]))
            mu = np.asarray(d["mu"], dtype=float)
            b = np.asarray(d["B"], dtype=float).reshape(len(mu), -1)
            factor = fa.Factor(mu, b, np.asarray(d["psi"], dtype=float), int(d["swings"]), int(d.get("em_iters", 0)))
            feats = np.array([[np.nan if v is None else float(v) for v in row] for row in d["feats"]], dtype=float)
            return GhostModel(basis, factor, str(d["hand"]), d.get("height_m"), float(d["torso_m"]),
                              {(int(a), int(b_)): float(v) for a, b_, v in d["bones_m"]}, [str(i) for i in d["ids"]],
                              feats.reshape(len(d["ids"]), len(ft.FEATURES)),
                              {k: (float(v[0]), float(v[1])) for k, v in d["own_range"].items()},
                              {k: float(v) for k, v in d["scale"].items()}, float(d["contour"]),
                              float(d.get("gate_level", fa.GATE_LEVEL)), list(d.get("rank_table") or []),
                              [(str(a), str(b_)) for a, b_ in d.get("left_out") or []], bool(d.get("mock")),
                              d.get("session"))
        except (KeyError, TypeError, ValueError) as exc:
            raise ModelError(f"this is not a ghostgen model file ({type(exc).__name__}: {exc}). Fit one again with "
                             "python -m ghostgen.fit") from exc


def swing_features(basis: Basis, w: np.ndarray, torso_m: float, hand: str, height_m: float | None,
                   names: tuple[str, ...] = ft.FEATURES) -> np.ndarray:
    """A swing's contact features on its own fitted curve (NaN for every feature when contact can't be measured)."""
    try:
        return ft.measure(ft.canonical(basis, torso_m, hand, height_m), w, names)
    except ft.FeatureError:
        return np.full(len(names), np.nan)


def own_features(prep: body.Prepared, basis: Basis, torso_m: float, hand: str, height_m: float | None,
                 bones: dict[tuple[int, int], float], names: tuple[str, ...] = ft.FEATURES) -> np.ndarray:
    """A swing's contact features on the ruler a ghost is reported on: its own frames, on the player's bone
    lengths, measured by the hit table's formulas (NaN for every feature when contact can't be measured)."""
    try:
        return ft.measure(ft.Rig(basis, prep.tau, torso_m, hand, height_m, prep.P, prep.w, bones), prep.w, names)
    except ft.FeatureError:
        return np.full(len(names), np.nan)


def ranges(feats: np.ndarray, names: tuple[str, ...] = ft.FEATURES) -> tuple[dict[str, tuple[float, float]],
                                                                             dict[str, float]]:
    """(each feature's own range by the repo's percentile rule, each feature's spread as coach.own_swing has it)."""
    own: dict[str, tuple[float, float]] = {}
    rows = [{n: (float(v) if np.isfinite(v) else None) for n, v in zip(names, row)} for row in feats]
    for i, n in enumerate(names):
        vals = sorted(float(v) for v in feats[:, i] if np.isfinite(v))
        if len(vals) >= OWN_RANGE_MIN_HITS:
            own[n] = (percentile(vals, OWN_RANGE_PCT[0]), percentile(vals, OWN_RANGE_PCT[1]))
    return own, scales(rows, names)


def fit_model(preps: list[body.Prepared], basis: Basis, hand: str = "R", height_m: float | None = None,
              rank: int | None = None, seed: int = 0, mock: bool = False, session: str | None = None,
              left_out: list[tuple[str, str]] | None = None, feats: np.ndarray | None = None,
              groups: np.ndarray | None = None) -> GhostModel:
    """Fit one player's model. rank: None = chosen by held-out likelihood. feats: the swings' contact features,
    when they have been measured already."""
    if len(preps) < MIN_SWINGS:
        raise ModelError(f"only {len(preps)} usable swings: {MIN_SWINGS} or more are needed to fit a swing model")
    x = np.stack([p.w for p in preps])
    table: list[dict[str, Any]] = []
    if rank is None:
        choice = fa.select_rank(x, seed=seed, groups=groups)
        rank, table = choice.rank, choice.table()
    factor = fa.fit(x, int(rank))
    if feats is None:
        feats = np.stack([swing_features(basis, p.w, p.torso_m, hand, height_m) for p in preps])
    torso = float(np.median([p.torso_m for p in preps]))
    bones = body.player_bones([p.P for p in preps], hand)
    on_bones = np.stack([own_features(p, basis, torso, hand, height_m, bones) for p in preps])
    own, _ = ranges(on_bones)
    _, scale = ranges(feats)
    return GhostModel(basis, factor, hand, height_m, torso, bones, [p.id for p in preps], feats, own, scale,
                      fa.contour(factor.q, factor.n), fa.GATE_LEVEL, table, list(left_out or []), mock, session)


def rebuild(factor: fa.Factor, rig: ft.Rig, targets: np.ndarray, names: tuple[str, ...] = ft.BODY_FEATURES,
            w0: np.ndarray | None = None) -> edit.Solution:
    """The most likely swing with these contact features: the edit started from the mean swing (or from w0)."""
    w0 = factor.mu if w0 is None else w0
    return edit.solve(factor, rig, names, np.asarray(targets, dtype=float), w0)
