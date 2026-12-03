"""The stored model, its held-out result, and the run-time decision "learned or RULES". Owner: aryan.

scripts/model_report.py fits the GP (learners.py) on the training rows, one per outcome, and saves it with
the held-out result that tested it to data/processed/models/<player>.json (git-ignored). The file is plain
JSON (no pickle): the training features, the outcomes and the GP's settings, so loading it runs no code.

The decision is made at run time, from the held-out numbers in the file, every time the coach asks
(decide). It is never written down as a yes or no, and never hard-coded. The learned fix finder replaces
"RULES, not learned" only when, on held-out rows (the held-out day when there is one, else held-out
blocks), the GP beats predict-the-average on both wall outcomes, the two numbers the miss distance is made
of, and the 1,000-shuffle test puts each real score below 5% of the shuffled ones. Measured gains only:
beating the average by luck is not enough.
"""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from coach.hits import OWN_RANGE_PCT, REPO_ROOT
from model.data import Dataset
from model.evaluate import LEARNED
from model.learners import GP, FittedGP

MODELS_DIR = REPO_ROOT / "data" / "processed" / "models"
FORMAT = 1
FIX_OUTCOMES = ("wall_y_m", "wall_x_m")  # the miss distance on the front wall is made of these two
ALPHA = 0.05  # the shuffle test's bar


class ModelStoreError(ValueError):
    """The stored model can't be read or doesn't match what is asked of it."""


@dataclass
class StoredModel:
    player: str
    sessions: tuple[str, ...]
    label: str  # MEASURED for real clean drives; MOCK or DRY RUN never drive the coach
    built: str
    features: tuple[str, ...]
    outcomes: tuple[str, ...]
    gps: dict[str, FittedGP]
    own_ranges: dict[str, tuple[float, float]]  # feature -> (10th, 90th percentile) over the training rows
    held_out: dict[str, Any]  # the test that tested this model: see held_out_summary
    rows: int
    medians: dict[str, float] = field(default_factory=dict)

    def to_json(self) -> dict[str, Any]:
        return {"format": FORMAT, "player": self.player, "sessions": list(self.sessions), "label": self.label,
                "built": self.built, "features": list(self.features), "outcomes": list(self.outcomes),
                "model": LEARNED, "gps": {k: g.to_json() for k, g in self.gps.items()},
                "own_ranges": {k: list(v) for k, v in self.own_ranges.items()}, "held_out": self.held_out,
                "rows": self.rows, "medians": self.medians}

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> "StoredModel":
        if d.get("format") != FORMAT:
            raise ModelStoreError(f"stored model format {d.get('format')!r} is not {FORMAT}; run the model report again")
        return cls(player=str(d["player"]), sessions=tuple(d["sessions"]), label=str(d["label"]), built=str(d["built"]),
                   features=tuple(d["features"]), outcomes=tuple(d["outcomes"]),
                   gps={k: FittedGP.from_json(v) for k, v in d["gps"].items()},
                   own_ranges={k: (float(v[0]), float(v[1])) for k, v in d["own_ranges"].items()},
                   held_out=dict(d["held_out"]), rows=int(d["rows"]),
                   medians={k: float(v) for k, v in d.get("medians", {}).items()})


def held_out_summary(evaluation: dict[str, Any]) -> dict[str, Any]:
    """What decide() reads: the test's name and, per outcome, the GP's and the average's held-out MAE, the
    GP's R squared and coverage, and its shuffle-test p value."""
    table, shuffle = evaluation["table"], (evaluation.get("shuffle") or {}).get(LEARNED, {})
    out: dict[str, Any] = {"test": evaluation["test"], "label": evaluation["label"], "rows": evaluation["rows"],
                           "outcomes": {}}
    for c in evaluation["outcomes"]:
        s, a = table[LEARNED][c], table["average"][c]
        out["outcomes"][c] = {"mae": s["mae"], "average_mae": a["mae"], "r2": s["r2"], "coverage": s["coverage"],
                              "n": s["n"], "p": (shuffle.get(c) or {}).get("p"),
                              "shuffles": (shuffle.get(c) or {}).get("shuffles")}
    return out


def decide(held_out: dict[str, Any] | None) -> tuple[bool, str]:
    """(learned?, why) from a stored held-out result. Learned only when the GP beats the average on both wall
    outcomes on held-out rows and each beats the shuffles (p below ALPHA)."""
    if not held_out or not held_out.get("outcomes"):
        return False, "no held-out result stored"
    test = held_out.get("test", "held-out rows")
    for c in FIX_OUTCOMES:
        o = held_out["outcomes"].get(c)
        if o is None or o.get("mae") is None or o.get("average_mae") is None:
            return False, f"no held-out score for {c} ({test})"
        if not o["mae"] < o["average_mae"]:
            return False, (f"does not beat predict-the-average on {c} ({test}): held-out MAE {o['mae']:.3f} against "
                           f"{o['average_mae']:.3f}")
        if o.get("p") is None or not o["p"] < ALPHA:
            return False, f"the shuffle test does not back {c} ({test}): p {o.get('p')}"
    return True, f"beats predict-the-average on wall height and wall sideways ({test}), each with shuffle p < {ALPHA}"


def build(ds: Dataset, evaluation: dict[str, Any], player: str, clock=None) -> StoredModel:
    """The GP fitted on every row of ds (the training rows of the test in `evaluation`), with that test's result."""
    gp = GP()
    gps = {c: gp.fit(ds.X, ds.y(c)) for c in ds.outcomes}
    lo, hi = OWN_RANGE_PCT
    own = {f: (float(np.percentile(ds.X[:, j], lo)), float(np.percentile(ds.X[:, j], hi)))
           for j, f in enumerate(ds.features)}
    med = {f: float(np.median(ds.X[:, j])) for j, f in enumerate(ds.features)}
    now = (clock or (lambda: datetime.now(timezone.utc)))()
    return StoredModel(player=player, sessions=tuple(ds.sessions), label=ds.label,
                       built=now.isoformat(timespec="seconds"), features=ds.features, outcomes=ds.outcomes, gps=gps,
                       own_ranges=own, held_out=held_out_summary(evaluation), rows=ds.n, medians=med)


def path_for(player: str, models_dir: Path | None = None) -> Path:
    if not player or any(c in player for c in "/\\.") or player != player.strip():
        raise ModelStoreError(f"player id {player!r} can't be a file name")
    return (MODELS_DIR if models_dir is None else Path(models_dir)) / f"{player}.json"


def save(model: StoredModel, models_dir: Path | None = None) -> Path:
    path = path_for(model.player, models_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(model.to_json(), f)
    os.replace(tmp, path)
    return path


def load(player: str, models_dir: Path | None = None) -> StoredModel | None:
    """The player's stored model, or None when there is none."""
    path = path_for(player, models_dir)
    if not path.is_file():
        return None
    try:
        return StoredModel.from_json(json.loads(path.read_text(encoding="utf-8")))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise ModelStoreError(f"{path} can't be read: {exc}") from exc


__all__ = ["ALPHA", "FIX_OUTCOMES", "MODELS_DIR", "ModelStoreError", "StoredModel", "build", "decide",
           "held_out_summary", "load", "path_for", "save"]
