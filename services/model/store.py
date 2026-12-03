"""The stored model, its held-out result, and the run-time decision "learned or RULES". Owner: aryan.

scripts/model_report.py fits the GP (learners.py) on the training rows, one per outcome, and saves it with
the held-out result that tested it to data/processed/models/<player>.json (git-ignored). The file is plain
JSON (no pickle): the training features, the outcomes and the GP's settings, so loading it runs no code.

The decision is made at run time, from the held-out numbers in the file, every time the coach asks
(decide). It is never written down as a yes or no, and never hard-coded. The gate, fixed on 3 Dec 2026
before any counted data (docs/showcase/TRIAL_RULES.md):

- It reads only unseen real swings: held-out rows labelled MEASURED (real clean drives, not MOCK, not a
  dry run) and none of them among the rows the stored model was fitted on. Leave one block out refits the
  stored model on every block it held out, so it never opens the gate; the held-out day does (train on one
  session, test on another, model_report.py --test).
- Wall height and wall sideways are tested separately. Each passes only when the GP's held-out MAE is
  below predict-the-average's and the 1,000-shuffle test puts it below ALPHA (0.025, the 5% bar shared
  between the two outcomes).
- Both must pass for the learned fix finder, because the miss distance on the front wall is made of both.
  Otherwise the coach stays "RULES, not learned". Each outcome's verdict is reported on its own (verdicts).

Ball speed never opens the gate. Measured gains only: beating the average by luck is not enough.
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
ALPHA = 0.025  # each wall outcome's shuffle-test bar: the 5% bar shared between the two (fixed 3 Dec 2026)
REAL = "MEASURED"  # the only held-out label the gate reads: real clean drives
OUTCOME_WORDS = {"wall_y_m": "wall height", "wall_x_m": "wall sideways"}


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


def row_key(row: dict[str, Any]) -> tuple[str, str]:
    """A hit's identity across sessions: (session, hit_id)."""
    return str(row.get("session")), str(row.get("hit_id"))


def held_out_summary(evaluation: dict[str, Any], training: Dataset | None = None) -> dict[str, Any]:
    """What decide() reads: the test's name and label and, per outcome, the GP's and the average's held-out
    MAE, the GP's R squared and coverage, and its shuffle-test p value. Given the stored model's training
    rows, it also counts how many held-out rows are among them (seen_in_training; the gate needs 0)."""
    table, shuffle = evaluation["table"], (evaluation.get("shuffle") or {}).get(LEARNED, {})
    out: dict[str, Any] = {"test": evaluation["test"], "label": evaluation["label"], "rows": evaluation["rows"],
                           "outcomes": {}}
    for c in evaluation["outcomes"]:
        s, a = table[LEARNED][c], table["average"][c]
        out["outcomes"][c] = {"mae": s["mae"], "average_mae": a["mae"], "r2": s["r2"], "coverage": s["coverage"],
                              "n": s["n"], "p": (shuffle.get(c) or {}).get("p"),
                              "shuffles": (shuffle.get(c) or {}).get("shuffles")}
    held = evaluation.get("_held_out_rows")
    if training is not None and held is not None:
        trained = {row_key(r) for r in training.rows}
        out["held_out_rows"] = len(held)
        out["seen_in_training"] = sum(row_key(r) in trained for r in held)
    return out


def unseen_real(held_out: dict[str, Any]) -> tuple[bool, str]:
    """(may the gate read these held-out rows?, why). Only unseen real swings: MEASURED rows the stored
    model was never fitted on."""
    test = held_out.get("test", "held-out rows")
    if held_out.get("label") != REAL:
        return False, f"its held-out rows are labelled {held_out.get('label')!r}, not {REAL} real swings ({test})"
    seen = held_out.get("seen_in_training")
    if seen is None:
        return False, (f"the stored result does not show that its held-out rows are swings the model never "
                       f"trained on ({test}): run the model report again")
    if seen:
        return False, (f"{seen} of its {held_out.get('held_out_rows')} held-out rows are among its own training "
                       f"rows ({test}), so they are not unseen: the gate needs a test on a session the model "
                       "never trained on (model_report.py --test)")
    return True, f"{held_out.get('held_out_rows')} held-out rows, none of them in its training rows ({test})"


def verdicts(held_out: dict[str, Any] | None) -> dict[str, dict[str, Any]]:
    """Each wall outcome's own verdict: {outcome: {"passes": bool, "why": str}}. An outcome passes when the
    GP's held-out MAE is below predict-the-average's and its shuffle p is below ALPHA."""
    outcomes = (held_out or {}).get("outcomes") or {}
    out: dict[str, dict[str, Any]] = {}
    for c in FIX_OUTCOMES:
        name, o = OUTCOME_WORDS[c], outcomes.get(c)
        if o is None or o.get("mae") is None or o.get("average_mae") is None:
            out[c] = {"passes": False, "why": f"{name} fails: no held-out score"}
        elif not o["mae"] < o["average_mae"]:
            out[c] = {"passes": False, "why": (f"{name} fails: does not beat predict-the-average (held-out MAE "
                                               f"{o['mae']:.3f} m against {o['average_mae']:.3f} m)")}
        elif o.get("p") is None or not o["p"] < ALPHA:
            p = "none" if o.get("p") is None else f"{o['p']:.4g}"
            out[c] = {"passes": False,
                      "why": f"{name} fails: the shuffle test does not back it (p {p}, not below {ALPHA:g})"}
        else:
            out[c] = {"passes": True, "why": (f"{name} passes (held-out MAE {o['mae']:.3f} m against "
                                              f"{o['average_mae']:.3f} m, shuffle p {o['p']:.4g} < {ALPHA:g})")}
    return out


def decide(held_out: dict[str, Any] | None) -> tuple[bool, str]:
    """(learned?, why) from a stored held-out result. Learned only on unseen real swings, and only when wall
    height and wall sideways each pass on their own (verdicts): the miss distance needs both."""
    if not held_out or not held_out.get("outcomes"):
        return False, "no held-out result stored"
    ok, why = unseen_real(held_out)
    if not ok:
        return False, why
    test = held_out.get("test", "held-out rows")
    each = verdicts(held_out)
    if all(v["passes"] for v in each.values()):
        return True, (f"wall height passes and wall sideways passes: each beats predict-the-average with shuffle "
                      f"p < {ALPHA:g}, on swings it never trained on ({test})")
    return False, ("; ".join(v["why"] for v in each.values()) +
                   f". Both must pass, because the miss distance is made of both ({test})")


def build(ds: Dataset, evaluation: dict[str, Any], player: str, clock=None) -> StoredModel:
    """The GP fitted on every row of ds (the training rows of the test in `evaluation`), with that test's result
    and how many of its held-out rows are in ds (the gate opens only when none are)."""
    gp = GP()
    gps = {c: gp.fit(ds.X, ds.y(c)) for c in ds.outcomes}
    lo, hi = OWN_RANGE_PCT
    own = {f: (float(np.percentile(ds.X[:, j], lo)), float(np.percentile(ds.X[:, j], hi)))
           for j, f in enumerate(ds.features)}
    med = {f: float(np.median(ds.X[:, j])) for j, f in enumerate(ds.features)}
    now = (clock or (lambda: datetime.now(timezone.utc)))()
    return StoredModel(player=player, sessions=tuple(ds.sessions), label=ds.label,
                       built=now.isoformat(timespec="seconds"), features=ds.features, outcomes=ds.outcomes, gps=gps,
                       own_ranges=own, held_out=held_out_summary(evaluation, ds), rows=ds.n, medians=med)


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


__all__ = ["ALPHA", "FIX_OUTCOMES", "MODELS_DIR", "OUTCOME_WORDS", "REAL", "ModelStoreError", "StoredModel", "build",
           "decide", "held_out_summary", "load", "path_for", "row_key", "save", "unseen_real", "verdicts"]
