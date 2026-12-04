"""The smallest fix in feature space: model/fix.py's rule, for any pack. Owner: aryan.

For the strikes given (usually the last block), for each feature the player can change and each way it may move:

1. Sizes: model.fix.SIZE_STEPS of the room between the strikes' median and the edge of the player's own 10th to
   90th percentile range that way, capped by the feature's largest step. With less room than its smallest step
   it is not checked, and the reason is kept.
2. The change: the feature moves by the size on every strike. A size is kept only when the strikes' median stays
   inside the own range and inside the feature's safe range.
3. The gain: the GP's joint uncertainty about the change in each target outcome (model.fix's _draw_changes) is
   added to the strikes' own outcomes, so the model's bias cancels. The gain is the target's loss before minus
   after, averaged over the strikes, as the 10th, 50th and 90th percentile over model.fix.DRAWS draws.
4. Each feature and way keeps its size with the highest low end; they are ranked by low end, and the best is the
   first whose low end is above zero. None when no low end is.

With no skeleton files, model/fix.py's search applies this same rule to its own data; the checks compare the two to
1e-9. A perfect predictor can stand in for the GP (`changes`): that is how the checks find the true best fix in a
synthetic world. Every gain is PREDICTED, or MOCK when the model learnt from MOCK strikes.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from model.fix import DRAWS, SIZE_STEPS, _draw_changes
from strike.kernel.event import StrikeError, StrikeEvent, prediction_label
from strike.kernel.learn import Learned
from strike.kernel.pack import SportPack, Target, TruthFn

# (strikes, features now, features after, random stream) -> {target outcome: (draws, strikes) changes}
Changes = Callable[[list[StrikeEvent], np.ndarray, np.ndarray, np.random.Generator], dict[str, np.ndarray]]
NO_ROOM = "no room: the strikes are already at the edge of the player's own range that way"
LEAVES_OWN = "the change would leave the player's own range"
LEAVES_SAFE = "the change would leave the feature's safe range"


@dataclass
class Candidate:
    """One feature moved one way, at the size with the highest low end."""

    feature: str
    direction: int  # +1 raises the feature, -1 lowers it
    cue: str
    size: float  # in the feature's unit, above zero
    now: float  # the strikes' median of the feature before
    after: float  # and after
    own_range: tuple[float, float]
    capped: bool  # the size uses all the room there is (model/fix.py's capped_by_own_range)
    gain: dict[str, float]  # "low", "mid", "high": the predicted drop in the target's loss, in its unit
    loss_now: float  # the target's mean loss on these strikes now

    @property
    def key(self) -> tuple[str, int]:
        return self.feature, self.direction

    def to_json(self) -> dict[str, Any]:
        return {"feature": self.feature, "direction": self.direction, "cue": self.cue, "size": self.size,
                "now": self.now, "after": self.after, "own_range": list(self.own_range), "capped": self.capped,
                "gain": dict(self.gain), "loss_now": self.loss_now}


@dataclass
class SearchResult:
    """Every feature's best size on these strikes, ranked by the low end of its predicted gain."""

    best: Candidate | None
    fixes: list[Candidate] = field(default_factory=list)  # low end above zero, best first
    tried: list[Candidate] = field(default_factory=list)  # every feature and way that could be predicted
    not_checked: dict[str, str] = field(default_factory=dict)  # "feature +" or "feature -" -> why
    used: int = 0
    left_out: list[tuple[Any, str]] = field(default_factory=list)
    target: str = ""
    unit: str = ""
    label: str = "MOCK"  # PREDICTED when the model learnt from MEASURED strikes
    report_only: bool = True

    def to_json(self) -> dict[str, Any]:
        return {"report_only": True, "label": self.label, "target": self.target, "unit": self.unit,
                "best": None if self.best is None else self.best.to_json(),
                "fixes": [c.to_json() for c in self.fixes], "tried": [c.to_json() for c in self.tried],
                "not_checked": dict(self.not_checked), "used": self.used,
                "left_out": [[str(i), why] for i, why in self.left_out]}


def gp_changes(model: Learned, outcomes: Sequence[str], draws: int = DRAWS) -> Changes:
    """Draws of the change in each outcome from the GP's joint uncertainty, one outcome after another from one
    random stream, the way model/fix.py's predict_gain draws them."""
    missing = [c for c in outcomes if c not in model.gps]
    if missing:
        raise StrikeError(f"the model has no GP for {missing}; it predicts {', '.join(model.gps)}")

    def changes(strikes: list[StrikeEvent], X0: np.ndarray, X1: np.ndarray,
                rng: np.random.Generator) -> dict[str, np.ndarray]:
        return {c: _draw_changes(model, X0, X1, c, draws, rng)[1] for c in outcomes}
    return changes


def truth_changes(truth: TruthFn, outcomes: Sequence[str]) -> Changes:
    """The perfect predictor: the world's own noiseless change in each outcome, as a single draw."""
    base: dict[bytes, dict[str, np.ndarray]] = {}

    def changes(strikes: list[StrikeEvent], X0: np.ndarray, X1: np.ndarray,
                rng: np.random.Generator) -> dict[str, np.ndarray]:
        key = X0.tobytes()
        if key not in base:
            base[key] = truth(strikes, X0)
        moved = truth(strikes, X1)
        return {c: (np.asarray(moved[c], float) - np.asarray(base[key][c], float))[None, :] for c in outcomes}
    return changes


def _gain(target: Target, Y0: dict[str, np.ndarray], loss0: np.ndarray,
          change: dict[str, np.ndarray]) -> dict[str, float]:
    moved = {c: Y0[c][None, :] + change[c] for c in target.outcomes}
    gains = (loss0[None, :] - np.asarray(target.loss(moved), dtype=float)).mean(axis=1)
    return {"mid": float(np.percentile(gains, 50)), "low": float(np.percentile(gains, 10)),
            "high": float(np.percentile(gains, 90))}


def search(pack: SportPack, model: Learned, target: Target, strikes: Sequence[StrikeEvent], draws: int = DRAWS,
           seed: int = 0, changes: Changes | None = None) -> SearchResult:
    """The smallest fix for these strikes (see the module docstring). changes: a stand-in for the GP's draws."""
    if changes is None:
        changes = gp_changes(model, target.outcomes, draws)
    rows: list[StrikeEvent] = []
    result = SearchResult(best=None, target=target.name, unit=target.unit, label=prediction_label(model.label))
    for e in strikes:
        if any(e.value(c) is None for c in model.features):
            result.left_out.append((e.id, "a model feature is missing"))
        elif any(e.value(c) is None for c in target.outcomes):
            result.left_out.append((e.id, "a target outcome is missing"))
        else:
            rows.append(e)
    result.used = len(rows)
    if not rows:
        why = "; ".join(sorted({w for _, w in result.left_out})) or "no strikes"
        result.not_checked["every feature"] = f"no strike can be predicted ({why})"
        return result
    X0 = np.array([[float(e.features[c]) for c in model.features] for e in rows], dtype=float)
    Y0 = {c: np.array([float(e.outcomes[c]) for e in rows], dtype=float) for c in target.outcomes}
    loss0 = np.asarray(target.loss(Y0), dtype=float)
    for f in pack.features:
        if not f.changeable:
            continue
        for d in f.directions:
            key = f"{f.name} {'+' if d > 0 else '-'}"
            if f.name not in model.features:
                result.not_checked[key] = "not one of the model's features"
                continue
            j = model.features.index(f.name)
            own = model.own_ranges[f.name]
            now = statistics.median(X0[:, j].tolist())
            room = min((own[1] - now) if d > 0 else (now - own[0]), f.max_step)
            if room < f.min_step:
                result.not_checked[key] = NO_ROOM
                continue
            sizes = [room * s for s in SIZE_STEPS]
            best: Candidate | None = None
            why = None
            for size in sizes:
                X1 = X0.copy()
                X1[:, j] = X0[:, j] + d * size
                after = statistics.median(X1[:, j].tolist())
                if not own[0] - 1e-9 <= after <= own[1] + 1e-9:
                    why = LEAVES_OWN
                    continue
                if f.safe_range is not None and not f.safe_range[0] <= after <= f.safe_range[1]:
                    why = LEAVES_SAFE
                    continue
                gain = _gain(target, Y0, loss0, changes(rows, X0, X1, np.random.default_rng(seed)))
                if best is None or gain["low"] > best.gain["low"]:
                    best = Candidate(feature=f.name, direction=d, cue=f.cue(d), size=float(size), now=float(now),
                                     after=float(after), own_range=own, capped=math.isclose(size, sizes[-1]),
                                     gain=gain, loss_now=float(loss0.mean()))
            if best is None:
                result.not_checked[key] = why or "no size could be predicted"
            else:
                result.tried.append(best)
    result.tried.sort(key=lambda c: -c.gain["low"])
    result.fixes = [c for c in result.tried if c.gain["low"] > 0]
    result.best = result.fixes[0] if result.fixes else None
    return result


__all__ = ["DRAWS", "LEAVES_OWN", "LEAVES_SAFE", "NO_ROOM", "SIZE_STEPS", "Candidate", "Changes", "SearchResult",
           "gp_changes", "search", "truth_changes"]
