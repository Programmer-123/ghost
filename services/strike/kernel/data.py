"""The usable strikes as arrays: a pack's gates first, then every feature and outcome a finite number. Owner: aryan.

The same rule as model/data.py's select_rows, with the sport taken out: a pack's gates say which quality flags a
strike needs, and the rest is generic. A strike that fails a gate is left out with the gate's reason; one with a
missing feature or outcome is left out as "no <name>" and "missing a feature or outcome". Strikes keep their
order. Each is held out with its block, or with session/block when the strikes come from several sessions.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from model.data import Dataset
from strike.kernel.event import StrikeError, StrikeEvent, combined_label
from strike.kernel.pack import SportPack


@dataclass
class StrikeData:
    """The usable strikes of one or more sessions as arrays, in the order they were given."""

    events: list[StrikeEvent]
    features: tuple[str, ...]
    outcomes: tuple[str, ...]
    X: np.ndarray  # (n, features)
    Y: np.ndarray  # (n, outcomes)
    groups: np.ndarray  # (n,) what each strike is held out with: its block, or session/block
    sessions: tuple[str, ...]
    label: str  # MEASURED or MOCK
    counts: dict[str, Any] = field(default_factory=dict)

    @property
    def n(self) -> int:
        return len(self.events)

    def with_outcomes(self, outcomes: Sequence[str]) -> "StrikeData":
        """The same strikes with only these outcome columns."""
        missing = [c for c in outcomes if c not in self.outcomes]
        if missing:
            raise StrikeError(f"outcomes {missing} are not in this data ({', '.join(self.outcomes)})")
        cols = [self.outcomes.index(c) for c in outcomes]
        return replace(self, outcomes=tuple(outcomes), Y=self.Y[:, cols])


def select(pack: SportPack, events: Sequence[StrikeEvent], features: Sequence[str],
           outcomes: Sequence[str]) -> tuple[list[StrikeEvent], dict[str, Any]]:
    """(the strikes the model may use, counts): every gate passes, then every feature and outcome is finite."""
    why: Counter = Counter()
    kept = []
    for e in events:
        failed = next((g for g in pack.gates if not g.passes(e.quality.get(g.flag, g.default))), None)
        if failed is not None:
            why[failed.reason] += 1
            continue
        gaps = [c for c in (*features, *outcomes) if e.value(c) is None]
        if gaps:
            for c in gaps:
                why[f"no {c}"] += 1
            why["missing a feature or outcome"] += 1
            continue
        kept.append(e)
    return kept, {"strikes": len(events), "used": len(kept), "dropped": dict(why.most_common())}


def build(pack: SportPack, events: Sequence[StrikeEvent], features: Sequence[str] | None = None,
          outcomes: Sequence[str] | None = None, several: bool | None = None, min_rows: int = 2) -> StrikeData:
    """The usable strikes as arrays. several: hold out session/block instead of block (by default, when the
    strikes come from more than one session)."""
    features = pack.feature_names if features is None else tuple(features)
    outcomes = pack.outcome_names if outcomes is None else tuple(outcomes)
    unknown = [c for c in features if c not in pack.feature_names] + \
        [c for c in outcomes if c not in pack.outcome_names]
    if unknown:
        raise StrikeError(f"{unknown} are not features or outcomes of the {pack.name} pack")
    events = list(events)
    label = combined_label(e.label for e in events)
    kept, counts = select(pack, events, features, outcomes)
    if len(kept) < min_rows:
        raise StrikeError(f"only {len(kept)} usable strikes (need {min_rows}); left out: {counts['dropped']}")
    X = np.array([[float(e.features[c]) for c in features] for e in kept], dtype=float)
    Y = np.array([[float(e.outcomes[c]) for c in outcomes] for e in kept], dtype=float)
    if several is None:
        # Counted over every strike given, dropped ones too, as model/data.py counts the tables it is given: if only
        # one session's strikes survive, the groups still read session/block. They make the same folds, and K1
        # compares the groups with model/data.py's, so a mismatch would fail loudly.
        several = len({str(e.session) for e in events}) > 1
    groups = np.array([f"{e.session}/{e.block}" if several else str(e.block) for e in kept])
    counts["blocks"] = dict(Counter(groups.tolist()))
    return StrikeData(events=kept, features=features, outcomes=outcomes, X=X, Y=Y, groups=groups,
                      sessions=tuple(dict.fromkeys(str(e.session) for e in events)), label=label, counts=counts)


def as_dataset(data: StrikeData) -> Dataset:
    """The arrays in model/data.py's Dataset, so model/evaluate.py's functions run on them unchanged. Its
    sport-specific field (the tables that hold geometry) stays empty: the generic learners never read it."""
    rows = [{"id": e.id, "session": e.session, "block": e.block} for e in data.events]
    return Dataset(rows=rows, features=data.features, outcomes=data.outcomes, X=data.X, Y=data.Y,
                   groups=data.groups, sessions=data.sessions, label=data.label, counts=data.counts, tables={})


__all__ = ["StrikeData", "as_dataset", "build", "select"]
