"""What the model reads: the fixed feature list, the outcomes, and which rows it may use. Owner: aryan.

The features are the hit table's numbers at contact, fixed in one list (coach/hit_table.py
FEATURE_COLUMNS, nine of them): three from the watch (forearm roll, roll rate, heading change) and six
from the video (elbow, shoulder turn, stance, hand against the front foot, hand speed, contact height).
The outcomes are ball speed, wall height and wall sideways position (OUTCOME_COLUMNS).

Only clean drives are used: `clean` true, `event` "drive", and every feature and outcome a finite
number. select_rows says how many rows that leaves and why the others were dropped. A dry run on old
recordings may pass require_clean=False and its own feature list; its numbers are a dry run, never a
claim (scripts/model_report.py refuses to write them into results.json).

A feature a session leaves out on purpose (coach/hit_table.py LEFT_OUT: hand_speed_mps below about 81 fps, a
4K60 session) is left out of the feature list for every row the model is given with it: the model uses the
features every row has (coach/hits.py features_left_out). So a 4K60 session's clean drives are used without hand
speed, a mix of 240 fps and 60 fps sessions is fitted on the eight features both have (the 240 fps rows' hand
speed is not used either), no 60 fps row is dropped for lacking it, and nothing is filled in. counts["left_out"]
says which feature and why; Dataset.features is the list actually used. With no such row (every 120 and 240 fps
session) nothing changes. A stored model that reads a feature a table left out is not used on that table
(model/agent.py).

Every table is read through coach.hits.load_table, so only one player's rows arrive here and a
reference player's REF blocks never do.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from coach.hit_table import BODY, FEATURE_COLUMNS, OUTCOME_COLUMNS, WATCH, unit_of
from coach.hits import HitTable, features_left_out, finite

FEATURES: tuple[str, ...] = FEATURE_COLUMNS
WATCH_FEATURES: tuple[str, ...] = tuple(c for c in FEATURES if c in WATCH)
CAMERA_FEATURES: tuple[str, ...] = tuple(c for c in FEATURES if c in BODY)
# The ablation: camera features only, watch features only, both (claim C3's with and without the watch).
FEATURE_SETS: dict[str, tuple[str, ...]] = {"camera": CAMERA_FEATURES, "watch": WATCH_FEATURES, "both": FEATURES}
OUTCOMES: tuple[str, ...] = OUTCOME_COLUMNS
OUTCOME_NAMES = {"speed_launch_mps": "ball speed", "wall_y_m": "wall height", "wall_x_m": "wall sideways"}

assert len(WATCH_FEATURES) + len(CAMERA_FEATURES) == len(FEATURES), "every feature is a watch or a camera number"


class ModelDataError(ValueError):
    """Not enough usable rows, or rows that don't fit the feature list."""


def unit(column: str) -> str:
    return unit_of(column) or ""


@dataclass
class Dataset:
    """The usable rows of one or more hit tables as arrays, in hit order."""

    rows: list[dict[str, Any]]
    features: tuple[str, ...]
    outcomes: tuple[str, ...]
    X: np.ndarray  # (n, features)
    Y: np.ndarray  # (n, outcomes)
    groups: np.ndarray  # (n,) the block each row is held out with (session/block when there are several sessions)
    sessions: tuple[str, ...]
    label: str  # MEASURED, MOCK (made-up, synthetic included) or DRY RUN (old recordings, rows not all clean)
    counts: dict[str, Any] = field(default_factory=dict)
    tables: dict[str, HitTable] = field(default_factory=dict, repr=False)  # session -> table (geometry, skeletons)

    @property
    def n(self) -> int:
        return len(self.rows)

    def y(self, outcome: str) -> np.ndarray:
        return self.Y[:, self.outcomes.index(outcome)]

    def take(self, idx: np.ndarray) -> "Dataset":
        idx = np.asarray(idx, dtype=int)
        return replace(self, rows=[self.rows[i] for i in idx], X=self.X[idx], Y=self.Y[idx], groups=self.groups[idx])

    def with_features(self, features: tuple[str, ...]) -> "Dataset":
        missing = [f for f in features if f not in self.features]
        if missing:
            raise ModelDataError(f"features {missing} are not in this dataset ({list(self.features)})")
        cols = [self.features.index(f) for f in features]
        return replace(self, features=tuple(features), X=self.X[:, cols])

    def geometry(self, row: dict[str, Any]) -> Any:
        return self.tables[str(row.get("session"))].geometry if str(row.get("session")) in self.tables else \
            next(iter(self.tables.values())).geometry


def gated(rows: list[dict[str, Any]], require_clean: bool = True) -> list[dict[str, Any]]:
    """The drives that pass the clean gate (all drives for a dry run): the rows the feature list is decided on."""
    return [r for r in rows if r.get("event", "drive") == "drive" and (r.get("clean") is True or not require_clean)]


def usable_features(rows: list[dict[str, Any]], features: tuple[str, ...] = FEATURES,
                    require_clean: bool = True) -> tuple[tuple[str, ...], dict[str, str]]:
    """(the features the model may use on these rows, {feature: why} for those left out): the features every
    gated row has, leaving out any that a row's session left out on purpose (the module doc). Rows of several
    tables go in together, so the tables share one list."""
    left = features_left_out(gated(rows, require_clean), features)
    return tuple(c for c in features if c not in left), left


def select_rows(rows: list[dict[str, Any]], features: tuple[str, ...] = FEATURES,
                outcomes: tuple[str, ...] = OUTCOMES, require_clean: bool = True,
                leave_out: bool = True) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """(the rows the model may use, counts). A row is used when it is a drive, clean (unless require_clean
    is False, for a dry run), and has every feature and outcome as a finite number.

    leave_out (the default): a feature some of these rows' session left out on purpose (usable_features) is taken
    off the list first, for every row, and counts says so: "features", the list used, and "left_out", {feature:
    why}. Neither key is there when nothing was left out. leave_out=False keeps the list as given, for a caller
    that needs every named column on every row it gets."""
    left: dict[str, str] = {}
    if leave_out:
        features, left = usable_features(rows, tuple(features), require_clean)
    why: Counter = Counter()
    kept = []
    drives = clean = 0
    for r in rows:
        if r.get("event", "drive") != "drive":
            why["not a drive"] += 1
            continue
        drives += 1
        if r.get("clean") is True:
            clean += 1
        elif require_clean:
            why["not clean"] += 1
            continue
        gaps = [c for c in (*features, *outcomes) if finite(r.get(c)) is None]
        if gaps:
            for c in gaps:
                why[f"no {c}"] += 1
            why["missing a feature or outcome"] += 1
            continue
        kept.append(r)
    counts = {"rows": len(rows), "drives": drives, "clean": clean, "used": len(kept),
              "require_clean": require_clean, "dropped": dict(why.most_common())}
    if left:
        counts.update(features=list(features), left_out=left)
    return kept, counts


def dataset(tables: HitTable | list[HitTable], features: tuple[str, ...] = FEATURES,
            outcomes: tuple[str, ...] = OUTCOMES, require_clean: bool = True, label: str | None = None,
            min_rows: int = 2) -> Dataset:
    """The usable rows of these tables (each read through coach.hits.load_table), as a Dataset."""
    tables = [tables] if isinstance(tables, HitTable) else list(tables)
    if not tables:
        raise ModelDataError("no hit tables")
    several = len(tables) > 1
    # One feature list for every table: the features every row has (the module doc).
    features, left = usable_features([r for t in tables for r in t.rows], tuple(features), require_clean)
    rows, per_session = [], {}
    for t in tables:
        kept, counts = select_rows(t.rows, features, outcomes, require_clean)
        per_session[t.session] = counts
        rows += kept
    if len(rows) < min_rows:
        raise ModelDataError(f"only {len(rows)} usable rows in {', '.join(t.session for t in tables)} "
                             f"(need {min_rows}); counts: {per_session}")
    X = np.array([[float(r[c]) for c in features] for r in rows], dtype=float)
    Y = np.array([[float(r[c]) for c in outcomes] for r in rows], dtype=float)
    groups = np.array([f"{r.get('session')}/{r.get('block')}" if several else str(r.get("block")) for r in rows])
    if label is None:
        label = "MOCK" if any(t.mock for t in tables) else ("MEASURED" if require_clean else "DRY RUN")
    total = {k: sum(c[k] for c in per_session.values()) for k in ("rows", "drives", "clean", "used")}
    dropped: Counter = Counter()
    for c in per_session.values():
        dropped.update(c["dropped"])
    counts = {**total, "require_clean": require_clean, "dropped": dict(dropped.most_common()),
              "per_session": per_session, "blocks": dict(Counter(groups.tolist()))}
    if left:
        counts["left_out"] = left  # the feature list used is Dataset.features
    return Dataset(rows=rows, features=tuple(features), outcomes=tuple(outcomes), X=X, Y=Y, groups=groups,
                   sessions=tuple(t.session for t in tables), label=label, counts=counts,
                   tables={t.session: t for t in tables})


def present_features(tables: HitTable | list[HitTable], features: tuple[str, ...] = FEATURES,
                     min_share: float = 0.0) -> tuple[str, ...]:
    """The features that have a value in more than min_share of the drives (a dry run drops empty ones,
    such as the watch roll on a phone recording)."""
    tables = [tables] if isinstance(tables, HitTable) else list(tables)
    drives = [r for t in tables for r in t.rows if r.get("event", "drive") == "drive"]
    if not drives:
        return ()
    return tuple(c for c in features if sum(finite(r.get(c)) is not None for r in drives) / len(drives) > min_share)


__all__ = [
    "CAMERA_FEATURES", "Dataset", "FEATURES", "FEATURE_SETS", "ModelDataError", "OUTCOMES", "OUTCOME_NAMES",
    "WATCH_FEATURES", "dataset", "gated", "present_features", "select_rows", "unit", "usable_features",
]
