"""Is the fix direction right: the repo's own fix chooser on a table, and a fast stand-in on arrays. Owner: aryan.

"Right" is the blind trial's own definition (coach/trial_design.py): on five baseline hits played with a
known fault, the chosen fix is one of that fault's fixes (FAULT_FIXES). A decline is a miss.

Two choosers, the same rule:

1. choose_on_table: the repo's chooser itself, model.fix.search, on hit-table rows. It runs on a table
   alone (with no skeleton files it shifts the fix's own column), and it only needs models with a
   latent(X) -> (mean, covariance), so a linear model (LinearLatent) can stand where the stored GP does.
2. prepare + choose: a stand-in on arrays for the power simulation, which needs millions of choices. It
   follows search step for step with the repo's own constants (the fixes and their order, each fix's
   column and sign, the sizes as shares of the room left inside the player's own range, the biggest
   edit, the low end at the 10th percentile, no fix when no low end is above zero) and differs in one
   place: search draws 400 samples of the predicted change to get the low end; the stand-in works it out
   from the change's mean and variance (the distance left after the fix, squared, is close to a scaled
   chi-squared; Wilson and Hilferty's formula gives its 90th percentile). validate reports how often the
   two agree on mock tables.

One change from the coach, for both: the target is the player's own usual ball (the mean wall point of
their normal blocks), not the court target. A made-up player's usual ball can sit half a metre from the
court target, and then "aim higher" beats every fault's fix whatever the fault was (see the doc).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from coach.baseline import Z80
from coach.hits import HitTable
from coach.rules_fix import FIX_COLUMNS
from coach.trial_design import BASELINE_BALLS, CHANCE_NAMED, FAULT_CONDITIONS, FAULT_FIXES, named_fault
from model.fix import DRAWS, MIN_CHANGE, SIZE_STEPS, search
from model.store import FIX_OUTCOMES, StoredModel
from physics.ghost import EDITS, FIXES

NORMAL_PREFIX = "normal"  # blocks whose name starts with this are the player's usual swing


class FixDirError(ValueError):
    """The fix-direction check can't run on this input; the message says what to change."""


def is_normal_block(block: Any) -> bool:
    return str(block).strip().lower().startswith(NORMAL_PREFIX)


# ---- the stand-in on arrays --------------------------------------------------------------------------

@dataclass(frozen=True)
class Candidates:
    """The fixes that change a feature the model reads, in the chooser's own order (physics.ghost.FIXES)."""

    names: tuple[str, ...]
    column: np.ndarray  # (C,) index of the feature each fix changes
    sign: np.ndarray  # (C,) +1 raises that feature, -1 lowers it
    max_abs: np.ndarray  # (C,) the biggest edit physics.ghost allows
    min_change: np.ndarray  # (C,) below this much room the fix is not tried

    def right(self, condition: str) -> np.ndarray:
        """(C,) True for the fixes that name this fault."""
        if condition not in FAULT_FIXES:
            raise FixDirError(f"unknown fault {condition!r}; the faults are {', '.join(FAULT_CONDITIONS)}")
        return np.array([n in FAULT_FIXES[condition] for n in self.names])


def candidates(features: tuple[str, ...]) -> Candidates:
    names, col, sign, cap, floor = [], [], [], [], []
    for fix, (edit, _) in FIXES.items():
        column, csign = FIX_COLUMNS[fix]
        if column is None or column not in features:
            continue
        names.append(fix)
        col.append(features.index(column))
        sign.append(float(csign))
        cap.append(float(EDITS[edit]["max_abs"]))
        floor.append(float(MIN_CHANGE.get(EDITS[edit]["unit"], 0.0)))
    if not names:
        raise FixDirError("no fix changes any of these features, so no fix direction can be checked")
    return Candidates(tuple(names), np.array(col), np.array(sign), np.array(cap), np.array(floor))


@dataclass(frozen=True)
class Prepared:
    """What a choice needs from the baseline hits, worked out once (it is the same for every model)."""

    cands: Candidates
    step: np.ndarray  # (..., C, sizes) the signed change to the fix's column at each size
    open: np.ndarray  # (..., C) False where there is no room for the fix
    ebar: np.ndarray  # (..., 2) the baseline hits' mean miss (FIX_OUTCOMES order), m
    scatter2: np.ndarray  # (...,) their mean squared distance from that mean, m^2


def prepare(cands: Candidates, base_X: np.ndarray, base_miss: np.ndarray, own_lo: np.ndarray,
            own_hi: np.ndarray) -> Prepared:
    """base_X (..., hits, F) the baseline hits' features; base_miss (..., hits, 2) their wall point minus the
    target, in FIX_OUTCOMES order; own_lo, own_hi (..., F) the player's own range of every feature."""
    now = np.median(np.asarray(base_X, float)[..., cands.column], axis=-2)
    room = np.where(cands.sign > 0, np.asarray(own_hi, float)[..., cands.column] - now,
                    now - np.asarray(own_lo, float)[..., cands.column])
    room = np.minimum(room, cands.max_abs)
    is_open = room >= cands.min_change
    step = cands.sign[:, None] * np.where(is_open, room, 0.0)[..., None] * np.array(SIZE_STEPS)
    miss = np.asarray(base_miss, float)
    ebar = miss.mean(axis=-2)
    scatter2 = ((miss - ebar[..., None, :]) ** 2).sum(-1).mean(-1)
    return Prepared(cands, step, is_open, ebar, scatter2)


def choose(prep: Prepared, slope: np.ndarray, slope_var: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The fix a linear model picks: (index into prep.cands.names or -1 for a decline, each fix's best low end
    in cm). slope, slope_var (..., 2, F): each fix outcome's change per unit of each feature, and its variance."""
    col = prep.cands.column
    b = np.asarray(slope, float)[..., col][..., None]  # (..., 2, C, 1)
    v = np.asarray(slope_var, float)[..., col][..., None]
    step = prep.step[..., None, :, :]  # (..., 1, C, sizes)
    r2 = (prep.ebar[..., None, None] + step * b) ** 2  # the mean miss after the fix, squared, per outcome
    s2 = step ** 2 * v  # the variance of the predicted change
    m2 = (r2 + s2).sum(-3)
    v2 = (2.0 * s2 ** 2 + 4.0 * r2 * s2).sum(-3)
    with np.errstate(divide="ignore", invalid="ignore"):
        a = np.where(m2 > 0, v2 / (9.0 * m2 ** 2), 0.0)
    q90 = m2 * np.maximum(1.0 - a + Z80 * np.sqrt(a), 0.0) ** 3  # Wilson-Hilferty
    sc = prep.scatter2[..., None, None]
    before = np.sqrt((prep.ebar ** 2).sum(-1)[..., None, None] + sc)
    low = 100.0 * (before - np.sqrt(q90 + sc))
    best = np.where(prep.open, low.max(axis=-1), -np.inf)
    pick = best.argmax(axis=-1)  # the first of equal fixes, as the repo's stable sort keeps them
    top = np.take_along_axis(best, pick[..., None], axis=-1)[..., 0]
    return np.where(top > 0, pick, -1), best


# ---- the repo's chooser on a table ---------------------------------------------------------------------

@dataclass
class LinearLatent:
    """A linear model of one outcome with the latent(X) the repo's chooser asks of a stored GP."""

    x_mean: np.ndarray  # (F,)
    x_sd: np.ndarray
    y_mean: float
    y_sd: float
    m: np.ndarray  # (F + 1,) [intercept, slopes] on standardised features and outcome
    V: np.ndarray  # (F + 1, F + 1) their covariance

    def _design(self, X: np.ndarray) -> np.ndarray:
        Xs = (np.asarray(X, float) - self.x_mean) / self.x_sd
        return np.concatenate([np.ones((len(Xs), 1)), Xs], axis=1)

    def latent(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        D = self._design(X)
        return self.y_mean + self.y_sd * (D @ self.m), self.y_sd ** 2 * (D @ self.V @ D.T)

    def slopes(self) -> tuple[np.ndarray, np.ndarray]:
        """(change per feature unit, its variance) in the outcome's own units: what the stand-in reads."""
        return self.y_sd * self.m[1:] / self.x_sd, self.y_sd ** 2 * np.diagonal(self.V)[1:] / self.x_sd ** 2


def as_stored(models: dict[str, LinearLatent], features: tuple[str, ...], own_ranges: dict[str, tuple[float, float]],
              player: str = "", label: str = "MOCK") -> StoredModel:
    """The record model.fix.search reads, holding linear models in place of the GPs. Never saved, never the
    coach's model: it exists for one call of search."""
    missing = [o for o in FIX_OUTCOMES if o not in models]
    if missing:
        raise FixDirError(f"the chooser needs a model of {' and '.join(FIX_OUTCOMES)}; missing {', '.join(missing)}")
    return StoredModel(player=player, sessions=(), label=label, built="", features=tuple(features),
                       outcomes=FIX_OUTCOMES, gps={o: models[o] for o in FIX_OUTCOMES},  # type: ignore[dict-item]
                       own_ranges=dict(own_ranges), held_out={}, rows=0)


def with_target(table: HitTable, wall_x_m: float, wall_y_m: float) -> HitTable:
    """The table with its target moved to a wall point (distance from the forehand wall, height)."""
    geo = table.geometry
    return replace(table, geometry=replace(geo, target=geo.wall_point(float(wall_x_m), float(wall_y_m))))


def choose_on_table(model: StoredModel, table: HitTable, rows: list[dict[str, Any]],
                    target: tuple[float, float] | None = None, draws: int = DRAWS) -> str | None:
    """The fix model.fix.search picks for these rows, or None when it declines. target: (wall_x_m, wall_y_m)
    to aim at instead of the court target."""
    if target is not None:
        table = with_target(table, *target)
    best = search(model, table, rows, sessions_dir=None, draws=draws)["best"]
    return None if best is None else str(best["fix"])


__all__ = ["BASELINE_BALLS", "CHANCE_NAMED", "Candidates", "FAULT_CONDITIONS", "FAULT_FIXES", "FIX_OUTCOMES",
           "FixDirError", "LinearLatent", "NORMAL_PREFIX", "Prepared", "as_stored", "candidates", "choose",
           "choose_on_table", "is_normal_block", "named_fault", "prepare", "with_target"]
