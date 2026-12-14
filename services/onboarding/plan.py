"""The data day's plan as onboarding reads it: the blocks, what each asks for, the faults and the trials. Owner: aryan.

The plan's ten blocks, in order, and the feature shift each one asks for come from model/synthetic.py
(BLOCKS: normal, slow, hard, early, late, open, closed, big-turn, arm-only, normal-2). The first block
played is the warm-up. The four faults the blind trial injects, the fixes that name each one, and the five
baseline balls a trial gives the coach come from coach/trial_design.py, so "right" means exactly what it
means for claim C1.

A held-out day's fault blocks are cut into trials of TRIAL_BALLS consecutive clean drives, as on the trial
day. M2 asks the fix chooser to name the right fix on each trial; DIRECTION_BAR is the "7 times in 10".
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from coach.rules_fix import FIX_COLUMNS
from coach.trial_design import BASELINE_BALLS, CHANCE_NAMED, FAULT_CONDITIONS, FAULT_FIXES, named_fault
from model.fix import MIN_CHANGE
from model.synthetic import BLOCKS
from physics.ghost import EDITS, FIXES

PLAN: tuple[str, ...] = tuple(BLOCKS)  # the plan's order: the "fixed" policy
WARMUP = PLAN[0]
INTENT: dict[str, dict[str, float]] = {b: dict(shift) for b, shift in BLOCKS.items()}
FAULTS: tuple[str, ...] = FAULT_CONDITIONS  # late, early, open, closed
TRIAL_BALLS = BASELINE_BALLS  # 5 baseline balls per trial, as on the trial day
DIRECTION_BAR = 0.7  # M2: the right fix at least 7 times in 10
CHANCE = CHANCE_NAMED  # 1 in 4 (C1's chance level), quoted beside every M2 rate
INTERVAL = 0.90  # every interval and band in this package is a 90% one
REPORT_ONLY = True

CONFOUND = ("CONFOUND: a replay cannot undo the order the hits were really played in. Warm-up, fatigue and "
            "learning stay attached to each hit, so a block dealt early in a replay still holds hits played "
            "wherever they really fell in the session.")
NO_SKELETON = "column shifted directly (no skeleton file for this hit)"


class PlanError(ValueError):
    """A session's blocks or held-out trials don't fit what the onboarding metrics need."""


@dataclass(frozen=True)
class FixOption:
    """One distinct change the fix chooser can name: fixes that move the same column the same way are one
    option (firm_wrist and open_face both roll the forearm less), with the edit's limits."""

    name: str  # the fix names joined with "/", e.g. "open_face/firm_wrist"
    fixes: tuple[str, ...]
    column: str
    sign: float  # +1: the fix raises the column
    max_abs: float  # the edit's largest size (physics/ghost.py EDITS)
    min_change: float  # model/fix.py MIN_CHANGE for the edit's unit


@dataclass
class Trial:
    """TRIAL_BALLS consecutive clean drives of one held-out fault block."""

    condition: str  # late, early, open or closed
    block: str
    rows: list[dict[str, Any]]

    def right(self, fix: str | None) -> bool:
        return named_fault(self.condition, fix)


def fix_options(features: tuple[str, ...]) -> list[FixOption]:
    """The chooser's distinct changes on columns the model reads (model/fix.py search skips the rest)."""
    groups: dict[tuple[str, float], list[str]] = {}
    for fix in FIXES:
        column, sign = FIX_COLUMNS[fix]
        if column is None or column not in features:
            continue
        groups.setdefault((column, float(sign)), []).append(fix)
    out = []
    for (column, sign), fixes in groups.items():
        edit = EDITS[FIXES[fixes[0]][0]]
        out.append(FixOption(name="/".join(sorted(fixes, key=lambda f: (f not in _TRIAL_FIXES, f))),
                             fixes=tuple(fixes), column=column, sign=sign, max_abs=float(edit["max_abs"]),
                             min_change=float(MIN_CHANGE.get(edit["unit"], 0.0))))
    return out


_TRIAL_FIXES = {f for fixes in FAULT_FIXES.values() for f in fixes}


def trial_cap(features: tuple[str, ...], trials: list[Trial]) -> float:
    """The largest share of these trials any chooser reading only `features` could get right: a trial whose
    right fixes all change a column the model does not read can never be named (model/fix.py search lists
    such a fix under not_checked). 1.0 when every trial is reachable."""
    if not trials:
        return 0.0
    reachable = sum(any(FIX_COLUMNS[f][0] in features for f in FAULT_FIXES[t.condition]) for t in trials)
    return reachable / len(trials)


def needed_right(n_trials: int) -> int:
    """How many trials must be right for the share to reach DIRECTION_BAR (9 of 12)."""
    return int(math.ceil(DIRECTION_BAR * n_trials - 1e-9))


def trials_from(rows: list[dict[str, Any]], balls: int = TRIAL_BALLS) -> list[Trial]:
    """The held-out day's trials: each fault block (named like a trial condition) cut into runs of `balls`
    consecutive rows in hit order; a remainder shorter than a trial is left out. `rows` are the rows the model
    may use (clean drives with every feature and both wall outcomes), so the trials are the same for every
    sensor set."""
    by_block: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_block.setdefault(str(r.get("block")), []).append(r)
    trials = []
    for condition in FAULTS:
        block_rows = by_block.get(condition, [])
        for i in range(len(block_rows) // balls):
            trials.append(Trial(condition=condition, block=condition, rows=block_rows[i * balls:(i + 1) * balls]))
    return trials


def wall_target(geometry: Any) -> tuple[float, float]:
    """The target on the front wall as the hit table measures wall points: (from the forehand wall, height), m."""
    if geometry is None or getattr(geometry, "target", None) is None:
        raise PlanError("the session has no court geometry with a target, so no fix can be judged; measure the "
                        "court for this session first")
    return float(geometry.forehand_x(float(geometry.target[0]))), float(geometry.target[1])


def blocks_in_order(groups: Any) -> list[str]:
    """Block names in the order they were first played."""
    return list(dict.fromkeys(str(g) for g in groups))


__all__ = [
    "CHANCE", "CONFOUND", "DIRECTION_BAR", "FAULTS", "FixOption", "INTENT", "INTERVAL", "NO_SKELETON", "PLAN",
    "PlanError", "REPORT_ONLY", "TRIAL_BALLS", "Trial", "WARMUP", "blocks_in_order", "fix_options", "needed_right",
    "trial_cap", "trials_from", "wall_target",
]
