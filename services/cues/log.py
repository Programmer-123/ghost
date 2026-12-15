"""The cue log: one row per delivered cue, with the targeted metric before and after it. Owner: aryan.

A row says who heard which wording of which fix, how (voice or screen), and what the code measured: the targeted
metric's mean over the last k usable hits before the cue and over the next k after it, both inside the cue's own
block, and the ball's miss before and after when the hit table has it. The chooser's own probability of picking
that wording is logged too (LOGGED), so a new policy can be scored offline (offline.py).

The response is the change in the fix's direction, in the metric's own unit:

    response = direction * (mean of the next k hits - mean of the last k hits)

Real rows come from a delivery log plus the session's hit table (rows_from_table); their means are MEASURED. Rows
the simulator makes are MOCK. No other label may enter a row, so no number can reach the model from anywhere else.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from coach.hits import HitTable, finite
from measure.session_name import role_of
from model.data import select_rows

from cues.core import K_HITS, MEASURED, MOCK, ROW_LABELS, CuesError
from cues.library import LIBRARY, Cue, target

DELIVERIES = ("voice", "screen")
TRIAL_BLOCK = re.compile(r"T\d{2}", re.IGNORECASE)
OUTCOME = "miss_m"  # the ball outcome kept before and after (MEASURED on a real hit table)


def response(before: np.ndarray | float, after: np.ndarray | float,
             direction: np.ndarray | int) -> np.ndarray | float:
    """The change in the fix's direction: direction * (after - before). One formula for real and MOCK rows."""
    d = np.asarray(direction, float)
    if not np.isin(d, (-1.0, 1.0)).all():
        raise CuesError(f"a fix's direction is +1 or -1, not {direction!r}")
    out = d * (np.asarray(after, float) - np.asarray(before, float))
    return float(out) if out.ndim == 0 else out


@dataclass(frozen=True)
class CueRow:
    """One delivered cue and what the code measured around it."""

    player: str
    session: str
    block: str
    fix: str
    cue_id: str
    cue_hash: str
    delivery: str  # voice or screen
    metric: str  # the hit-table column the fix moves (coach/rules_fix.py FIX_COLUMNS)
    direction: int  # +1 or -1: which way the fix moves it
    k: int
    before: float  # mean of the last k usable hits before the cue
    after: float  # mean of the next k usable hits after it
    label: str  # MEASURED (a real hit table) or MOCK
    hit_no: int  # the first hit after the cue
    propensity: float | None = None  # LOGGED: the chooser's probability of this wording when it picked it
    policy: str = ""
    outcome_before: float | None = None  # mean miss_m before, when every hit in the window has it
    outcome_after: float | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.label not in ROW_LABELS:
            raise CuesError(f"a cue row is labelled {' or '.join(ROW_LABELS)}, not {self.label!r}: only measured or "
                            "simulated numbers may enter the model")
        if self.delivery not in DELIVERIES:
            raise CuesError(f"delivery is one of {', '.join(DELIVERIES)}, not {self.delivery!r}")
        if self.direction not in (-1, 1) or self.k < 1:
            raise CuesError("a cue row needs a direction of +1 or -1 and at least one hit in each window")
        if not (math.isfinite(self.before) and math.isfinite(self.after)):
            raise CuesError(f"cue row {self.cue_id} at hit {self.hit_no}: before and after must be numbers")
        if self.propensity is not None and not 0.0 < self.propensity <= 1.0:
            raise CuesError(f"a logged probability is in (0, 1], not {self.propensity}")

    @property
    def response(self) -> float:
        return float(response(self.before, self.after, self.direction))


@dataclass(frozen=True)
class Delivery:
    """One line of a delivery log: which wording was said, when, and the chooser's probability for it."""

    player: str
    block: str
    fix: str
    cue_id: str
    cue_hash: str
    delivery: str
    hit_no: int  # the first hit after the cue
    propensity: float | None = None
    policy: str = ""


def delivery_from_dict(d: Mapping[str, Any], where: str = "the log") -> Delivery:
    """A Delivery from one JSON object, with plain-words errors for anything missing or wrong."""
    need = ("player", "block", "fix", "cue_id", "cue_hash", "delivery", "hit_no")
    missing = [k for k in need if d.get(k) in (None, "")]
    if missing:
        raise CuesError(f"{where} is missing {', '.join(missing)}; every line needs {', '.join(need)}")
    try:
        hit_no = int(d["hit_no"])
        prop = None if d.get("propensity") is None else float(d["propensity"])
    except (TypeError, ValueError) as exc:
        raise CuesError(f"{where}: hit_no must be a whole number and propensity a number ({exc})") from exc
    return Delivery(player=str(d["player"]), block=str(d["block"]), fix=str(d["fix"]), cue_id=str(d["cue_id"]),
                    cue_hash=str(d["cue_hash"]), delivery=str(d["delivery"]), hit_no=hit_no, propensity=prop,
                    policy=str(d.get("policy") or ""))


def usable_hits(rows: Sequence[Mapping[str, Any]], column: str) -> list[dict[str, Any]]:
    """The hits a cue row may use: clean drives with the metric as a finite number (model/data.py select_rows,
    the repo's own gate for the model's rows), in table order."""
    kept, _ = select_rows([dict(r) for r in rows], features=(column,), outcomes=(), leave_out=False)  # the metric
    return kept


def _mean_or_none(rows: Sequence[Mapping[str, Any]], column: str) -> float | None:
    vals = [finite(r.get(column)) for r in rows]
    return None if any(v is None for v in vals) or not vals else float(np.mean([v for v in vals if v is not None]))


def _library_cue(dl: Delivery, library: Mapping[str, tuple[Cue, ...]]) -> Cue:
    cue = next((c for c in library.get(dl.fix, ()) if c.id == dl.cue_id), None)
    if cue is None:
        raise CuesError(f"cue {dl.cue_id} is not a wording of {dl.fix} in the library")
    if cue.hash != dl.cue_hash:
        raise CuesError(f"cue {dl.cue_id}: the logged words (hash {dl.cue_hash}) are not the library's words "
                        f"(hash {cue.hash}); the wording changed after it was said")
    return cue


def rows_from_table(table: HitTable, deliveries: Sequence[Delivery], k: int = K_HITS,
                    library: Mapping[str, tuple[Cue, ...]] = LIBRARY) -> tuple[list[CueRow], list[dict[str, Any]]]:
    """(usable cue rows, every delivery with why it is or isn't usable). A delivery is usable when the hit table
    has k usable hits (clean drives with the metric) before it and k after it inside its own block, and neither
    window reaches into the previous or next cue's windows in that block. A blind trial session is refused."""
    if role_of(str(table.session)) == "trial" or any(TRIAL_BLOCK.fullmatch(str(r.get("block")).strip())
                                                     for r in table.rows):
        raise CuesError(f"{table.session} is a blind trial session: this report never reads it")
    label = MOCK if table.mock else MEASURED
    order = sorted(deliveries, key=lambda d: (d.player, d.block, d.hit_no))
    out: list[CueRow] = []
    status: list[dict[str, Any]] = []
    usable: dict[str, list[dict[str, Any]]] = {}
    for i, dl in enumerate(order):
        why = ""
        try:
            column, direction = target(dl.fix)
            _library_cue(dl, library)
        except CuesError as exc:
            status.append({"delivery": dl.__dict__, "usable": False, "why": str(exc)})
            continue
        if dl.player != table.player:
            why = f"player {dl.player} is not this table's player ({table.player})"
        if column not in usable:
            usable[column] = usable_hits(table.rows, column)
        hits = [r for r in usable[column] if str(r.get("block")) == dl.block]
        hits.sort(key=lambda r: int(r.get("hit_no") or 0))
        prev_no = max((d.hit_no for d in order[:i] if d.player == dl.player and d.block == dl.block), default=None)
        next_no = min((d.hit_no for d in order[i + 1:] if d.player == dl.player and d.block == dl.block),
                      default=None)
        before = [r for r in hits if int(r["hit_no"]) < dl.hit_no][-k:]
        after = [r for r in hits if int(r["hit_no"]) >= dl.hit_no][:k]
        if not why and (len(before) < k or len(after) < k):
            why = f"only {len(before)} usable hits before and {len(after)} after in block {dl.block}; {k} needed"
        prev_after = [r for r in hits if int(r["hit_no"]) >= prev_no][:k] if prev_no is not None else []
        if not why and prev_no is not None and (not prev_after or
                                                int(before[0]["hit_no"]) <= int(prev_after[-1]["hit_no"])):
            why = "its before window reaches into the previous cue's after window"
        if not why and next_no is not None and int(after[-1]["hit_no"]) >= next_no:
            why = "its after window reaches past the next cue"
        if why:
            status.append({"delivery": dl.__dict__, "usable": False, "why": why})
            continue
        row = CueRow(player=dl.player, session=table.session, block=dl.block, fix=dl.fix, cue_id=dl.cue_id,
                     cue_hash=dl.cue_hash, delivery=dl.delivery, metric=column, direction=direction, k=k,
                     before=float(np.mean([finite(r[column]) for r in before])),
                     after=float(np.mean([finite(r[column]) for r in after])), label=label, hit_no=dl.hit_no,
                     propensity=dl.propensity, policy=dl.policy, outcome_before=_mean_or_none(before, OUTCOME),
                     outcome_after=_mean_or_none(after, OUTCOME))
        out.append(row)
        status.append({"delivery": dl.__dict__, "usable": True, "why": ""})
    return out, status


def swing_scale(values: np.ndarray, blocks: np.ndarray) -> float:
    """The metric's hit-to-hit sd: the pooled within-block sd of usable hits (one formula for real and MOCK)."""
    values, blocks = np.asarray(values, float), np.asarray(blocks)
    ss, dof = 0.0, 0
    for b in np.unique(blocks):
        v = values[blocks == b]
        if len(v) >= 2:
            ss += float(((v - v.mean()) ** 2).sum())
            dof += len(v) - 1
    if dof < 1 or ss <= 0.0:
        raise CuesError("the metric's hit-to-hit spread needs at least two usable hits in one block")
    return math.sqrt(ss / dof)


def table_scale(table: HitTable, column: str) -> float:
    """swing_scale of one column over a hit table's usable hits."""
    rows = usable_hits(table.rows, column)
    return swing_scale(np.array([finite(r[column]) for r in rows]), np.array([str(r.get("block")) for r in rows]))


__all__ = ["CueRow", "DELIVERIES", "Delivery", "OUTCOME", "delivery_from_dict", "response", "rows_from_table",
           "swing_scale", "table_scale", "usable_hits"]
