"""Reading sessions and turning each drive into an outcome score (higher is better). Owner: aryan.

A session is named on the command line as one of:

- "mock": the coach's MOCK hit table (services/coach/tests/fixtures/mock_hits.json);
- a .json file in that fixture's shape (MOCK);
- a processed session folder holding hits.parquet (data/processed/sessions/<session>), read with
  coach.hits.load_table, so only the session's own player's rows are read.

Only clean drives count (event "drive", clean true), as in the report. The outcomes (each a score where higher is
better, so better and worse halves always read the same way):

- miss: minus the distance from the target on the front wall (miss_m), in cm. What pick ranks by.
- pace: ball speed off the racket (speed_launch_mps).
- margin: clearance over the tin, wall_y_m less TIN_TOP_M (ASSUMED 0.48 m, the standard tin's top). Higher on
  the wall is safer from the tin; it does not punish a drive that is too high (the miss does).
- timing: minus the side error on the front wall, |wall_x_m less the target's distance from the side wall|, in cm.
  An ASSUMED proxy: early or late contact shows mostly as the ball going wide or in.
- depth: the first bounce's distance from the front wall, read only from the session's shotq/labels.json
  (outcome.bounce_y_m), when shotq ran with bounces. Never guessed.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from coach.hits import HitTable, HitTableError, finite, load_mock, load_table

TIN_TOP_M = 0.48  # ASSUMED: the top of a standard squash tin
GOALS = ("pace", "margin", "timing", "depth")
OUTCOME_WORDS = {
    "miss": ("closer to your target on the front wall", "cm"),
    "pace": ("more ball speed", "m/s"),
    "margin": ("more height over the tin", "cm"),
    "timing": ("less side error on the front wall", "cm"),
    "depth": ("deeper first bounce", "cm"),
}


class DataError(ValueError):
    """A session that cannot be read, or sessions that cannot be pooled."""


@dataclass
class SessionData:
    name: str
    mock: bool
    player: str
    source: str
    target_x_m: float | None
    rows: list[dict[str, Any]]  # clean drives, in hit order
    depth_by_hit: dict[str, float] = field(default_factory=dict)
    left_out: int = 0  # drives that were not clean

    @property
    def label(self) -> str:
        return "MOCK" if self.mock else "MEASURED"


def _target_x(table: HitTable) -> float | None:
    try:
        return float(table.geometry.forehand_x(float(table.geometry.target[0])))
    except Exception:  # a geometry without a target: the timing goal then has no outcome
        return None


def _depths(folder: Path | None) -> dict[str, float]:
    if folder is None:
        return {}
    path = folder / "shotq" / "labels.json"
    if not path.is_file():
        return {}
    try:
        lab = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    out = {}
    for s in lab.get("shots") or []:
        v = finite((s.get("outcome") or {}).get("bounce_y_m"))
        if v is not None:
            out[str(s.get("hit_id"))] = v
    return out


def from_table(table: HitTable, folder: Path | None = None) -> SessionData:
    drives = [r for r in table.rows if (r.get("event") or "drive") == "drive"]
    clean = [r for r in drives if r.get("clean")]
    return SessionData(name=table.session, mock=table.mock, player=table.player, source=table.source,
                       target_x_m=_target_x(table), rows=clean, depth_by_hit=_depths(folder),
                       left_out=len(drives) - len(clean))


def load(spec: str, player: str | None = None) -> SessionData:
    if spec == "mock":
        return from_table(load_mock(player=player))
    p = Path(spec).expanduser()
    try:
        if p.is_file() and p.suffix == ".json":
            return from_table(load_mock(p, player=player))
        if p.is_dir() and (p / "hits.parquet").is_file():
            t = load_table(session=p.name, sessions_dir=p.resolve().parent, player=player)
            return from_table(t, p)
    except (HitTableError, KeyError, ValueError) as exc:
        raise DataError(f"{spec}: {exc}") from None
    raise DataError(f"{spec}: not 'mock', a MOCK hit-table .json, or a processed session folder with hits.parquet")


def load_many(specs: list[str], player: str | None = None) -> list[SessionData]:
    out = [load(s, player) for s in specs]
    names = [s.name for s in out]
    if len(set(names)) != len(names):
        raise DataError(f"the same session was given twice: {names}")
    if len({s.player for s in out}) > 1:
        raise DataError(f"sessions of different players cannot be pooled: {sorted({s.player for s in out})}")
    if len({s.mock for s in out}) > 1:
        raise DataError("MOCK and real sessions cannot be pooled")
    return out


def score_fn(goal: str, sess: SessionData) -> Callable[[dict[str, Any]], float | None]:
    """The outcome of one drive for this goal, higher is better, or None when it was not measured."""
    if goal == "miss":
        return lambda r: None if finite(r.get("miss_m")) is None else -100.0 * float(r["miss_m"])
    if goal == "pace":
        return lambda r: finite(r.get("speed_launch_mps"))
    if goal == "margin":
        return lambda r: None if finite(r.get("wall_y_m")) is None else 100.0 * (float(r["wall_y_m"]) - TIN_TOP_M)
    if goal == "timing":
        tx = sess.target_x_m
        if tx is None:
            return lambda r: None
        return lambda r: None if finite(r.get("wall_x_m")) is None else -100.0 * abs(float(r["wall_x_m"]) - tx)
    if goal == "depth":
        depth = sess.depth_by_hit
        return lambda r: None if str(r.get("hit_id")) not in depth else 100.0 * depth[str(r["hit_id"])]
    raise DataError(f"unknown goal {goal!r}: one of miss, {', '.join(GOALS)}")


def stratum(session: str, row: dict[str, Any]) -> str:
    """The group a drive is compared within: its session and its block, so an instructed block ("hit late") or a
    good day cannot fake a difference between better and worse drives."""
    return f"{session}|{row.get('block') or ''}"


def scored(sessions: list[SessionData], goal: str) -> list[tuple[str, dict[str, Any], float]]:
    """(stratum, row, score) for every clean drive whose outcome was measured."""
    out = []
    for s in sessions:
        f = score_fn(goal, s)
        for r in s.rows:
            v = f(r)
            if v is not None and math.isfinite(v):
                out.append((stratum(s.name, r), r, float(v)))
    return out


def why_no_outcome(goal: str) -> str:
    return {"depth": "no first bounce is measured: depth needs shotq run with bounces.json, written into the "
                     "processed session's shotq/labels.json",
            "timing": "no target on the front wall in the session's geometry"}.get(
        goal, f"no drive has the outcome {goal} measured")


__all__ = ["DataError", "GOALS", "OUTCOME_WORDS", "SessionData", "TIN_TOP_M", "from_table", "load", "load_many",
           "score_fn", "scored", "why_no_outcome"]
