"""Made-up MOCK hit tables in the coach fixture's shape, for the command-line tests. Owner: aryan."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import numpy as np

from coach.hits import MOCK_FIXTURE


def write_table(path: Path, session: str, rows: list[dict[str, Any]]) -> Path:
    """A MOCK hit table: each row is the fixture's first row with the given columns changed."""
    fx = json.loads(MOCK_FIXTURE.read_text(encoding="utf-8"))
    tpl = fx["rows"][0]
    info = dict(fx["session"], session=session)
    out = []
    for i, r in enumerate(rows, 1):
        row = copy.deepcopy(tpl)
        row.update(hit_id=f"{session}-{i:04d}", session=session, hit_no=i, clean=True, event="drive")
        row.update(r)
        out.append(row)
    path.write_text(json.dumps({"label": "MOCK", "note": "made up for fixpolicy tests", "session": info,
                                "rows": out}), encoding="utf-8")
    return path


def pace_rows(n: int, seed: int, block: str = "normal") -> list[dict[str, Any]]:
    """Drives where a bigger backswing (heading_change_deg) goes with more ball speed, all MOCK."""
    rng = np.random.default_rng(seed)
    arc = rng.normal(100, 10, n)
    speed = 40 + 0.15 * (arc - 100) + rng.normal(0, 1.2, n)
    return [{"heading_change_deg": float(a), "speed_launch_mps": float(s), "block": block} for a, s in zip(arc, speed)]


def ab_rows(plan: dict[str, Any], seed: int, gain_mps: float) -> list[dict[str, Any]]:
    """An A/B session played to the plan: B blocks get gain_mps more ball speed and the planned arc change."""
    rng = np.random.default_rng(seed)
    rows = []
    change = plan["tweak"]["change"]
    for b in plan["blocks"]:
        for _ in range(b["drives"]):
            is_b = b["arm"] == "B"
            rows.append({"block": b["block"], "heading_change_deg": float(100 + (change if is_b else 0)
                                                                          + rng.normal(0, 5)),
                         "speed_launch_mps": float(40 + (gain_mps if is_b else 0) + rng.normal(0, 1.2))})
    return rows
