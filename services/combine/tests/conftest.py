"""Shared fixtures: the drill cards, and a helper that makes a valid run for any drill (MOCK). Owner: aryan."""

from __future__ import annotations

import copy
from typing import Any

import pytest

from combine import drills as dr
from combine import runs


@pytest.fixture(scope="session")
def drills() -> dict[str, dr.Drill]:
    return dr.load()


def make_run(drill: dr.Drill, player: str = "P01", run: int = 1, value: float = 1.0, n: int | None = None,
             label: str = "MOCK", **capture: Any) -> dict[str, Any]:
    """A run that counts: n reps (the drill's reps by default), every measure given, rates alternating 1 and 0."""
    r = runs.template(drill, player, label)
    r["run"] = run
    r["date"] = "2026-12-20"
    r["adult_checked_by"] = "aryan"
    r["capture"]["fps"] = max([drill.fps_min] + [m.fps_min for m in drill.measures])
    r["capture"]["conditions"] = {k: "sidearm" for k in drill.split_by}
    r["capture"].update(capture)
    n = drill.reps if n is None else n
    r["reps"] = []
    for i in range(n):
        vals = {m.id: (i % 2 if m.kind == "rate" else value + 0.01 * i) for m in drill.measures}
        r["reps"].append({"rep": i + 1, "t_s": float(i), "block": "test", "values": vals})
    return copy.deepcopy(r)


@pytest.fixture()
def run_of():
    return make_run
