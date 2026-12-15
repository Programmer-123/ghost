"""The combine's MOCK world: made-up players running every drill, so the board can be tested and shown. Owner: aryan.

Every run it makes is labelled MOCK and every number in it is made up. A drill card's `mock` block gives each
measure's level and how much it varies between players, between days and between reps; those numbers exist only
for this world and are never a benchmark.

Each player has one ability for the drill (shared across its measures with weight RHO, the rest their own); a run
adds a day effect, and each rep adds rep noise. With `learn`, a player's reps after a cue move their main measure
by their own learning effect (in ability units), so the coachability score can be checked against the truth.
`truth` keeps every player's true level per measure (higher always = better), only for the tests.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any

import numpy as np

from combine.drills import Drill, Measure
from combine.runs import SCHEMA

RHO = 0.6  # how much a drill's measures share one ability
START = date(2026, 12, 1)
CONDITION_DEFAULT = "mock"


@dataclass
class World:
    """MOCK runs for one drill and the truth behind them."""

    drill: Drill
    runs: list[dict[str, Any]] = field(default_factory=list)
    truth: dict[str, dict[str, float]] = field(default_factory=dict)  # player -> measure -> level (higher better)
    learning: dict[str, float] = field(default_factory=dict)  # player -> true learning effect (ability units)


def _rep_values(m: Measure, z: float, day: float, n: int, rng: np.random.Generator) -> np.ndarray:
    """n reps of one measure for a player of level z (higher = better) on a day with effect `day`."""
    k = m.mock
    sign = 1.0 if m.better == "higher" else -1.0
    if m.kind == "rate":
        logit = math.log(k["p_mean"] / (1 - k["p_mean"])) + k["logit_sd_between"] * z + k["logit_sd_day"] * day
        return (rng.random(n) < 1.0 / (1.0 + math.exp(-logit))).astype(float)
    if m.kind == "spread":
        sd = max(0.05 * k["mean"], k["mean"] - k["sd_between"] * z + k["sd_day"] * day)
        return rng.normal(k["centre"], sd, n)
    level = k["mean"] + sign * k["sd_between"] * z + k["sd_day"] * day
    vals = rng.normal(level, k["sd_rep"], n)
    return np.maximum(vals, 0.0) if k["mean"] > 0 else vals


def make(drill: Drill, players: int = 40, retest: int = 30, seed: int = 0, learn: int = 0,
         rep_noise: float = 1.0, code_start: int = 1) -> World:
    """MOCK runs: `players` players run the drill once, the first `retest` of them twice (a week apart). The first
    `learn` of the retested players take a cue in run 2 and play after reps. rep_noise scales every rep noise
    (and a rate's day noise), to make a drill that is not repeatable."""
    rng = np.random.default_rng(seed)
    w = World(drill)
    fps = max([drill.fps_min] + [m.fps_min for m in drill.measures])
    conds = {k: CONDITION_DEFAULT for k in drill.split_by}
    main = drill.main
    for i in range(players):
        code = f"P{code_start + i:03d}"
        a = rng.normal()
        z = {m.id: RHO * a + math.sqrt(1 - RHO ** 2) * rng.normal() for m in drill.measures}
        w.truth[code] = dict(z)
        gain = float(rng.normal(0.5, 0.4)) if drill.coachability else 0.0
        w.learning[code] = gain
        n_runs = 2 if i < retest else 1
        for r in range(1, n_runs + 1):
            day = {m.id: rng.normal() for m in drill.measures}
            reps = []
            t = 0.0
            cols = {}
            for m in drill.measures:
                scale = rep_noise
                mm = m if scale == 1.0 else _noisier(m, scale)
                cols[m.id] = _rep_values(mm, z[m.id], day[m.id], drill.reps, rng)
            for j in range(drill.reps):
                t += float(rng.uniform(4.0, 9.0))
                reps.append({"rep": j + 1, "t_s": round(t, 2), "block": "test",
                             "values": {mid: _round(m_kind(drill, mid), v[j]) for mid, v in cols.items()}})
            cue = None
            if r == 2 and i < learn and drill.coachability:
                cue = {"text": "MOCK cue: one change from the player's own best runs"}
                for blk in reps:
                    blk["block"] = "before"
                n_after = max(5, drill.reps // 2)
                after = _rep_values(main if rep_noise == 1.0 else _noisier(main, rep_noise),
                                    z[main.id] + gain, day[main.id], n_after, rng)
                for j in range(n_after):
                    t += float(rng.uniform(4.0, 9.0))
                    reps.append({"rep": drill.reps + j + 1, "t_s": round(t, 2), "block": "after",
                                 "values": {main.id: _round(main.kind, after[j])}})
            w.runs.append({"schema": SCHEMA, "player": code, "drill": drill.id, "run": r,
                           "date": (START + timedelta(days=7 * (r - 1) + int(rng.integers(0, 3)))).isoformat(),
                           "label": "MOCK", "adult_checked_by": "MOCK (made-up player)",
                           "capture": {"fps": fps, "single_take": True, "placement": "GO", "kit": list(drill.kit),
                                       "conditions": dict(conds), "source": "combine.sim (MOCK)"},
                           "cue": cue, "reps": reps})
    return w


def m_kind(drill: Drill, mid: str) -> str:
    return drill.measure(mid).kind


def _round(kind: str, v: float) -> float | int:
    return int(v) if kind == "rate" else round(float(v), 4)


def _noisier(m: Measure, scale: float) -> Measure:
    k = dict(m.mock)
    if m.kind == "rate":
        k["logit_sd_day"] *= scale
        k["logit_sd_between"] /= scale
    elif m.kind == "spread":
        k["sd_day"] *= scale
    else:
        k["sd_rep"] *= scale
        k["sd_day"] *= scale
    return Measure(**{**m.__dict__, "mock": k})


def consent_records(codes: list[str], without: int = 2) -> dict[str, dict[str, Any]]:
    """MOCK consent records: every code ticks show_others except the last `without`, which tick report only."""
    out = {}
    for i, c in enumerate(codes):
        tiers = ["report"] if i >= len(codes) - without else ["report", "show_others"]
        out[c] = {"schema": "ghost-consent-v1", "player": c, "date": START.isoformat(), "tiers": tiers,
                  "taken_by": "MOCK"}
    return out


BROKEN = ("P990", "P991")


def broken_runs(drill: Drill, base: dict[str, Any]) -> list[dict[str, Any]]:
    """Two MOCK runs that fail the check, to show the board's left-out list: an edited clip and too few reps."""
    a = {**base, "player": BROKEN[0], "run": 1, "capture": {**base["capture"], "single_take": False}}
    b = {**base, "player": BROKEN[1], "run": 1, "reps": base["reps"][: max(1, drill.reps // 2)]}
    return [a, b]


__all__ = ["BROKEN", "RHO", "World", "broken_runs", "consent_records", "make"]
