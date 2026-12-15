"""python -m equiplab.validate: the verdict rule on made-up players. Every rate it prints is MOCK. Owner: aryan.

The made-up players are equiplab.mock's (mock.session, in memory), each a full session played to a MOCK plan,
scored by the same analysis.analyse the score command runs. The bars, fixed before the first run:

- V1 to V6, no real difference between the kits: a false call ("A is better" or "B is better") in at most 5% of
  players. V1 squash pace; V2 tennis pace; V3 squash pace with the player tiring over the session; V4 squash pace
  with a big block-to-block drift; V5 tennis zone rate; V6 squash consistency.
- V7, kit B really adds one shot SD of pace: the wrong kit ("A is better") called in at most 1% of players; how
  often B is called is printed (REPORT).
- V8, kit B adds half a shot SD, the plan's smallest effect worth calling: how often B is called (REPORT). The
  gate's 80% is for a shot-level test; the block test over 8 blocks is coarser, and this row says how much.
- V9, the same shots in 12 blocks of 12: false calls at most 5% with no difference, and V8's power (REPORT).
- V10, kit B adds exactly the noise floor worked out from the made-up player's true block-to-block spread: the
  floor says the plan calls a difference that big 4 times in 5, so B must be called in 70% to 90% of players.

Rows end PASS or FAIL against their bar, or REPORT when there is none. Every number is printed, never typed.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from collections import Counter
from typing import Any

import numpy as np

from equiplab import analysis, mock, stats

REPS = 1000


def _rate(k: int, n: int) -> str:
    """k of n with its 95% Wilson interval."""
    p, z = k / n, 1.96
    mid = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return f"{k}/{n} = {100 * p:.1f}% (95% {100 * max(0, mid - half):.1f} to {100 * min(1, mid + half):.1f}%)"


def batch(sport: str, goal: str, effect: float, reps: int, seed: int, n_blocks: int = 8,
          per_block: int | None = None, **kw: Any) -> dict[str, Any]:
    """reps made-up players: the verdict kinds, the mean noise floor and how often order was flagged."""
    plan = mock.make_plan(sport, goal=goal, n_blocks=n_blocks, per_block=per_block)
    rng = np.random.default_rng(seed)
    kinds: Counter[str] = Counter()
    floors, flagged = [], 0
    for _ in range(reps):
        res = analysis.analyse(plan, mock.session(plan, effect, rng, **kw), goal)
        kinds[res["kind"]] += 1
        if res.get("floor"):
            floors.append(res["floor"]["floor"] * analysis.GOALS[goal].factor)
        flagged += bool((res.get("checks") or {}).get("order_explains"))
    return {"kinds": kinds, "floor": float(np.mean(floors)) if floors else float("nan"), "flagged": flagged,
            "plan": plan}


def _row(tag: str, text: str, verdict: str) -> bool:
    print(f"{tag} {text} [{verdict}] MOCK")
    return verdict != "FAIL"


def _shares(r: dict[str, Any], reps: int) -> str:
    k = r["kinds"]
    return (f"B {k['B']}, A {k['A']}, no difference {k['none']}, not enough shots {k['more']} of {reps}")


def run(reps: int = REPS) -> bool:
    t0 = time.time()
    ok = True
    print("equiplab.validate: made-up players (equiplab.mock), every rate MOCK; the rule's thresholds ASSUMED.")
    print(f"Noise floor for 4 and 4 blocks: {stats.floor_multiplier(4, 4):.2f} block SDs by simulating the block test; "
          f"the normal formula says {stats.FLOOR_K * math.sqrt(0.5):.2f}.")
    sd = {s: mock.PACE[s][1] for s in ("squash", "tennis")}
    nulls = [("V1", "squash pace", "squash", "pace", {}),
             ("V2", "tennis pace", "tennis", "pace", {}),
             ("V3", "squash pace, tiring 0.15 m/s a block", "squash", "pace", {"drift_per_block": -0.15}),
             ("V4", "squash pace, block drift SD 1.0 m/s", "squash", "pace", {"block_sd": 1.0}),
             ("V5", "tennis zone rate", "tennis", "zone", {}),
             ("V6", "squash consistency", "squash", "consistency", {})]
    for k, (tag, what, sport, goal, kw) in enumerate(nulls):
        r = batch(sport, goal, 0.0, reps, 100 + k, **kw)
        false = r["kinds"]["A"] + r["kinds"]["B"]
        unit = analysis.GOALS[goal].diff_unit
        ok &= _row(tag, f"no difference, {what}: false calls {_rate(false, reps)}",
                   "PASS" if false / reps <= 0.05 else "FAIL")
        _row(tag, f"  verdicts: {_shares(r, reps)}", "REPORT")
        _row(tag, f"  mean noise floor {r['floor']:.2f} {unit} (PREDICTED)", "REPORT")
        if kw.get("drift_per_block"):
            _row(tag, f"  order said to explain the gap {_rate(r['flagged'], reps)}", "REPORT")
    r = batch("squash", "pace", sd["squash"], reps, 200)
    ok &= _row("V7", f"B faster by 1 shot SD, squash pace: A called {_rate(r['kinds']['A'], reps)}",
               "PASS" if r["kinds"]["A"] / reps <= 0.01 else "FAIL")
    _row("V7", f"  B called {_rate(r['kinds']['B'], reps)}", "REPORT")
    _row("V7", f"  verdicts: {_shares(r, reps)}", "REPORT")
    r = batch("tennis", "pace", sd["tennis"], reps, 201)
    ok &= _row("V7", f"B faster by 1 shot SD, tennis pace: A called {_rate(r['kinds']['A'], reps)}",
               "PASS" if r["kinds"]["A"] / reps <= 0.01 else "FAIL")
    _row("V7", f"  B called {_rate(r['kinds']['B'], reps)}", "REPORT")
    r = batch("squash", "pace", 0.5 * sd["squash"], reps, 300)
    _row("V8", f"B faster by 0.5 shot SD, squash pace, 8 blocks of {r['plan']['per_block']}: B called "
               f"{_rate(r['kinds']['B'], reps)}", "REPORT")
    _row("V8", f"  verdicts: {_shares(r, reps)}", "REPORT")
    r0 = batch("squash", "pace", 0.0, reps, 400, n_blocks=12, per_block=12)
    false = r0["kinds"]["A"] + r0["kinds"]["B"]
    ok &= _row("V9", f"no difference, squash pace, 12 blocks of 12: false calls {_rate(false, reps)}",
               "PASS" if false / reps <= 0.05 else "FAIL")
    r = batch("squash", "pace", 0.5 * sd["squash"], reps, 401, n_blocks=12, per_block=12)
    _row("V9", f"B faster by 0.5 shot SD, 12 blocks of 12: B called {_rate(r['kinds']['B'], reps)}", "REPORT")
    _row("V9", f"  verdicts: {_shares(r, reps)}", "REPORT")
    for k, sport in enumerate(("squash", "tennis")):
        _, shot_sd, block_sd = mock.PACE[sport]
        m = mock.make_plan(sport)["per_block"]
        floor = stats.floor_multiplier(4, 4) * math.sqrt(block_sd ** 2 + shot_sd ** 2 / m)
        r = batch(sport, "pace", floor, reps, 500 + k)
        rate = r["kinds"]["B"] / reps
        ok &= _row("V10", f"B faster by the true noise floor, {sport} pace ({floor:.2f} m/s): B called "
                          f"{_rate(r['kinds']['B'], reps)}", "PASS" if 0.70 <= rate <= 0.90 else "FAIL")
        _row("V10", f"  mean noise floor the players' own sessions gave {r['floor']:.2f} m/s (PREDICTED)", "REPORT")
    print(f"{'ALL PASS' if ok else 'SOME FAIL'} ({time.time() - t0:.0f} s, {reps} players per row)")
    return ok


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m equiplab.validate")
    ap.add_argument("--reps", type=int, default=REPS)
    a = ap.parse_args(argv)
    return 0 if run(a.reps) else 1


if __name__ == "__main__":
    sys.exit(main())
