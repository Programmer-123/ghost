"""python -m fixpolicy.validate: the fix policy on simulated players. Every rate it prints is MOCK. Owner: aryan.

The cases (simulate.py) and the bars, fixed before the first run:

- V1 a big shared-rule break (contact behind the front foot, planted d = 1.0): called at 80 drives in at least
  80% of players.
- V2 an unusual style (very little shoulder turn, the best drives turn even less, planted d = 0.8): pushed towards
  more turn (the way a population norm would point) in 0% of players, at every size.
- V3 a subtle personal effect (planted d = 0.3): called in at most 30% of players at 200 drives and in 30% to 70%
  at 350 (the gate's own size for d = 0.3 is 2 x ceil(15.7 / 0.09) = 350 drives).
- V4 no effect: any fix at all in at most 5% of players, at 80, 200 and 350 drives.
- V5 level: a simulated advanced player (tight contact, no effect) is treated as advanced in at least 90% at 100
  drives; a player stating "advanced" with a big break is treated as club in at least 90%.
- V6 the A/B plan's test: passes in at most 5% of no-effect A/B sessions; its power at a 0.5 sd effect is printed.

Every number below is printed, never typed. Rows end PASS or FAIL against their bar, or REPORT when there is none.
"""

from __future__ import annotations

import argparse
import math
import sys
import time

import numpy as np

from fixpolicy import experiment, policy, simulate, stats

REPS = 500
AB_REPS = 2000


def _rate(k: int, n: int) -> str:
    """k of n with its 95% Wilson interval."""
    p, z = k / n, 1.96
    mid = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return f"{k}/{n} = {100 * p:.1f}% (95% {100 * max(0, mid - half):.1f} to {100 * min(1, mid + half):.1f}%)"


def _picks(player: simulate.Player, n: int, reps: int, seed: int, stated: str | None = None) -> list[dict]:
    rng = np.random.default_rng(seed)
    return [policy.pick(simulate.drives(player, n, rng), stated) for _ in range(reps)]


def _row(tag: str, text: str, verdict: str) -> bool:
    print(f"{tag} {text} [{verdict}] MOCK")
    return verdict != "FAIL"


def run(reps: int = REPS, ab_reps: int = AB_REPS) -> bool:
    t0 = time.time()
    ok = True
    print("fixpolicy.validate: simulated players, every rate MOCK; thresholds in rules.py and policy.py ASSUMED.")
    print(f"Gate constant: 15.7 written, 2 (z_0.975 + z_0.80)^2 = {stats.gate_k():.3f}.")
    print(f"With the observed d the gate is |d| / SE >= sqrt(15.7 / 2) = {math.sqrt(stats.GATE_K / 2):.2f}.")

    for n in (40, 80, 120):
        res = _picks(simulate.big_break(), n, reps, 100 + n)
        k = sum(r["decision"].get("fix") == "contact_in_front" for r in res)
        bar = "PASS" if (n != 80 or k / reps >= 0.80) else "FAIL"
        ok &= _row("V1", f"big break, {n} drives: called {_rate(k, reps)}",
                   bar if n == 80 else "REPORT")

    for n in (80, 200):
        res = _picks(simulate.unusual_style(), n, reps, 200 + n)
        push = sum(r["decision"].get("fix") == "shoulder_turn" and
                   next(c for c in r["candidates"] if c["key"] == "shoulder_turn")["up"] for r in res)
        own = sum(r["decision"].get("fix") == "shoulder_turn" and
                  not next(c for c in r["candidates"] if c["key"] == "shoulder_turn")["up"] for r in res)
        ok &= _row("V2", f"unusual style, {n} drives: pushed to turn more {_rate(push, reps)}",
                   "PASS" if push == 0 else "FAIL")
        _row("V2", f"unusual style, {n} drives: told to turn less {_rate(own, reps)}",
             "REPORT")

    for n in (100, 200, 350, 500):
        res = _picks(simulate.subtle(), n, reps, 300 + n)
        k = sum(r["decision"].get("fix") == "arm_shape" for r in res)
        p = k / reps
        bar = {200: "PASS" if p <= 0.30 else "FAIL", 350: "PASS" if 0.30 <= p <= 0.70 else "FAIL"}.get(n, "REPORT")
        ok &= _row("V3", f"subtle d=0.3, {n} drives: called {_rate(k, reps)}", bar)

    for n in (80, 200, 350):
        res = _picks(simulate.no_effect(), n, reps, 400 + n)
        k = sum(r["decision"]["kind"] == "fix" for r in res)
        ok &= _row("V4", f"no effect, {n} drives: any fix {_rate(k, reps)}",
                   "PASS" if k / reps <= 0.05 else "FAIL")

    res = _picks(simulate.advanced(), 100, reps, 501)
    k = sum(r["level"]["treated"] == "advanced" for r in res)
    ok &= _row("V5", f"advanced player, 100 drives: treated advanced {_rate(k, reps)}",
               "PASS" if k / reps >= 0.90 else "FAIL")
    res = _picks(simulate.big_break(), 100, reps, 502, stated="advanced")
    k = sum(r["level"]["treated"] == "club" for r in res)
    ok &= _row("V5", f"says advanced, big break, 100: treated club {_rate(k, reps)}",
               "PASS" if k / reps >= 0.90 else "FAIL")

    for eff in (0.0, 0.5):
        rng = np.random.default_rng(600 + int(10 * eff))
        k = 0
        for _ in range(ab_reps):
            rows = simulate.ab_session(eff, rng, start="A" if rng.integers(0, 2) == 0 else "B")
            names = sorted({r["block"] for r in rows}, key=lambda b: [r["block"] for r in rows].index(b))
            means = [float(np.mean([r["score"] for r in rows if r["block"] == b])) for b in names]
            _, p, _ = stats.block_perm_p([b[0] for b in names], means, treated="B")
            k += p <= experiment.PLAN_ALPHA
        if eff == 0:
            ok &= _row("V6", f"A/B, no effect, {2 * experiment.MIN_BLOCKS} blocks of {experiment.BLOCK_DRIVES}: "
                             f"passed {_rate(k, ab_reps)}", "PASS" if k / ab_reps <= 0.05 else "FAIL")
        else:
            _row("V6", f"A/B, effect {eff} sd: passed {_rate(k, ab_reps)}", "REPORT")
    print(f"{'ALL PASS' if ok else 'SOME FAIL'} ({time.time() - t0:.0f} s, {reps} players per row)")
    return ok


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m fixpolicy.validate")
    ap.add_argument("--reps", type=int, default=REPS)
    ap.add_argument("--ab-reps", type=int, default=AB_REPS)
    a = ap.parse_args(argv)
    return 0 if run(a.reps, a.ab_reps) else 1


if __name__ == "__main__":
    sys.exit(main())
