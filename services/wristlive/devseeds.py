"""Re-run the finder's scoring on the development seeds it was settled on (added after the review). Owner: aryan.

    python -m wristlive.devseeds            # from services/; MOCK, report only, writes nothing

For each development seed (plan.DEV_SEEDS, which validate never uses) it simulates one MAIN stream and one SOFT
stream and runs the finder over each, then prints how many hits it found within 100 ms, how many of all hits it
timed within 10 ms, and its spare fires. These are the numbers the rule's thresholds were chosen on before the
design commit a89ce05. Git cannot show that order; this command only shows that the numbers come back.
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from wristlive import finder as fd
from wristlive import plan as pl
from wristlive import worlds


def score(world: worlds.World, seeds: tuple[int, ...]) -> dict[str, int]:
    found = within = hits = spare = non = 0
    for seed in seeds:
        s = worlds.simulate_stream(seed, world)
        fires = fd.find(s.gyro, s.acc_g)
        ft = np.array([float(np.interp(f.contact_ms / 10.0, np.arange(s.t.size), s.t)) for f in fires])
        m = fd.match(ft, np.array([e.t_s for e in s.hits]), pl.TOLERANCE_MS)
        e = m.errors_ms()
        found += e.size
        within += int((np.abs(e) <= pl.L2_WITHIN_MS).sum())
        hits += len(s.hits)
        spare += len(m.spare)
        non += len(s.non_hits)
    return {"found": found, "within": within, "hits": hits, "spare": spare, "non_hits": non}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m wristlive.devseeds", description=__doc__.splitlines()[0])
    ap.add_argument("--first", type=int, default=len(pl.DEV_SEEDS), help="only the first N development seeds")
    args = ap.parse_args(argv)
    seeds = pl.DEV_SEEDS[:max(1, min(args.first, len(pl.DEV_SEEDS)))]
    t0 = time.perf_counter()
    print(f"wristlive devseeds: MOCK, report only; seeds {seeds[0]}-{seeds[-1]} ({len(seeds)})")
    for world in (worlds.MAIN, worlds.SOFT):
        r = score(world, seeds)
        print(f"{world.name:<10} found {r['found']} of {r['hits']} within 100 ms; within 10 ms "
              f"{r['within'] / r['hits']:.2%} ({r['within']} of {r['hits']}); spare fires {r['spare']} "
              f"(planted non-hits {r['non_hits']})")
    print(f"done in {time.perf_counter() - t0:.0f} s; exit 0")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
