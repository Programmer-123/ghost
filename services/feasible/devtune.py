"""The sweep that fixed the filter and the margin, on development seeds validate never uses. Owner: aryan.

    python -m feasible.devtune

Development seeds start at DEV_BASE (900000); validate's seed sets start at 100000 and step by 100000, so set k
would need k = 8 to reach them. The quantile (0.95), the stretch share (10%) and the minimum swings (10) were fixed
before the sweep and are not swept. The rule that picks the setting was fixed before the sweep too: the setting
whose worst distance above its bar, over F1a, F1b, F2a and F2b with and without the ASSUMED noise, is largest.
It prints DEV, never PASS or FAIL. Every number is MOCK.
"""

from __future__ import annotations

import sys
import time

from feasible import validate as v
from feasible.core import DEV_BASE, REPORT_ONLY_LINE
from feasible.core import DEV_FILTERS_MS as FILTERS_MS
from feasible.core import DEV_MARGINS as MARGINS

DEV_SIZES = v.Sizes(players=4, learn=20, held=10, f1=6, f1_tries=20, fixes=6, mismatch=0, mirror=0, f4=0)
BARS = {"1a": v.F1_SHARE, "1b": v.F1_BINDING, "2a": v.F2_SHARE, "2b": v.F2_SHARE}


def sweep(sizes: v.Sizes = DEV_SIZES, filters=FILTERS_MS, margins=MARGINS, say=print) -> tuple[float, float]:
    best, best_gap = (filters[0], margins[0]), -float("inf")
    for f in filters:
        for m in margins:
            tune = v.Tuning(length_ms=f, margin=m)
            runs = [v.run_player(DEV_BASE + 10 * i, sizes, tune=tune) for i in range(sizes.players)]
            gaps, cells = [], []
            for key in ("clean", "noisy"):
                for c in v.bar_checks(v.gather([v.registered_view(r) for r in runs], key), key, "", smoke=True):
                    tag = c.id[-2:]
                    s = c.numbers.get("share", float("nan"))
                    gaps.append(s - BARS[tag] if s == s else -1.0)
                    cells.append(f"{key[0]}{tag} {100 * s:.0f}%")
            worst = min(gaps)
            say(f"DEV [MOCK] filter {f:g} ms, margin {100 * m:g}%: " + ", ".join(cells) + f"; worst {100 * worst:+.1f}")
            if worst > best_gap:
                best, best_gap = (f, m), worst
    say(f"DEV chosen: filter {best[0]:g} ms, margin {100 * best[1]:g}% (worst distance above a bar "
        f"{100 * best_gap:+.1f} points)")
    return best


def main(argv: list[str] | None = None) -> int:
    t0 = time.perf_counter()
    print("feasible.devtune: development seeds only, every number MOCK, nothing here is a result. " + REPORT_ONLY_LINE)
    sweep(say=lambda s: print(s, flush=True))
    print(f"done in {time.perf_counter() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
