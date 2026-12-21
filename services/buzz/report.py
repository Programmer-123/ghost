"""The buzz test's answer, in plain words. Owner: aryan.

    python -m buzz.report <..._watch folder or .zip> [more ...] [--check <bench check folder or .zip>]

Give it every recording of the test, every time: leaving one out changes the question. Before 200 swings it says how
many there are and compares nothing. The rule is in plan.py and the arithmetic in analyse.py.
"""

from __future__ import annotations

import argparse
import sys
from typing import Sequence

from buzz import check
from buzz.analyse import DROP, KEEP, SHAKE_S, UNSURE, WAIT, Effect, Result, analyse, p_text
from buzz.plan import AFTER, EARLY, LATE, PRIMARY, SILENT
from buzz.trials import BuzzError, Recording, load

TITLE = {
    KEEP: "KEEP GOING: a buzz changes the swing",
    DROP: "DROP IT: no change the test can see",
    WAIT: "NOT ENOUGH YET",
    UNSURE: "CAN'T TELL: it may be the watch shaking",
}
NAMES = {EARLY: "in-time", SILENT: "silent", LATE: "too-late"}


def _num(x: float, unit: str) -> str:
    return f"{x:+.1f} {unit}" if abs(x) < 100 else f"{x:+.0f} {unit}"


def _effect(e: Effect, kind: str) -> str:
    what, unit = {**PRIMARY, **AFTER}[e.name]
    return (f"  {what}: silent {e.silent_mean:.1f} {unit}; {kind} buzz {_num(e.diff, unit)} "
            f"(95% range {_num(e.low, unit)} to {_num(e.high, unit)}), {p_text(e.p)}, "
            f"could have caught {e.smallest:.1f} {unit}")


def lines(recs: Sequence[Recording], res: Result, shake_s: tuple[float, float], checked: bool) -> list[str]:
    label = "MOCK" if any(r.label == "MOCK" for r in recs) else "MEASURED"
    out = [f"{label}: {TITLE[res.verdict]}", res.why, ""]
    for r in recs:
        out.append(f"{r.id}: {len(r.swings)} swings after learning from {r.learn_hits}, buzz type {r.haptic}")
        out += [f"  note: {n}" for n in r.notes]
    out.append("Swings with a contact: " + ", ".join(f"{NAMES[a]} {n}" for a, n in res.counts.items()))
    out.append("Racket back but no contact: "
               + ", ".join(f"{NAMES[a]} {m} of {n}" for a, (m, n) in res.missed.items()))
    if res.verdict == WAIT:
        return out
    for a in (EARLY, LATE):
        lo, mid, hi = res.lead_ms[a]
        out.append(f"The {NAMES[a]} buzz was called {mid:.0f} ms before contact (most between {lo:.0f} and {hi:.0f})")
    source = "from the bench check" if checked else "ASSUMED, no bench check given"
    out += [f"A buzz can shake the watch {1000 * shake_s[0]:.0f} to {1000 * shake_s[1]:.0f} ms after the call ({source}): "
            f"{100 * res.overlap:.0f}% of the in-time buzzes could reach the numbers below", "",
            f"In time against silent, the question ({p_text(res.p)} for all five together):"]
    out += [_effect(e, "in-time") for e in res.primary]
    out += ["", f"Too late against silent, the sensor check ({p_text(res.late_p)}):"]
    out += [_effect(e, "too-late") for e in res.late + res.after]
    out += ["", "All of this is from the watch alone. It can't say whether the shot was better, only whether the swing "
            "was different."]
    return out


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m buzz.report", description=__doc__.split("\n")[0])
    ap.add_argument("recordings", nargs="+", help="every buzz test recording: watch folders or .zip files")
    ap.add_argument("--check", help="the bench check recording")
    args = ap.parse_args(argv)
    try:
        recs = [load(p) for p in args.recordings]
        for r in recs:
            if r.checks:
                raise BuzzError(f"{r.id}: this is the bench check. Pass it with --check.")
        if len({r.id for r in recs}) < len(recs):
            raise BuzzError("The same recording was given twice")
        haptics = {r.haptic for r in recs}
        if len(haptics) > 1:
            raise BuzzError(f"These recordings used different buzz types ({', '.join(sorted(haptics))}). Keep to one.")
        shake = check.shake_window(load(args.check), haptics.pop()) if args.check else SHAKE_S
    except BuzzError as e:
        print(e, file=sys.stderr)
        return 1
    res = analyse([s for r in recs for s in r.swings], shake)
    print("\n".join(lines(recs, res, shake, bool(args.check))))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
