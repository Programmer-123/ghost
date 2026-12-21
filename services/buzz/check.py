"""The bench check: when does a buzz really start, how long does it last, how hard does it shake the watch? Owner: aryan.

Before the court test the watch lies strapped to a still forearm on a table and "Buzz check" plays each kind of
buzz CHECKS times in a shuffled order. Apple gives no figure for the wait between asking for a buzz and feeling it, so
this measures it: for each buzz, the first and the last sample in the 0.8 s after the call that stand clear of the
stillness just before it. At 100 samples a second that is good to about 10 ms.

    python -m buzz.check <GCW_..._buzzcheck_watch folder or .zip>

The start-to-end span of the kind used on court goes into the report (buzz.report --check), where it says which
buzzes could still have been shaking the watch at contact.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from buzz.trials import BuzzError, Motion, Recording, load

BEFORE_S = 0.25  # the stillness each buzz is judged against
AFTER_S = 0.8
CLEAR = 6.0  # times the usual wobble before the buzz
FLOOR_G = 0.01  # and never less than this
MOVED_G = 0.05  # a wobble this big before the buzz: the arm was not still


@dataclass(frozen=True)
class Kind:
    haptic: str
    plays: int
    felt: int  # plays that show in the motion
    start_ms: float  # median, call to first shake
    end_ms: float  # median, call to last shake
    window_s: tuple[float, float]  # earliest start and latest end seen
    shake_g: float  # median of the largest shake


def one(m: Motion, called: float) -> tuple[float, float, float] | None:
    """(start s, end s, largest shake g) of one buzz after its call, or None when nothing stands clear."""
    a, c, b = np.searchsorted(m.t, [called - BEFORE_S, called, called + AFTER_S])
    if c - a < 10 or b - c < 10:
        return None
    rest = m.s[a:c].mean(axis=0)
    wobble = np.linalg.norm(m.s[a:c] - rest, axis=1)
    if np.median(wobble) > MOVED_G:
        return None
    off = np.linalg.norm(m.s[c:b] - rest, axis=1)
    hit = np.flatnonzero(off > max(FLOOR_G, CLEAR * float(np.median(wobble))))
    if not hit.size:
        return None
    return float(m.t[c + hit[0]] - called), float(m.t[c + hit[-1]] - called), float(off.max())


def kinds(rec: Recording) -> list[Kind]:
    out = []
    for name in dict.fromkeys(c["haptic"] for c in rec.checks):
        calls = [c["called_s"] for c in rec.checks if c["haptic"] == name]
        got = [g for g in (one(rec.motion, t) for t in calls) if g]
        if not got:
            out.append(Kind(name, len(calls), 0, np.nan, np.nan, (np.nan, np.nan), np.nan))
            continue
        start, end, size = np.array(got).T
        out.append(Kind(name, len(calls), len(got), 1000 * float(np.median(start)), 1000 * float(np.median(end)),
                        (float(start.min()), float(end.max())), float(np.median(size))))
    return out


def shake_window(rec: Recording, haptic: str) -> tuple[float, float]:
    """When this kind of buzz can be shaking the watch, in seconds after the call."""
    for k in kinds(rec):
        if k.haptic == haptic and k.felt:
            return k.window_s
    raise BuzzError(f"{rec.id}: the bench check has no usable {haptic!r} buzz")


def lines(rec: Recording) -> list[str]:
    if not rec.checks:
        raise BuzzError(f"{rec.id}: this is not a bench check (no buzzes under 'checks')")
    out = [f"{rec.label}: bench check {rec.id}"]
    for k in kinds(rec):
        if not k.felt:
            out.append(f"  {k.haptic}: played {k.plays} times, none of them shows in the motion. Was the arm still?")
            continue
        out.append(f"  {k.haptic}: {k.felt} of {k.plays} show. Starts {k.start_ms:.0f} ms after the call, over by "
                   f"{k.end_ms:.0f} ms, shakes the watch by {k.shake_g:.2f} g.")
    return out


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m buzz.check", description=__doc__.split("\n")[0])
    ap.add_argument("recording", help="the bench check's watch folder or .zip")
    try:
        print("\n".join(lines(load(ap.parse_args(argv).recording))))
    except BuzzError as e:
        print(e, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
