"""Watch-first contact timing for the overhead (badminton.md: the racket-wrist watch is the main sensor). Owner: aryan.

Each strike in the session file may give a contact time per source (watch, sound, video). The watch is read first:
its contact (the pronation reversal and the shock) sets the strike's time, and sound and video only confirm it. A
source agrees when it is within one watch sample of the chosen time (TOL_S, ASSUMED: 100 Hz on a Series 4). With no
watch time the strike falls back to sound, then video, and says so; with none it is untimed and left out of every
timing number. The result is the core's TimedEvent (strike.kernel.contact), which checks the sources; nothing here
measures anything, it only orders and compares the times the file gives.

The watch's own measures (the roll-rate peak and the pronation onset before contact) are timing, not peak rates:
one sample is 10 ms, so a peak 3 to 17 ms before contact is one or two samples away.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from strike.kernel.contact import IMPACT, TimedEvent

ORDER: tuple[str, ...] = ("watch", "sound", "video")  # watch first
WATCH_HZ = 100.0  # ASSUMED: Series 4 motion rate (badminton.md capture)
TOL_S = 1.0 / WATCH_HZ  # one watch sample


@dataclass(frozen=True)
class Timed:
    event: TimedEvent | None  # None: no source gave a time
    by: str | None  # the source that set the time
    fallback: bool  # True when the watch gave no time


def watch_first(times: Mapping[str, Any], label: str, tol_s: float = TOL_S) -> Timed:
    """The strike's contact from its per-source times (module doc)."""
    got = {s: float(times[s]) for s in ORDER if isinstance(times.get(s), (int, float))
           and not isinstance(times.get(s), bool)}
    unknown = sorted(set(times) - set(ORDER))
    if unknown:
        raise ValueError(f"unknown timing sources {unknown}; use {', '.join(ORDER)}")
    if not got:
        return Timed(None, None, True)
    by = next(s for s in ORDER if s in got)
    t0 = got[by]
    looked = tuple(s for s in ORDER if s in got)
    agreed = tuple(s for s in looked if abs(got[s] - t0) <= tol_s + 1e-12) if len(looked) > 1 else ()
    spread = (max(got[s] for s in agreed) - min(got[s] for s in agreed)) if agreed else None
    ev = TimedEvent(kind=IMPACT, time_s=t0, label=label, sources=looked, agreed=agreed, spread_s=spread,
                    detail={"by": by, "times": got})
    return Timed(ev, by, by != "watch")


def summary(timed: list[Timed]) -> dict[str, Any]:
    """Counts for the page: how many strikes each source timed, and how many had every other source agree."""
    out: dict[str, Any] = {"n": len(timed), "untimed": sum(t.event is None for t in timed),
                           "by": {s: sum(t.by == s for t in timed) for s in ORDER},
                           "fallback": sum(t.event is not None and t.fallback for t in timed)}
    checked = [t for t in timed if t.event is not None and len(t.event.sources) > 1]
    out["checked"] = len(checked)
    out["all_agree"] = sum(set(t.event.agreed) == set(t.event.sources) for t in checked if t.event)
    out["disagree"] = {s: sum(s in t.event.sources and s not in t.event.agreed for t in checked if t.event)
                       for s in ORDER}
    return out


__all__ = ["ORDER", "TOL_S", "Timed", "WATCH_HZ", "summary", "watch_first"]
