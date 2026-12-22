"""The load ledger: reps per spell, session, day and week per skill, and hard gates that stop the retest loop.
Owner: aryan.

Every count is labelled COUNT. Before each rep the loop asks check(); when it says stop, no more reps of that
skill are asked for that day (or spell). A gate whose limits depend on age asks for the age first: with no age it
stops, and says so. A player older than every band of a gate is outside that gate (it does not apply).

A coach's written plan is never overridden: the ledger only ever stops sooner, so a plan's limit below the gate
wins, and nothing here ever asks for more reps than a plan allows. A plan can't lift a hard gate either: the lower
of the two always stops the loop. "week" is the 7 days ending on the day asked about.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import date, timedelta

from strike.kernel.labels import COUNT, Labelled
from strike.kernel.pack_v2 import LoadGate


@dataclass(frozen=True)
class Rep:
    skill: str
    day: date
    spell: str = ""
    session: str = ""
    count: int = 1


@dataclass(frozen=True)
class Decision:
    """stop: no more reps of this skill now. reasons: why, in plain words. counts: the ledger's numbers."""

    stop: bool
    reasons: tuple[str, ...]
    needs_age: bool = False
    counts: dict[str, Labelled] = field(default_factory=dict)


class LoadLedger:
    """Reps by skill. plan maps (gate id, window) to the coach's own limit, in the gate's unit."""

    def __init__(self, gates: Iterable[LoadGate], plan: Mapping[tuple[str, str], float] | None = None) -> None:
        self.gates = tuple(gates)
        self.plan = dict(plan or {})
        self.reps: list[Rep] = []

    def add(self, skill: str, day: date, spell: str = "", session: str = "", count: int = 1) -> None:
        if count < 0:
            raise ValueError("a rep count can't be negative")
        self.reps.append(Rep(skill, day, spell, session, count))

    def _sum(self, skill: str, day: date, window: str, spell: str, session: str) -> int:
        def keep(r: Rep) -> bool:
            if r.skill != skill:
                return False
            if window == "week":
                return day - timedelta(days=6) <= r.day <= day
            if r.day != day:
                return False
            if window == "spell":
                return r.spell == spell
            if window == "session":
                return r.session == session
            return True  # day
        return sum(r.count for r in self.reps if keep(r))

    def active_days(self, skill: str) -> set[date]:
        return {r.day for r in self.reps if r.skill == skill and r.count > 0}

    def counts(self, skill: str, day: date, spell: str = "", session: str = "") -> dict[str, Labelled]:
        return {w: Labelled(float(self._sum(skill, day, w, spell, session)), "reps", COUNT, "load ledger")
                for w in ("spell", "session", "day", "week")}

    def check(self, skill: str, day: date, spell: str = "", session: str = "", age: int | None = None) -> Decision:
        """May one more rep of this skill be asked for now (on `day`, in this spell and session)?"""
        reasons: list[str] = []
        needs_age = False
        for g in (g for g in self.gates if g.skill == skill):
            if g.needs_age and age is None:
                needs_age = True
                reasons.append(f"{g.id}: ask the player's age first; the limits depend on it ({g.source})")
                continue
            for lim in g.limits:
                cap = lim.max
                if lim.by_age:
                    band = [b for b in lim.by_age if age is not None and b.min_age <= age <= b.max_age]
                    if not band:
                        continue  # outside every band: this limit does not apply
                    cap = band[0].max
                planned = self.plan.get((g.id, lim.window))
                if planned is not None:
                    cap = planned if cap is None else min(cap, planned)
                if cap is None:
                    continue
                done = self._sum(skill, day, lim.window, spell, session)
                if done >= cap * g.reps_per_unit:
                    who = "the coach's plan" if planned is not None and planned == cap else g.source
                    reasons.append(f"{g.id}: {done} reps this {lim.window} reach the limit of {cap:g} {g.unit} "
                                   f"({cap * g.reps_per_unit:g} reps; {who})")
            days = self.active_days(skill) | {day}
            if g.max_active_days_in_7 is not None:
                week = [d for d in days if day - timedelta(days=6) <= d <= day]
                if len(week) > g.max_active_days_in_7:
                    reasons.append(f"{g.id}: today would be day {len(week)} of the last 7; the limit is "
                                   f"{g.max_active_days_in_7} ({g.source})")
            if g.max_consecutive_days is not None:
                run, d = 0, day
                while d in days:
                    run, d = run + 1, d - timedelta(days=1)
                if run > g.max_consecutive_days:
                    reasons.append(f"{g.id}: today would be {run} days in a row; the limit is "
                                   f"{g.max_consecutive_days} ({g.source})")
        return Decision(bool(reasons), tuple(reasons), needs_age, self.counts(skill, day, spell, session))


__all__ = ["Decision", "LoadLedger", "Rep"]
