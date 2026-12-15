"""Pack v2 lint: what a v2 pack must declare before the core trusts it. Owner: aryan.

    pack         a name, version 2, a sport word, at least one level; a v1-adapted pack also passes lint.lint
    skills       unique ids, events, known event types, at least one build_first
    measures     unique ids, a unit, at least one sensor, a known kit tier, a confidence, a measure label
                 (MEASURED or COUNT; MOCK in tests), COUNT exactly when the unit is count, and an event the
                 pack's skills or event types name (a span "a->b" names two)
    rules        a known kind and grade, measures the pack has, known levels; shared rules a source; style rules
                 grade style and no target; candidate rules the tag, a hypothesis and no target (words and a
                 direction only); a `when` that names style inputs and their choices; no research-only source
                 behind a shared rule's target
    faults       measures the pack has, a cue and a cue status; SIGNED exactly when someone signed it off
    physics      every coefficient a label (MEASURED, CALIBRATED, ASSUMED or MOCK), a basis, a source and a unit
                 key; a value or a range of finite numbers, low not above high, or neither when the basis says
                 the number is still to come; a (T) value ASSUMED with a note; CALIBRATED only from a calibration;
                 no research-only source
    guards       forbidden entries: a phrase or a pattern that compiles and matches its own example; no cue,
                 drill or rule of the pack trips its own forbidden list; load gates on the pack's skills with a
                 unit, a source, known windows, limits above zero and age bands that do not overlap
    style        unique ids, at least two choices each

lint_v2 returns the problems in plain words; an empty list means the pack is fine.
"""

from __future__ import annotations

import math
import re

from strike.kernel.contact import EVENT_TYPES
from strike.kernel.guards import hits
from strike.kernel.kit import KIT_TIERS
from strike.kernel.labels import (CALIBRATED, CALIBRATION, CANDIDATE_TAG, COEFFICIENT_LABELS, COUNT, EMPTY_BASES,
                                  ASSUMED, BASES, MEASURE_LABELS, RESEARCH_ONLY)
from strike.kernel.lint import lint
from strike.kernel.pack_v2 import (CONFIDENCES, CUE_STATUSES, FORBIDDEN_KINDS, GRADES, KINDS, ROLES, WINDOWS,
                                   PackV2)


def _blank(text: object) -> bool:
    return not isinstance(text, str) or not text.strip()


def _twice(ids: list[str]) -> list[str]:
    return sorted({i for i in ids if ids.count(i) > 1})


def _research(text: str) -> bool:
    return any(name.lower() in text.lower() for name in RESEARCH_ONLY)


def lint_v2(pack: PackV2) -> list[str]:
    """Every problem with this v2 pack, in plain words (empty when there is none)."""
    p: list[str] = []
    if _blank(pack.pack) or _blank(pack.sport):
        p.append("the pack needs a name and a sport")
    if pack.version != 2:
        p.append(f"the pack's version is {pack.version}, not 2")
    if not pack.levels:
        p.append("the pack needs at least one level")
    if pack.origin == "v1":
        if pack.v1 is None:
            p.append("a v1-adapted pack must carry its v1 pack")
        else:
            p += [f"v1 lint: {x}" for x in lint(pack.v1)]
    level_names = set(pack.levels) | {"all"}

    # skills
    if not pack.skills:
        p.append("the pack needs at least one skill")
    if _twice([s.id for s in pack.skills]):
        p.append(f"skill ids used more than once: {_twice([s.id for s in pack.skills])}")
    if pack.skills and not any(s.build_first for s in pack.skills):
        p.append("no skill is marked build_first")
    events: set[str] = set(EVENT_TYPES)
    for s in pack.skills:
        if not s.events:
            p.append(f"skill {s.id}: no events")
        bad = [e for e in s.event_types if e not in EVENT_TYPES]
        if not s.event_types or bad:
            p.append(f"skill {s.id}: event types {list(s.event_types)} must be some of {', '.join(EVENT_TYPES)}")
        events |= set(s.events)

    # measures
    ids = [m.id for m in pack.measures]
    if not ids:
        p.append("the pack needs at least one measure")
    if _twice(ids):
        p.append(f"measure ids used more than once: {_twice(ids)}")
    for m in pack.measures:
        if _blank(m.unit):
            p.append(f"measure {m.id}: no unit")
        if not m.sensors or any(_blank(s) for s in m.sensors):
            p.append(f"measure {m.id}: no sensor")
        if m.kit not in KIT_TIERS:
            p.append(f"measure {m.id}: kit tier {m.kit!r} is not one of {', '.join(KIT_TIERS)}")
        if m.confidence not in CONFIDENCES or (m.confidence == "unstated" and pack.origin != "v1"):
            p.append(f"measure {m.id}: confidence {m.confidence!r} must be high, medium or low")
        if m.label not in MEASURE_LABELS:
            p.append(f"measure {m.id}: label {m.label!r} is not one of {', '.join(MEASURE_LABELS)}")
        elif (m.label == COUNT) != (m.unit == "count"):
            p.append(f"measure {m.id}: a count has unit count and label COUNT, both or neither")
        if m.role not in ROLES:
            p.append(f"measure {m.id}: role {m.role!r} is not one of {', '.join(ROLES)}")
        ends = m.event.split("->")
        if any(e.strip() not in events for e in ends):
            p.append(f"measure {m.id}: event {m.event!r} is not an event or event type of the pack's skills")

    # style inputs
    sids = [s.id for s in pack.style_inputs]
    if _twice(sids):
        p.append(f"style inputs used more than once: {_twice(sids)}")
    choices = {s.id: set(s.choices) for s in pack.style_inputs}
    for s in pack.style_inputs:
        if len(set(s.choices)) < 2:
            p.append(f"style input {s.id}: needs at least two choices")

    # rules
    rids = [r.id for r in pack.rules]
    if _twice(rids):
        p.append(f"rule ids used more than once: {_twice(rids)}")
    for r in pack.rules:
        if r.kind not in KINDS:
            p.append(f"rule {r.id}: kind {r.kind!r} is not one of {', '.join(KINDS)}")
        if r.grade not in GRADES:
            p.append(f"rule {r.id}: grade {r.grade!r} is not one of {', '.join(GRADES)}")
        strangers = [x for x in r.measures if x not in ids]
        if strangers:
            p.append(f"rule {r.id}: measures {strangers} are not measures of the pack")
        if any(lv not in level_names for lv in r.levels):
            p.append(f"rule {r.id}: levels {list(r.levels)} must be the pack's levels or all")
        if _blank(r.direction):
            p.append(f"rule {r.id}: no direction")
        if r.kind == "shared" and _blank(r.source):
            p.append(f"rule {r.id}: a shared rule needs a source")
        if r.kind == "shared" and r.target is not None and _research(r.source):
            p.append(f"rule {r.id}: its target comes from research-only data, which never ships")
        if r.kind == "style" and (r.grade != "style" or r.target is not None):
            p.append(f"rule {r.id}: a style rule has grade style and no target (own best only)")
        if r.kind == "candidate":
            if r.tag != CANDIDATE_TAG or _blank(r.hypothesis) or r.target is not None or r.grade != "candidate":
                p.append(f"rule {r.id}: a candidate rule needs grade candidate, the tag {CANDIDATE_TAG!r}, a "
                         "hypothesis id (or pending) and no target")
        for key, picks in r.when.items():
            if key not in choices or any(c not in choices[key] for c in picks):
                p.append(f"rule {r.id}: when {key}={list(picks)} does not name a style input and its choices")

    # faults
    fids = [f.id for f in pack.faults]
    if _twice(fids):
        p.append(f"fault ids used more than once: {_twice(fids)}")
    for f in pack.faults:
        strangers = [x for x in f.measures if x not in ids]
        if strangers:
            p.append(f"fault {f.id}: measures {strangers} are not measures of the pack")
        if _blank(f.cue):
            p.append(f"fault {f.id}: no cue")
        if f.cue_status not in CUE_STATUSES:
            p.append(f"fault {f.id}: cue status {f.cue_status!r} is not one of {', '.join(CUE_STATUSES)}")
        if (f.cue_status == "SIGNED") != (not _blank(f.signed_off_by)):
            p.append(f"fault {f.id}: a cue is SIGNED exactly when a coach signed it off")
        if any(lv not in level_names for lv in f.levels):
            p.append(f"fault {f.id}: levels {list(f.levels)} must be the pack's levels or all")

    # physics
    for name, c in pack.physics.coefficients.items():
        w = f"coefficient {name}"
        if c.label not in COEFFICIENT_LABELS:
            p.append(f"{w}: label {c.label!r} is not one of {', '.join(COEFFICIENT_LABELS)}")
        if c.basis not in BASES:
            p.append(f"{w}: basis {c.basis!r} is not one of {', '.join(BASES)}")
        if _blank(c.source):
            p.append(f"{w}: no source")
        if not isinstance(c.unit, str):
            p.append(f"{w}: the unit must be text (empty for a pure number)")
        nums = [c.value] if c.value is not None else list(c.range or ())
        if c.value is not None and c.range is not None:
            p.append(f"{w}: give a value or a range, not both")
        if any(x is not None and not math.isfinite(x) for x in nums):
            p.append(f"{w}: its numbers must be finite")
        if c.range is not None:
            lo, hi = c.range
            if lo is None and hi is None:
                p.append(f"{w}: a range needs at least one end")
            elif lo is not None and hi is not None and lo > hi:
                p.append(f"{w}: its range is high then low")
        empty = c.value is None and c.range is None
        if empty != (c.basis in EMPTY_BASES):
            p.append(f"{w}: no number exactly when the basis is one of {', '.join(EMPTY_BASES)}")
        if c.needs_check and (c.label != ASSUMED or _blank(c.note)):
            p.append(f"{w}: a value not re-checked against its source (T) stays ASSUMED, with a note")
        if c.label == CALIBRATED and c.basis != CALIBRATION:
            p.append(f"{w}: CALIBRATED only from a calibration")
        if _research(c.source):
            p.append(f"{w}: research-only data never ships")

    # guards
    usable = []
    for fb in pack.guards.forbidden:
        if _blank(fb.text) or fb.kind not in FORBIDDEN_KINDS:
            p.append(f"forbidden {fb.text!r}: needs text and a kind ({', '.join(FORBIDDEN_KINDS)})")
            continue
        if fb.kind == "pattern":
            try:
                re.compile(fb.text)
            except re.error as exc:
                p.append(f"forbidden pattern {fb.text!r}: does not compile ({exc})")
                continue
            if _blank(fb.example) or not hits(fb.example, [fb]):
                p.append(f"forbidden pattern {fb.text!r}: needs an example it matches")
        elif not hits(fb.text, [fb]):
            p.append(f"forbidden phrase {fb.text!r}: does not match itself")
        usable.append(fb)
    own = [("cue", f.id, f.cue) for f in pack.faults] + [("drill", f.id, f.drill) for f in pack.faults]
    own += [("rule", r.id, r.direction) for r in pack.rules]
    for what, oid, text in own:
        tripped = hits(text, usable)
        if tripped:
            p.append(f"{what} of {oid} gives forbidden advice: {tripped}")
    skill_ids = {s.id for s in pack.skills}
    gids = [g.id for g in pack.guards.load]
    if _twice(gids):
        p.append(f"load gate ids used more than once: {_twice(gids)}")
    for g in pack.guards.load:
        w = f"load gate {g.id}"
        if g.skill not in skill_ids:
            p.append(f"{w}: skill {g.skill!r} is not a skill of the pack")
        if _blank(g.unit) or _blank(g.source):
            p.append(f"{w}: needs a unit and a source")
        if not g.reps_per_unit > 0:
            p.append(f"{w}: reps per unit must be above zero")
        for lim in g.limits:
            if lim.window not in WINDOWS:
                p.append(f"{w}: window {lim.window!r} is not one of {', '.join(WINDOWS)}")
            if (lim.max is None) == (not lim.by_age):
                p.append(f"{w}: a {lim.window} limit has one max or age bands, not both or neither")
            caps = [b.max for b in lim.by_age] + ([lim.max] if lim.max is not None else [])
            if any(not c > 0 for c in caps):
                p.append(f"{w}: limits must be above zero")
            bands = sorted(lim.by_age, key=lambda b: b.min_age)
            if any(b.min_age > b.max_age for b in bands) or any(a.max_age >= b.min_age
                                                               for a, b in zip(bands, bands[1:])):
                p.append(f"{w}: its {lim.window} age bands overlap or run backwards")
        for what, x in (("active days in 7", g.max_active_days_in_7), ("days in a row", g.max_consecutive_days)):
            if x is not None and not (isinstance(x, int) and x >= 1):
                p.append(f"{w}: {what} must be a whole number from 1")
    return p


__all__ = ["lint_v2"]
