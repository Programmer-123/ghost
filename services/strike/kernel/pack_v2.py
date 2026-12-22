"""Pack v2: the eight parts a sport pack declares, read from a plain dict (a JSON file). Owner: aryan.

    skills        id, name, build_first, events in order, the event types it uses (contact.EVENT_TYPES)
    measures      id, unit, event, sensors, kit tier, confidence, how, label (MEASURED or COUNT), role
    rules         id, kind (shared, style, candidate), direction, measures, grade, source, levels, and for a
                  candidate its tag and hypothesis; `when` limits a rule to some style choices
    faults        id, symptom, measures, direction vs own best, cue, cue status, who signed the cue off, drill
    physics       plug-in notes and coefficients: each a value or a range, a unit, a label, a basis and a source
    capture       views, fps, watch wrist, notes (free form)
    levels        what each level is coached on
    style_inputs  the player's own choices (grip, stance, hand); they pick which rules apply, never a target
    guards        forbidden advice, load gates, quality gates, legality and safety notes

A cue is shown only after a coach signs it off (signed_off_by). A LORE cue is never signed in a ported pack.
v1 packs (pack.py) keep working as they are; adapt_v1.py turns one into a PackV2 for lint_v2 and the guards.
Report only: nothing outside the strike package reads this.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

KINDS: tuple[str, ...] = ("shared", "style", "candidate")
GRADES: tuple[str, ...] = ("strong", "moderate", "weak", "lore", "candidate", "style")
CONFIDENCES: tuple[str, ...] = ("high", "medium", "low", "unstated")  # unstated: only a v1 pack's adapter
CUE_STATUSES: tuple[str, ...] = ("LORE", "PARAPHRASE", "SIGNED")
ROLES: tuple[str, ...] = ("feature", "outcome")
FORBIDDEN_KINDS: tuple[str, ...] = ("phrase", "pattern")
WINDOWS: tuple[str, ...] = ("spell", "session", "day", "week")
TOP_KEYS = ("pack", "version", "sport", "status", "origin", "skills", "measures", "rules", "faults", "physics",
            "capture", "levels", "style_inputs", "guards", "notes")


class PackError(ValueError):
    """A pack file the core can't read. The message says what to change."""


@dataclass(frozen=True)
class Skill:
    id: str
    name: str
    build_first: bool
    events: tuple[str, ...]
    event_types: tuple[str, ...]
    note: str = ""


@dataclass(frozen=True)
class Measure:
    id: str
    unit: str
    event: str
    sensors: tuple[str, ...]
    kit: str
    confidence: str
    how: str = ""
    label: str = "MEASURED"
    role: str = "feature"
    better: str = ""  # an outcome's "better" (pack.BETTER), from a v1 pack


@dataclass(frozen=True)
class Rule:
    id: str
    kind: str
    direction: str
    measures: tuple[str, ...]
    grade: str
    source: str
    levels: tuple[str, ...] = ("all",)
    target: float | None = None  # a published number for a shared rule only; style and candidate rules have none
    tag: str = ""  # a candidate's CANDIDATE_TAG
    hypothesis: str = ""  # a candidate's stroke-bank hypothesis id, or "pending"
    when: dict[str, tuple[str, ...]] = field(default_factory=dict)  # style input -> the choices it applies to
    note: str = ""

    @property
    def advice(self) -> bool:
        """Only shared rules can ever be coached; a candidate waits for promotion, a style rule for own best."""
        return self.kind == "shared"


@dataclass(frozen=True)
class Fault:
    id: str
    symptom: str
    measures: tuple[str, ...]
    direction: str
    cue: str
    cue_status: str
    signed_off_by: str | None = None
    drill: str = ""
    levels: tuple[str, ...] = ("all",)
    source: str = ""

    @property
    def cue_showable(self) -> bool:
        """A cue is shown only once a coach has signed it off."""
        return self.cue_status == "SIGNED" and bool(self.signed_off_by)


@dataclass(frozen=True)
class Coefficient:
    """One physics number. value is a single number, range a (low, high) pair (either end may be None for an open
    bound); both are None when the basis says the number is still to come (user input, calibration)."""

    name: str
    unit: str
    label: str
    basis: str
    source: str
    value: float | None = None
    range: tuple[float | None, float | None] | None = None
    note: str = ""
    needs_check: bool = False  # the spec's (T): not re-checked against its source; stays ASSUMED with a note

    def pick(self, choose: str = "mid") -> float | None:
        """The number the solver uses: the value, or the range's low, middle or high end."""
        if self.value is not None:
            return float(self.value)
        if self.range is None:
            return None
        lo, hi = self.range
        if choose == "low":
            return lo
        if choose == "high":
            return hi
        if lo is None or hi is None:
            return None  # an open range has no middle
        return (lo + hi) / 2.0

    def to_json(self) -> dict[str, Any]:
        return {"name": self.name, "unit": self.unit, "label": self.label, "basis": self.basis,
                "source": self.source, "value": self.value, "range": list(self.range) if self.range else None,
                "note": self.note, "needs_check": self.needs_check}


@dataclass(frozen=True)
class Physics:
    plugins: dict[str, str] = field(default_factory=dict)  # impact, flight, bounce: words on what each does
    coefficients: dict[str, Coefficient] = field(default_factory=dict)
    notes: tuple[str, ...] = ()


@dataclass(frozen=True)
class StyleInput:
    id: str
    choices: tuple[str, ...]
    note: str = ""


@dataclass(frozen=True)
class Forbidden:
    """Advice the coach may never give. A phrase matches whole words after normalising; a pattern is a regular
    expression on the normalised text and must carry an example it matches."""

    text: str
    kind: str = "phrase"
    example: str = ""
    note: str = ""


@dataclass(frozen=True)
class AgeLimit:
    min_age: int
    max_age: int
    max: float  # in the gate's unit


@dataclass(frozen=True)
class Limit:
    window: str  # one of WINDOWS
    by_age: tuple[AgeLimit, ...] = ()
    max: float | None = None  # when it does not depend on age


@dataclass(frozen=True)
class LoadGate:
    """A hard gate on reps of one skill. Counts are in reps; limits in `unit`, with reps_per_unit reps in each."""

    id: str
    skill: str
    unit: str
    source: str
    reps_per_unit: float = 1.0
    limits: tuple[Limit, ...] = ()
    max_active_days_in_7: int | None = None
    max_consecutive_days: int | None = None
    note: str = ""

    @property
    def needs_age(self) -> bool:
        return any(lim.by_age for lim in self.limits)


@dataclass(frozen=True)
class QualityGuard:
    """A v1 Gate carried over: a strike is used only when quality flag `flag` is `value`."""

    flag: str
    value: Any
    reason: str
    default: Any = None

    def passes(self, flag_value: Any) -> bool:
        """The v1 Gate's own test: True means the bool True, not 1 or a numpy bool."""
        if isinstance(self.value, bool):
            return flag_value is self.value
        return bool(flag_value == self.value)


@dataclass(frozen=True)
class Guards:
    forbidden: tuple[Forbidden, ...] = ()
    load: tuple[LoadGate, ...] = ()
    quality: tuple[QualityGuard, ...] = ()
    legality: tuple[str, ...] = ()
    safety: tuple[str, ...] = ()


@dataclass(frozen=True)
class PackV2:
    pack: str
    version: int
    sport: str
    skills: tuple[Skill, ...]
    measures: tuple[Measure, ...]
    rules: tuple[Rule, ...]
    faults: tuple[Fault, ...]
    physics: Physics
    capture: dict[str, Any]
    levels: dict[str, str]
    style_inputs: tuple[StyleInput, ...]
    guards: Guards
    status: str = ""
    origin: str = "v2"  # "v1" when adapt_v1 made it
    notes: tuple[str, ...] = ()
    v1: Any = None  # the v1 SportPack it came from, so the v1 kernel keeps working on it

    @property
    def measure_ids(self) -> tuple[str, ...]:
        return tuple(m.id for m in self.measures)

    def measure(self, mid: str) -> Measure:
        for m in self.measures:
            if m.id == mid:
                return m
        raise PackError(f"the {self.pack} pack has no measure {mid!r}")

    def rule(self, rid: str) -> Rule:
        for r in self.rules:
            if r.id == rid:
                return r
        raise PackError(f"the {self.pack} pack has no rule {rid!r}")

    def coefficient(self, name: str) -> Coefficient:
        if name not in self.physics.coefficients:
            raise PackError(f"the {self.pack} pack has no physics coefficient {name!r}")
        return self.physics.coefficients[name]


# ---- reading a dict -----------------------------------------------------------------------------------------

def _need(d: Mapping[str, Any], key: str, where: str) -> Any:
    if not isinstance(d, Mapping) or key not in d:
        raise PackError(f"{where}: missing {key!r}")
    return d[key]


def _strs(x: Any, where: str) -> tuple[str, ...]:
    if x is None:
        return ()
    if isinstance(x, str):
        return (x,)
    if not isinstance(x, (list, tuple)) or not all(isinstance(s, str) for s in x):
        raise PackError(f"{where}: expected a list of words, got {x!r}")
    return tuple(x)


def _num(x: Any, where: str) -> float | None:
    if x is None:
        return None
    if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(float(x)):
        raise PackError(f"{where}: expected a finite number or null, got {x!r}")
    return float(x)


def _coefficient(name: str, d: Mapping[str, Any]) -> Coefficient:
    where = f"physics coefficient {name}"
    rng = d.get("range")
    if rng is not None:
        if not isinstance(rng, (list, tuple)) or len(rng) != 2:
            raise PackError(f"{where}: range must be [low, high]")
        rng = (_num(rng[0], where), _num(rng[1], where))
    return Coefficient(name=name, unit=str(_need(d, "unit", where)), label=str(_need(d, "label", where)),
                       basis=str(_need(d, "basis", where)), source=str(_need(d, "source", where)),
                       value=_num(d.get("value"), where), range=rng, note=str(d.get("note", "")),
                       needs_check=bool(d.get("needs_check", False)))


def _limit(d: Mapping[str, Any], where: str) -> Limit:
    bands = tuple(AgeLimit(int(_need(b, "min_age", where)), int(_need(b, "max_age", where)),
                           float(_need(b, "max", where))) for b in d.get("by_age", ()))
    return Limit(window=str(_need(d, "window", where)), by_age=bands, max=_num(d.get("max"), where))


def load_gate(d: Mapping[str, Any]) -> LoadGate:
    where = f"load gate {d.get('id', '?') if isinstance(d, Mapping) else '?'}"
    return LoadGate(id=str(_need(d, "id", where)), skill=str(_need(d, "skill", where)),
                    unit=str(_need(d, "unit", where)), source=str(_need(d, "source", where)),
                    reps_per_unit=float(d.get("reps_per_unit", 1.0)),
                    limits=tuple(_limit(x, where) for x in d.get("limits", ())),
                    max_active_days_in_7=d.get("max_active_days_in_7"),
                    max_consecutive_days=d.get("max_consecutive_days"), note=str(d.get("note", "")))


def pack_from_dict(d: Mapping[str, Any]) -> PackV2:
    """A PackV2 from a plain dict. Refuses unknown top-level keys and missing required ones, in plain words."""
    if not isinstance(d, Mapping):
        raise PackError("a pack must be a JSON object")
    unknown = sorted(set(d) - set(TOP_KEYS))
    if unknown:
        raise PackError(f"unknown top-level keys {unknown}; a pack has {', '.join(TOP_KEYS)}")
    skills = tuple(Skill(id=str(_need(s, "id", "skill")), name=str(s.get("name", s.get("id"))),
                         build_first=bool(s.get("build_first", False)), events=_strs(s.get("events"), "skill"),
                         event_types=_strs(s.get("event_types"), "skill"), note=str(s.get("note", "")))
                   for s in _need(d, "skills", "pack"))
    measures = tuple(Measure(id=str(_need(m, "id", "measure")), unit=str(_need(m, "unit", f"measure {m.get('id')}")),
                             event=str(_need(m, "event", f"measure {m.get('id')}")),
                             sensors=_strs(m.get("sensors"), f"measure {m.get('id')}"),
                             kit=str(_need(m, "kit", f"measure {m.get('id')}")),
                             confidence=str(_need(m, "confidence", f"measure {m.get('id')}")),
                             how=str(m.get("how", "")), label=str(m.get("label", "MEASURED")),
                             role=str(m.get("role", "feature")), better=str(m.get("better", "")))
                     for m in _need(d, "measures", "pack"))
    rules = tuple(Rule(id=str(_need(r, "id", "rule")), kind=str(_need(r, "kind", f"rule {r.get('id')}")),
                       direction=str(r.get("direction", "")), measures=_strs(r.get("measures"), "rule"),
                       grade=str(_need(r, "grade", f"rule {r.get('id')}")), source=str(r.get("source", "")),
                       levels=_strs(r.get("levels", ["all"]), "rule"), target=_num(r.get("target"), "rule"),
                       tag=str(r.get("tag", "")), hypothesis=str(r.get("hypothesis", "")),
                       when={str(k): _strs(v, "rule when") for k, v in dict(r.get("when", {})).items()},
                       note=str(r.get("note", "")))
                  for r in d.get("rules", ()))
    faults = tuple(Fault(id=str(_need(f, "id", "fault")), symptom=str(f.get("symptom", "")),
                         measures=_strs(f.get("measures"), "fault"), direction=str(f.get("direction", "")),
                         cue=str(f.get("cue", "")), cue_status=str(f.get("cue_status", "")),
                         signed_off_by=f.get("signed_off_by"), drill=str(f.get("drill", "")),
                         levels=_strs(f.get("levels", ["all"]), "fault"), source=str(f.get("source", "")))
                   for f in d.get("faults", ()))
    ph = d.get("physics", {}) or {}
    physics = Physics(plugins={str(k): str(v) for k, v in dict(ph.get("plugins", {})).items()},
                      coefficients={str(k): _coefficient(str(k), v) for k, v in
                                    dict(ph.get("coefficients", {})).items()},
                      notes=_strs(ph.get("notes"), "physics notes"))
    g = d.get("guards", {}) or {}
    forbidden = tuple(Forbidden(text=str(_need(x, "text", "forbidden")), kind=str(x.get("kind", "phrase")),
                                example=str(x.get("example", "")), note=str(x.get("note", "")))
                      for x in g.get("forbidden", ()))
    guards = Guards(forbidden=forbidden,
                    load=tuple(load_gate(x) for x in g.get("load", ())),
                    quality=tuple(QualityGuard(str(_need(x, "flag", "quality")), x.get("value"),
                                               str(_need(x, "reason", "quality")), x.get("default"))
                                  for x in g.get("quality", ())),
                    legality=_strs(g.get("legality"), "legality"), safety=_strs(g.get("safety"), "safety"))
    styles = tuple(StyleInput(id=str(_need(s, "id", "style input")), choices=_strs(s.get("choices"), "style input"),
                              note=str(s.get("note", ""))) for s in d.get("style_inputs", ()))
    version = _need(d, "version", "pack")
    if isinstance(version, bool) or not isinstance(version, int):
        raise PackError(f"version must be a whole number, got {version!r}")
    return PackV2(pack=str(_need(d, "pack", "pack")), version=version, sport=str(_need(d, "sport", "pack")),
                  skills=skills, measures=measures, rules=rules, faults=faults, physics=physics,
                  capture=dict(d.get("capture", {}) or {}), levels={str(k): str(v) for k, v in
                                                                    dict(d.get("levels", {})).items()},
                  style_inputs=styles, guards=guards, status=str(d.get("status", "")),
                  origin=str(d.get("origin", "v2")), notes=_strs(d.get("notes"), "notes"))


def load_file(path: str | Path) -> PackV2:
    """A PackV2 from a JSON file."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise PackError(f"can't read the pack file {path}: {exc}") from exc
    return pack_from_dict(data)


__all__ = ["AgeLimit", "CONFIDENCES", "CUE_STATUSES", "Coefficient", "FORBIDDEN_KINDS", "Fault", "Forbidden", "GRADES",
           "Guards", "KINDS", "Limit", "LoadGate", "Measure", "PackError", "PackV2", "Physics", "QualityGuard", "ROLES",
           "Rule", "Skill", "StyleInput", "WINDOWS", "load_file", "load_gate", "pack_from_dict"]
