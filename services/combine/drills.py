"""Drill cards: what each sport's combine drills ask, film and measure. Owner: aryan.

One JSON file per sport in combine/cards/ (schema combine-drill-v1). A drill says:

    what to do        the instruction, the number of reps that count (only the first `reps` in time order count,
                      so a player can't pick their best), and the most combine reps a player may do in a day
    how to film it    the view, the lowest frame rate, the watch wrist when it reads the watch, and the kit
    what it measures  each measure's id, unit, kind (rate, median, top3, spread), which way is better, the kit it
                      needs, the lowest frame rate it needs, and whether it is the drill's main measure
    where numbers come from  status: ready (a reader in this package turns a Ghost table into reps),
                      needs_merge (the measuring code is in an open pull request), needs_build (no Ghost
                      measuring code yet: MOCK runs only, or numbers entered by hand from a device)
    what makes runs comparable  split_by: capture fields that must match for two players to share a board
                      (a cricket batter's feed type, a golf ball); a run must give each of them
    mock              each measure's parameters for the MOCK world (sim.py) only; never a benchmark

`load()` reads and checks every card; `lint()` returns a card's problems in plain words.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from combine import guards
from combine.stats import BETTER, KINDS

CARDS = Path(__file__).resolve().parent / "cards"
SCHEMA = "combine-drill-v1"
STATUSES = ("ready", "needs_merge", "needs_build")
KIT = ("phone", "watch", "tape", "second_camera", "launch_monitor", "radar", "bat_sensor", "bag_sensor",
       "marked_ball")
MIN_REPS = {"rate": 10, "median": 5, "top3": 5, "spread": 5}  # fewer reps than this: "not enough reps"
# the MOCK world's parameters per kind (sim.py): a rate's chance and its spread between players and days (logit
# scale); a median's or top3's per-rep level; a spread's own size, between players and days, about a centre
MOCK_KEYS = {"rate": {"p_mean", "logit_sd_between", "logit_sd_day"},
             "median": {"mean", "sd_between", "sd_day", "sd_rep"},
             "top3": {"mean", "sd_between", "sd_day", "sd_rep"},
             "spread": {"centre", "mean", "sd_between", "sd_day"}}
MEASURE_KEYS = {"id", "name", "unit", "kind", "better", "kit", "fps_min", "main", "how", "min_reps", "mock"}
DRILL_KEYS = {"id", "skill", "title", "what", "reps", "max_reps_per_day", "load_unit", "camera", "watch", "kit",
              "status", "producer", "split_by", "coachability", "safety", "notes", "measures"}
CAMERA_KEYS = {"view", "fps_min", "notes"}


class DrillError(ValueError):
    """A drill card that does not hold, or a drill id that does not exist."""


@dataclass(frozen=True)
class Measure:
    id: str
    name: str
    unit: str
    kind: str
    better: str
    kit: tuple[str, ...]
    fps_min: float
    main: bool
    how: str
    min_reps: int
    mock: dict[str, float]


@dataclass(frozen=True)
class Drill:
    id: str
    sport: str
    skill: str
    title: str
    what: str
    reps: int
    max_reps_per_day: int
    load_unit: str
    view: str
    fps_min: float
    camera_notes: tuple[str, ...]
    watch: str
    kit: tuple[str, ...]
    status: str
    producer: str
    split_by: tuple[str, ...]
    coachability: bool
    safety: tuple[str, ...]
    notes: tuple[str, ...]
    measures: tuple[Measure, ...] = field(default_factory=tuple)

    @property
    def main(self) -> Measure:
        return next(m for m in self.measures if m.main)

    def measure(self, mid: str) -> Measure:
        for m in self.measures:
            if m.id == mid:
                return m
        raise DrillError(f"drill {self.id} has no measure {mid!r}; its measures are "
                         f"{', '.join(m.id for m in self.measures)}")

    def texts(self) -> list[str]:
        """Every text the card shows, for the guards."""
        out = [self.title, self.what, self.view, self.watch, self.producer, self.load_unit, *self.camera_notes,
               *self.safety, *self.notes]
        for m in self.measures:
            out += [m.id, m.name, m.how]
        return [t for t in out if t]


def _blank(x: Any) -> bool:
    return not isinstance(x, str) or not x.strip()


def _strs(x: Any) -> bool:
    return isinstance(x, list) and all(isinstance(v, str) and v.strip() for v in x)


def lint(card: dict[str, Any]) -> list[str]:
    """Every problem with one card file's content, in plain words (empty when it is fine)."""
    p: list[str] = []
    if card.get("schema") != SCHEMA:
        p.append(f"schema must be {SCHEMA!r}")
    sport = card.get("sport")
    if sport not in guards.SPORTS:
        p.append(f"sport must be one of {', '.join(guards.SPORTS)}, not {sport!r}")
        return p
    drills = card.get("drills")
    if not isinstance(drills, list) or not drills:
        return p + ["a card needs a list of drills"]
    for d in drills:
        if not isinstance(d, dict):
            p.append("each drill must be an object")
            continue
        did = d.get("id", "?")
        where = f"drill {did}"
        extra = sorted(set(d) - DRILL_KEYS)
        if extra:
            p.append(f"{where}: unknown field(s) {', '.join(extra)}")
        if _blank(did) or not str(did).startswith(sport + "."):
            p.append(f"{where}: its id must start with '{sport}.'")
        for k in ("skill", "title", "what", "load_unit", "producer"):
            if _blank(d.get(k)):
                p.append(f"{where}: needs {k}")
        reps, cap = d.get("reps"), d.get("max_reps_per_day")
        if not isinstance(reps, int) or reps < 5:
            p.append(f"{where}: reps must be a whole number, at least 5")
        if not isinstance(cap, int) or not isinstance(reps, int) or cap < reps:
            p.append(f"{where}: max_reps_per_day must be a whole number, at least reps")
        cam = d.get("camera")
        if not isinstance(cam, dict) or _blank(cam.get("view")) or not isinstance(cam.get("fps_min"), (int, float)):
            p.append(f"{where}: camera needs a view and fps_min")
        elif set(cam) - CAMERA_KEYS:
            p.append(f"{where}: camera has unknown field(s) {', '.join(sorted(set(cam) - CAMERA_KEYS))}")
        kit = d.get("kit")
        if not _strs(kit) or "phone" not in kit or any(k not in KIT for k in kit):
            p.append(f"{where}: kit must list items from {', '.join(KIT)}, phone included")
        if d.get("status") not in STATUSES:
            p.append(f"{where}: status must be one of {', '.join(STATUSES)}")
        for k in ("split_by", "safety", "notes"):
            if k in d and not (isinstance(d[k], list) and all(isinstance(v, str) for v in d[k])):
                p.append(f"{where}: {k} must be a list of text")
        if not isinstance(d.get("coachability", False), bool):
            p.append(f"{where}: coachability must be true or false")
        ms = d.get("measures")
        if not isinstance(ms, list) or not ms:
            p.append(f"{where}: needs measures")
            continue
        ids = [m.get("id") for m in ms if isinstance(m, dict)]
        if len(set(ids)) != len(ids):
            p.append(f"{where}: measure ids repeat")
        if sum(1 for m in ms if isinstance(m, dict) and m.get("main") is True) != 1:
            p.append(f"{where}: exactly one measure must be main")
        for m in ms:
            if not isinstance(m, dict):
                p.append(f"{where}: each measure must be an object")
                continue
            mw = f"{where} measure {m.get('id', '?')}"
            extra = sorted(set(m) - MEASURE_KEYS)
            if extra:
                p.append(f"{mw}: unknown field(s) {', '.join(extra)}")
            for k in ("id", "name", "unit", "how"):
                if _blank(m.get(k)):
                    p.append(f"{mw}: needs {k}")
            if m.get("kind") not in KINDS:
                p.append(f"{mw}: kind must be one of {', '.join(KINDS)}")
            if m.get("better") not in BETTER:
                p.append(f"{mw}: better must be higher or lower")
            if m.get("kind") == "spread" and m.get("better") != "lower":
                p.append(f"{mw}: a spread is always better lower")
            if m.get("kind") == "rate" and m.get("unit") != "fraction":
                p.append(f"{mw}: a rate's unit is fraction")
            mk = m.get("kit")
            if not _strs(mk) or any(k not in KIT for k in mk) or (isinstance(kit, list) and any(k not in kit
                                                                                              for k in mk)):
                p.append(f"{mw}: kit must list items the drill's kit has")
            if "fps_min" in m and not isinstance(m["fps_min"], (int, float)):
                p.append(f"{mw}: fps_min must be a number")
            if "min_reps" in m and (not isinstance(m["min_reps"], int) or m["min_reps"] < 2):
                p.append(f"{mw}: min_reps must be a whole number, at least 2")
            mock = m.get("mock")
            need = MOCK_KEYS.get(m.get("kind"), MOCK_KEYS["median"])
            if not isinstance(mock, dict) or set(mock) != need or not all(
                    isinstance(v, (int, float)) and math.isfinite(v) for v in mock.values()):
                p.append(f"{mw}: mock must give exactly {', '.join(sorted(need))} (numbers)")
            elif m.get("kind") == "rate" and not 0 < mock["p_mean"] < 1:
                p.append(f"{mw}: mock p_mean must be between 0 and 1")
            elif m.get("kind") == "spread" and not mock["mean"] > 0:
                p.append(f"{mw}: a spread's mock mean must be above zero")
            try:
                guards.check_measure_id(str(m.get("id", "")), sport, mw)
            except guards.GuardError as exc:
                p.append(str(exc))
    if not p:
        for d in _drills(card):
            try:
                guards.check_text(d.texts(), sport, f"drill {d.id}")
            except guards.GuardError as exc:
                p.append(str(exc))
    return p


def _measure(m: dict[str, Any], drill_fps: float) -> Measure:
    kind = m["kind"]
    return Measure(id=m["id"], name=m["name"], unit=m["unit"], kind=kind, better=m["better"], kit=tuple(m["kit"]),
                   fps_min=float(m.get("fps_min", drill_fps)), main=bool(m.get("main", False)), how=m["how"],
                   min_reps=int(m.get("min_reps", MIN_REPS[kind])), mock={k: float(v) for k, v in m["mock"].items()})


def _drills(card: dict[str, Any]) -> list[Drill]:
    out = []
    for d in card["drills"]:
        cam = d["camera"]
        fps = float(cam["fps_min"])
        out.append(Drill(
            id=d["id"], sport=card["sport"], skill=d["skill"], title=d["title"], what=d["what"], reps=d["reps"],
            max_reps_per_day=d["max_reps_per_day"], load_unit=d["load_unit"], view=cam["view"], fps_min=fps,
            camera_notes=tuple(cam.get("notes", [])), watch=d.get("watch", ""), kit=tuple(d["kit"]),
            status=d["status"], producer=d["producer"], split_by=tuple(d.get("split_by", [])),
            coachability=bool(d.get("coachability", False)), safety=tuple(d.get("safety", [])),
            notes=tuple(d.get("notes", [])), measures=tuple(_measure(m, fps) for m in d["measures"])))
    return out


def read_card(path: str | Path) -> list[Drill]:
    p = Path(path)
    try:
        card = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise DrillError(f"{p}: cannot read the drill card ({exc})") from exc
    if not isinstance(card, dict):
        raise DrillError(f"{p}: a drill card is one JSON object")
    problems = lint(card)
    if problems:
        raise DrillError(f"{p.name}: " + "; ".join(problems))
    return _drills(card)


def load(folder: str | Path = CARDS) -> dict[str, Drill]:
    """Every drill in every card, by id, in card-file then card order."""
    out: dict[str, Drill] = {}
    files = sorted(Path(folder).glob("*.json"))
    if not files:
        raise DrillError(f"no drill cards in {folder}")
    for f in files:
        for d in read_card(f):
            if d.id in out:
                raise DrillError(f"drill id {d.id} is in two cards")
            out[d.id] = d
    return out


def get(drill_id: str, drills: dict[str, Drill] | None = None) -> Drill:
    drills = load() if drills is None else drills
    if drill_id not in drills:
        raise DrillError(f"no drill {drill_id!r}; the drills are {', '.join(drills)}")
    return drills[drill_id]


__all__ = ["CARDS", "Drill", "DrillError", "KIT", "MIN_REPS", "Measure", "SCHEMA", "STATUSES", "get", "lint",
           "load", "read_card"]
