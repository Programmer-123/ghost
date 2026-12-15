"""One combine run: the file a player's drill becomes, and the check it must pass to count. Owner: aryan.

A run is a JSON file (schema combine-run-v1), written by a reader (python -m combine from-hits / from-serves), by
the MOCK world, or by hand from the template in docs/frontier/COMBINE.md:

    {"schema": "combine-run-v1", "player": "P07", "drill": "tennis.serve_box", "run": 1, "date": "2026-12-20",
     "label": "MEASURED", "adult_checked_by": "aryan",
     "capture": {"fps": 60, "single_take": true, "placement": "GO", "kit": ["phone"], "conditions": {},
                 "source": "data/processed/serve/.../table.json"},
     "cue": null,
     "reps": [{"rep": 1, "t_s": 3.2, "block": "test", "values": {"in_rate": 1, "dist_to_target_m": 0.8}}]}

The check (check_run) refuses a run that can't count, with every reason: not adult-checked, a prediction, filmed
below the drill's frame rate, an edited or joined clip, a placement check that said move, a missing comparison
field (split_by), a value for a measure the drill doesn't have (a cricket elbow number is refused outright), too
few reps, more reps than the day's cap. Only the first `reps` reps of the counted block count, in time order, so a
player can't pick their best. Reps after a cue (block "after") never count toward the board; they feed only the
coachability score. A measure whose kit or frame rate the run lacks is "not measured", never guessed, and a value
given for it anyway is dropped with a note. Values for a measure read from a radar, launch monitor, bat sensor or
bag sensor are typed in from that device: Ghost's code did not measure them, so the board marks them entered.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

from combine import guards
from combine.drills import KIT, Drill, DrillError, Measure

SCHEMA = "combine-run-v1"
LABELS = ("MEASURED", "MOCK")  # a PREDICTED number can't be scored
COUNTED_BLOCKS = ("test", "before")
AFTER = "after"
BLOCKS = COUNTED_BLOCKS + (AFTER,)
DEVICE_KIT = ("radar", "launch_monitor", "bat_sensor", "bag_sensor")
PLACEMENTS = ("GO", "MOVE", None)
KEYS = {"schema", "player", "drill", "run", "date", "label", "adult_checked_by", "capture", "cue", "reps"}
CAPTURE_KEYS = {"fps", "single_take", "placement", "kit", "conditions", "source"}
REP_KEYS = {"rep", "t_s", "block", "values"}
CODE = re.compile(r"P\d{2,3}")


class RunError(ValueError):
    """A run file that can't be read as a run at all."""


def entered(m: Measure) -> bool:
    """A measure whose numbers are typed in from a device, not measured by Ghost's code."""
    return any(k in DEVICE_KIT for k in m.kit)


@dataclass
class RunCheck:
    """What the check found: problems stop the run counting; notes are shown beside it."""

    run: dict[str, Any]
    drill: Drill | None
    problems: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    counted: list[dict[str, Any]] = field(default_factory=list)  # the reps that count, in time order
    after: list[dict[str, Any]] = field(default_factory=list)  # reps after the cue (coachability only)
    not_measured: dict[str, str] = field(default_factory=dict)  # measure id -> why

    @property
    def ok(self) -> bool:
        return not self.problems

    @property
    def key(self) -> tuple[str, str, int]:
        return (str(self.run.get("player")), str(self.run.get("drill")), int(self.run.get("run") or 0))

    def values(self, mid: str, reps: list[dict[str, Any]] | None = None) -> list[float]:
        """A measure's finite values over the counted reps (or the given reps)."""
        if mid in self.not_measured:
            return []
        out = []
        for r in self.counted if reps is None else reps:
            v = r["values"].get(mid)
            if v is not None:
                out.append(float(v))
        return out


def read(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RunError(f"{p}: cannot read the run ({exc})") from exc
    if not isinstance(data, dict):
        raise RunError(f"{p}: a run is one JSON object")
    return data


def read_folder(folder: str | Path) -> list[dict[str, Any]]:
    """Every *.json run in the folder and below, in path order."""
    p = Path(folder).expanduser()
    if not p.is_dir():
        raise RunError(f"{p}: not a folder of runs")
    runs = []
    for f in sorted(p.rglob("*.json")):
        r = read(f)
        if r.get("schema") == SCHEMA:
            runs.append(r)
    return runs


def _num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _rep_value(v: Any, m: Measure) -> tuple[float | None, str | None]:
    """(value, problem) for one rep's value of one measure."""
    if v is None:
        return None, None
    if m.kind == "rate":
        if isinstance(v, bool):
            return float(v), None
        if _num(v) and v in (0, 1):
            return float(v), None
        return None, f"{m.id} is a rate, so each rep's value is 0, 1, true, false or null, not {v!r}"
    if not _num(v):
        return None, f"{m.id} must be a finite number or null, not {v!r}"
    return float(v), None


def check_run(run: dict[str, Any], drills: dict[str, Drill]) -> RunCheck:
    """The run, checked against its drill card."""
    c = RunCheck(run=run, drill=None)
    P, N = c.problems.append, c.notes.append
    extra = sorted(set(run) - KEYS)
    if extra:
        P(f"unknown field(s) {', '.join(extra)}; a run holds only {', '.join(sorted(KEYS))} (never a name)")
    if run.get("schema") != SCHEMA:
        P(f"schema must be {SCHEMA!r}")
    if not isinstance(run.get("player"), str) or not CODE.fullmatch(run["player"]):
        P("player must be a code such as P07, never a name")
    try:
        drill = drills[str(run.get("drill"))]
    except KeyError:
        P(f"no drill {run.get('drill')!r}; the drills are {', '.join(drills)}")
        return c
    c.drill = drill
    if not isinstance(run.get("run"), int) or isinstance(run.get("run"), bool) or run["run"] < 1:
        P("run must be the run's number for this player and drill: 1, 2, 3 ...")
    d = run.get("date")
    try:
        if not isinstance(d, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", d):
            raise ValueError
        date.fromisoformat(d)
    except ValueError:
        P("date must be the real day the run was filmed, YYYY-MM-DD")
    label = run.get("label")
    if label == "PREDICTED":
        P("a PREDICTED number can't be scored: a combine run holds what was measured (or MOCK)")
    elif label not in LABELS:
        P(f"label must be one of {', '.join(LABELS)}")
    by = run.get("adult_checked_by")
    if not isinstance(by, str) or not by.strip():
        P(f"adults only: adult_checked_by must say who checked the player is {guards.ADULT_AGE} or over")
    cap = run.get("capture")
    if not isinstance(cap, dict):
        P("capture must say how the run was filmed (fps, single_take, kit)")
        cap = {}
    elif set(cap) - CAPTURE_KEYS:
        P(f"capture has unknown field(s) {', '.join(sorted(set(cap) - CAPTURE_KEYS))}")
    fps = cap.get("fps")
    if not _num(fps) or fps <= 0:
        P("capture.fps must give the frame rate filmed")
        fps = 0.0
    elif fps < drill.fps_min:
        P(f"filmed at {fps:g} fps; {drill.id} needs at least {drill.fps_min:g} fps")
    if cap.get("single_take") is not True:
        P("capture.single_take must be true: an edited or joined clip can't count")
    if cap.get("placement") not in PLACEMENTS:
        P("capture.placement must be GO, MOVE or null")
    elif cap.get("placement") == "MOVE":
        P("the placement check said move the phone, so the run can't count")
    elif cap.get("placement") is None:
        N("camera spot not checked (no placement check result)")
    kit = cap.get("kit", ["phone"])
    if not isinstance(kit, list) or any(k not in KIT for k in kit):
        P(f"capture.kit must list items from {', '.join(KIT)}")
        kit = ["phone"]
    conds = cap.get("conditions", {}) or {}
    if not isinstance(conds, dict):
        P("capture.conditions must be an object")
        conds = {}
    for k in drill.split_by:
        if not isinstance(conds.get(k), str) or not conds[k].strip():
            P(f"capture.conditions.{k} is needed: runs are only compared with the same {k}")
    for m in drill.measures:
        need = [k for k in m.kit if k not in kit]
        if need:
            c.not_measured[m.id] = f"needs {', '.join(need)}"
        elif fps and fps < m.fps_min:
            c.not_measured[m.id] = f"needs {m.fps_min:g} fps (filmed at {fps:g})"
        elif entered(m):
            N(f"{m.id} is typed in from the {', '.join(k for k in m.kit if k in DEVICE_KIT)}, not measured by "
              "Ghost")
    cue = run.get("cue")
    if cue is not None and not (isinstance(cue, dict) and isinstance(cue.get("text"), str) and cue["text"].strip()):
        P("cue must be null or an object with the cue's text")
    if isinstance(cue, dict) and isinstance(cue.get("text"), str):
        try:
            guards.check_text([cue["text"]], drill.sport, "the cue")
        except guards.GuardError as exc:
            P(str(exc))
    reps = run.get("reps")
    if not isinstance(reps, list) or not reps:
        P("reps must be a list of the run's reps")
        return c
    ids = {m.id: m for m in drill.measures}
    counted, after = [], []
    dropped: set[str] = set()
    for i, r in enumerate(reps, 1):
        if not isinstance(r, dict) or not isinstance(r.get("values"), dict):
            P(f"rep {i}: must be an object with values")
            continue
        if set(r) - REP_KEYS:
            P(f"rep {i}: unknown field(s) {', '.join(sorted(set(r) - REP_KEYS))}")
        block = r.get("block", "test")
        if block not in BLOCKS:
            P(f"rep {i}: block must be one of {', '.join(BLOCKS)}")
            continue
        t = r.get("t_s")
        if t is not None and not _num(t):
            P(f"rep {i}: t_s must be a number of seconds or null")
            t = None
        vals: dict[str, float | None] = {}
        for mid, v in r["values"].items():
            try:
                guards.check_measure_id(str(mid), drill.sport, f"rep {i}")
            except guards.GuardError as exc:
                P(str(exc))
                continue
            if mid not in ids:
                P(f"rep {i}: {drill.id} has no measure {mid!r}")
                continue
            val, why = _rep_value(v, ids[mid])
            if why:
                P(f"rep {i}: {why}")
            elif mid in c.not_measured and val is not None:
                dropped.add(mid)
            else:
                vals[mid] = val
        item = {"i": i, "t_s": t, "block": block, "values": vals}
        (after if block == AFTER else counted).append(item)
    for mid in sorted(dropped):
        N(f"values given for {mid} were dropped: {c.not_measured[mid]}")
    if any(r["t_s"] is None for r in counted + after):
        N("some reps have no time, so the file's order is taken as the order played")
    else:
        counted.sort(key=lambda r: r["t_s"])
        after.sort(key=lambda r: r["t_s"])
    if len({r["block"] for r in counted}) > 1:
        P("a run's counted reps are all test or all before (with after reps for a cue), not both")
    if len(counted) < drill.reps:
        P(f"{drill.id} needs {drill.reps} reps; this run has {len(counted)} that count")
    elif len(counted) > drill.reps:
        N(f"{len(counted) - drill.reps} reps after the first {drill.reps} were not counted")
    if len(counted) + len(after) > drill.max_reps_per_day:
        P(f"{len(counted) + len(after)} {drill.load_unit} in one run is over the combine's day cap "
          f"({drill.max_reps_per_day})")
    if after:
        if cue is None:
            P("after reps need the cue they followed (cue: {\"text\": ...})")
        elif not drill.coachability:
            P(f"{drill.id} has no coachability score, so it takes no after reps")
        elif len(after) < max(5, drill.reps // 2):
            P(f"a coachability run needs at least {max(5, drill.reps // 2)} after reps; this one has {len(after)}")
    c.counted, c.after = counted[: drill.reps], after
    return c


def template(drill: Drill, player: str = "P00", label: str = "MOCK") -> dict[str, Any]:
    """An empty run for this drill: fill the reps' values and check it."""
    if label not in LABELS:
        raise DrillError(f"label must be one of {', '.join(LABELS)}")
    return {"schema": SCHEMA, "player": player, "drill": drill.id, "run": 1, "date": date.today().isoformat(),
            "label": label, "adult_checked_by": "", "capture": {
                "fps": drill.fps_min, "single_take": True, "placement": None, "kit": list(drill.kit),
                "conditions": {k: "" for k in drill.split_by}, "source": ""},
            "cue": None,
            "reps": [{"rep": i, "t_s": None, "block": "test", "values": {m.id: None for m in drill.measures}}
                     for i in range(1, drill.reps + 1)]}


__all__ = ["AFTER", "BLOCKS", "COUNTED_BLOCKS", "DEVICE_KIT", "LABELS", "RunCheck", "RunError", "SCHEMA",
           "check_run", "entered", "read", "read_folder", "template"]
