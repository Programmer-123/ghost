"""What each sensor buys: the blind trials decided again with a sensor's numbers hidden. Owner: aryan.

Reported beside claim C1, never instead of it (docs/showcase/CLAIMS.md, C1, "Beside C1: what each sensor buys";
docs/showcase/TRIAL_RULES.md, "Beside the main result"). The rule was fixed on 3 Dec 2026, before any trial and
before any counted data. sensors/score.py scores what this module decides.

Ghost measures a swing three ways: the ball (the phone's sound and video), the skeleton (the phone's camera) and
the wrist (the watch). Once the trials are over, this module asks the coach's own code each trial's question
again, on that trial's baseline balls, in four worlds:

    ball     the ball only: the skeleton's and the watch's columns are empty
    camera   the ball and the skeleton: the watch's columns are empty
    watch    the ball and the watch: the skeleton's columns are empty
    both     everything the trial measured: the like-for-like control

A world is the coach's deciding code without a sensor's columns. It is not the session as it would have been
recorded without that sensor: see "What it can't undo" below.

What "hidden" means. In a world, the hidden sensor never existed for the coach:
- the trial's hit table, as it was when the trial's baseline balls were measured (coach/trial_run.py
  frozen_table: no retest ball), has that sensor's columns empty on every row;
- the frozen baseline is built again by coach/baseline.py from the same training sessions with the same columns
  empty, so the usual swing, the own range and the near-swings check know nothing of that sensor;
- the training days' hit tables the agreement rule reads (coach/own_swing.py) are copies with the same columns
  empty, in a temporary folder that holds nothing else: no skeleton file, no tracking overlay.
The columns are the hit table contract's own groups (coach/hit_table.py): BODY is the skeleton's, WATCH the
watch's. The ball's and the timing columns stay in every world.

Who decides. The code's top backed fix, exactly as an offline court logs it (coach/trial_run.py CodeAgent:
find_smallest_fix's first backed change through log_prediction, else a decline). No Claude, no internet and no
random draw, so the four worlds differ only in which sensor's numbers exist. The fix finder is RULES in every
world, whatever the live trials used: a learned model that never saw a sensor would need its own held-out test,
and what the learned model gains from each sensor is C3's with-and-without number (services/model). The
agreement rule is switched on, as it is by default on a real session with a frozen baseline.

What a hidden sensor takes with it (coach/rules_fix.py, coach/tools.py). Three safeguards work from columns of
the swing: the own-range cap on a change, the near-swings check, and the agreement rule. Each runs only on the
columns a world has left: on the watch's alone in the "watch" world (three near columns, the fewest the checks
accept), and not at all in the "ball" world. A check that can't run holds no fix back. So a world with fewer
sensors is more permissive, and a sensor can come out as naming fewer faults because it adds a veto.

And without the skeleton's numbers the code can't tell a contact fault from a shoulder fault: the aim rule's
shoulder change and its contact change predict the same ball, nothing of the swing says which moved from the
usual, and the tie goes to the order the rules list them in, shoulder first. So the ball-only and the
ball-and-watch worlds are expected to name no late or early contact for that reason alone: a zero there is the
code's rule order, not a finding.

What it never does. It never reads the secret order or results.json: its inputs are the trial log's step lines,
the hit tables and the frozen baseline. It never writes the trial log: each world's answers go to a scratch log
that is thrown away, and the answers are returned to the caller. It never opens the stored model.

What it can't undo (reported with the result: sensors/score.py limits). The session is not measured again without
the sensor. Which sounds count as hits, every ball number, and each hit's `clean` mark stay as they were set with
all three running: `clean` needs every feature column, the watch's and the skeleton's, and it picks the drives
behind the baseline's miss spread and the agreement rule's pool in every world. With no watch really worn no row
would be clean and no baseline could be built at all. The identity, recording and timing columns stay too. The
table is today's, cut at the trial's last baseline ball: a row measured again since the trial carries its new
values, and the answers keep the table's hash so that shows. The live coach may have been Claude, may have used a
learned model, and may have run with the agreement rule off, so the "both" world is the control for the other
three, not a copy of the trial: how often it gives the live answer is reported.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from coach import trial_log
from coach import trial_run as tr
from coach.baseline import Baseline, BaselineError
from coach.baseline import build as build_baseline
from coach.baseline import load as load_baseline
from coach.hit_table import BODY, WATCH
from coach.hits import HitTable, HitTableError, load_table
from coach.tools import PREDICTIONS_FILE, BlindTrialError, ToolContext
from measure.build import write_table

FORMAT = 1
DECIDER = ("the code's top backed fix, as an offline court logs it (coach/trial_run.py CodeAgent), on the RULES "
           "fix finder with the agreement rule on")


@dataclass(frozen=True)
class World:
    key: str
    name: str  # what it keeps, in plain words
    hidden: tuple[str, ...]  # the hit-table columns that are empty in it
    what: str


WORLDS: tuple[World, ...] = (
    World("ball", "ball only", BODY + WATCH, "the phone measures the ball and nothing of the swing"),
    World("camera", "ball and skeleton", WATCH, "one phone and no watch"),
    World("watch", "ball and watch", BODY, "the watch on the wrist, and the phone measuring only the ball"),
    World("both", "ball, skeleton and watch", (), "everything the trial measured: the control"),
)
WORLD_KEYS: tuple[str, ...] = tuple(w.key for w in WORLDS)
CONTROL = "both"
assert CONTROL in WORLD_KEYS and len(set(WORLD_KEYS)) == len(WORLDS)


class ReplayError(RuntimeError):
    """The replay can't run; the message says why. Nothing was written."""


def mask(rows: list[dict[str, Any]], hidden: tuple[str, ...]) -> list[dict[str, Any]]:
    """Copies of the rows with the hidden columns empty. The rows given are never changed."""
    blank = dict.fromkeys(hidden)
    return [{**r, **blank} for r in rows]


def world_table(table: HitTable, world: World, last_hit: str) -> HitTable:
    """The trial session's table as it was at last_hit (no later ball), with the world's columns empty. Its source
    is not a hits.parquet, so the tools never read the file again and never pick up a stored model."""
    frozen = tr.frozen_table(table, last_hit)
    return HitTable(session=frozen.session, rows=mask(frozen.rows, world.hidden),
                    source=f"{frozen.source}#sensors-{world.key}", mock=frozen.mock, geometry=frozen.geometry,
                    geometry_label=frozen.geometry_label, player=frozen.player)


def training_tables(frozen: Baseline, sessions_dir: Path, player: str) -> dict[str, list[dict[str, Any]]]:
    """Each training session's rows, in the order the frozen baseline lists the sessions."""
    out: dict[str, list[dict[str, Any]]] = {}
    for session in frozen.sessions:
        try:
            out[session] = load_table(session, sessions_dir=sessions_dir, player=player).rows
        except HitTableError as exc:
            raise ReplayError(f"the frozen baseline was built from {session}, and its hit table can't be read now: "
                              f"{exc}") from None
    return out


def world_baseline(frozen: Baseline, tables: dict[str, list[dict[str, Any]]], world: World) -> Baseline:
    """The frozen baseline built again from the same training rows with the world's columns empty, and read back
    the way the coach reads it from its file. In the "both" world it should be the frozen baseline itself."""
    rows = [r for session in frozen.sessions for r in mask(tables[session], world.hidden)]
    try:
        built = build_baseline(rows, player=frozen.player, sessions=frozen.sessions, mock=False,
                               clock=lambda: datetime.fromisoformat(frozen.built))
    except (BaselineError, ValueError) as exc:
        raise ReplayError(f"the baseline can't be built again for the {world.name} world: {exc}") from None
    return Baseline.from_json(json.loads(json.dumps(built.to_json())))


def write_sessions(folder: Path, tables: dict[str, list[dict[str, Any]]], world: World) -> Path:
    """The world's copies of the training days' hit tables, in a folder that holds nothing else."""
    for session, rows in tables.items():
        write_table(mask(rows, world.hidden), folder / session / "hits.parquet")
    return folder


def found_by(source: Any) -> str | None:
    """How the fix finder came to a change, in a few words: "change from the usual swing", "aim rule", "height
    rule", or "fault rule <name>" (the start of the candidate's own why_suggested)."""
    if not isinstance(source, str) or not source.strip():
        return None
    return source.split(":")[0].split(" (")[0].strip()


def decide(world: World, table: HitTable, baseline: Baseline, trial: str, hit_ids: list[str], *, scratch: Path,
           clock: Callable[[], datetime] = tr.utc_now) -> dict[str, Any]:
    """One world's answer for one trial: the code's top backed fix on the trial's baseline balls, or a decline.
    The decision is logged in the world's scratch log (thrown away), never in the trial log."""
    try:
        ctx = ToolContext(table=table, trials_dir=scratch / "trials", players_dir=scratch / "players",
                          baselines_dir=scratch / "baselines", baseline=baseline, height_lock=None, blind=True,
                          vision=False, vision_mode="advise", analysis=False, own_swing=True,
                          sessions_dir=scratch / "sessions", clock=clock)
    except BlindTrialError as exc:
        raise ReplayError(f"{trial}: the coach can't be given this hit table: {exc}") from None
    ctx.pin_trial(trial)
    out = tr.CodeAgent().decide(ctx, trial, list(hit_ids))
    line = trial_log.decided(ctx.trials_dir / PREDICTIONS_FILE, table.session, trial)
    search = ctx.fix_search_this_turn or {}
    cands = [c for c in search.get("candidates") or [] if isinstance(c, dict)]
    answer: dict[str, Any] = {
        "answer": out.answer, "fix": None, "column": None, "size": None, "size_unit": None, "gain_cm": None,
        "found_by": None, "basis": search.get("basis"), "why": out.why,
        "offered": [str(c.get("fix")) for c in cands],
        "backed": [str(c.get("fix")) for c in cands if c.get("backed")],
    }
    if out.answer == "prediction":
        if line is None or line.get("kind") != "prediction":
            raise ReplayError(f"{trial} ({world.name}): the code logged a prediction that the scratch log doesn't hold")
        same_fix = [c for c in cands if c.get("fix") == line.get("fix")]
        logged = next((c for c in same_fix if c.get("size") == line.get("size")), same_fix[0] if same_fix else {})
        answer.update(fix=line.get("fix"), column=line.get("column"), size=line.get("size"),
                      size_unit=line.get("size_unit"), gain_cm=line.get("gain_cm"),
                      found_by=found_by(logged.get("why_suggested")), basis=line.get("basis"))
    return answer


def digest(record: dict[str, Any]) -> str:
    """SHA-256 of the whole answers record but its own "sha256" (sorted, compact JSON): one line to check that
    nothing in it was changed later. The script prints it when the answers are saved; a hash kept only inside the
    file proves little, so keep that printed line."""
    body = {k: v for k, v in record.items() if k != "sha256"}
    text = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def hit_table_hash(sessions_dir: Path, session: str) -> str | None:
    """SHA-256 of the session's hits.parquet as it is now, or None when it can't be read. The answers keep the
    one they were decided on, so a table measured again later shows."""
    try:
        return hashlib.sha256((sessions_dir / session / "hits.parquet").read_bytes()).hexdigest()
    except OSError:
        return None


def _same_rows(a: list[dict[str, Any]], b: list[dict[str, Any]]) -> bool:
    return len(a) == len(b) and all(x == y for x, y in zip(a, b))


def replay(paths: tr.TrialPaths, session: str, *, clock: Callable[[], datetime] = tr.utc_now) -> dict[str, Any]:
    """Every world's answer for every trial that has its baseline step in the trial log, all in one go: the
    caller saves them once and never decides a trial twice (scripts/sensor_replay.py). Raises ReplayError when
    the replay can't run, and trial_log.TrialLogError when the trial log's chain is broken. It never reads the
    secret order."""
    lines = trial_log.verify_chain(paths.log)
    states = tr.read_states(paths.log, session)
    try:
        table = load_table(session, sessions_dir=paths.sessions_dir)
    except HitTableError as exc:
        raise ReplayError(f"no hit table for session {session}: {exc}") from None
    if table.mock or table.session != session:
        raise ReplayError(f"no hit table for session {session}")
    try:
        frozen = load_baseline(table.player, paths.baselines_dir)
    except BaselineError as exc:
        raise ReplayError(str(exc)) from None
    if frozen is None:
        raise ReplayError(f"there is no frozen baseline for {table.player}, so there is nothing to build each world's "
                          "baseline from")
    if frozen.mock or session in frozen.sessions:
        raise ReplayError(f"the frozen baseline is not one built from the training sessions alone "
                          f"({', '.join(frozen.sessions) or 'MOCK'})")
    tables = training_tables(frozen, paths.sessions_dir, table.player)
    worlds: dict[str, Any] = {}
    checks: dict[str, Any] = {}
    with tempfile.TemporaryDirectory(prefix="ghost-sensors-") as tmp:
        for world in WORLDS:
            scratch = Path(tmp) / world.key
            baseline = world_baseline(frozen, tables, world)
            write_sessions(scratch / "sessions", tables, world)
            if world.key == CONTROL:
                # The control's baseline and tables should be the trial's own. When they aren't (the training
                # sessions were measured again after the baseline was frozen), the result says so.
                checks["baseline_reproduces_frozen"] = baseline.to_json() == frozen.to_json()
                checks["tables_copy_exactly"] = all(
                    _same_rows(rows, load_table(s, sessions_dir=scratch / "sessions", player=table.player).rows)
                    for s, rows in tables.items())
            trials: dict[str, Any] = {}
            for trial in tr.TRIAL_IDS:
                base = states[trial].steps.get("baseline")
                if base is None:
                    continue  # the trial never got as far as its baseline balls: there is nothing to decide on
                try:
                    frozen_table = world_table(table, world, str(base["last_hit"]))
                except tr.TrialRunError as exc:
                    raise ReplayError(f"{trial}: {exc}") from None
                trials[trial] = decide(world, frozen_table, baseline, trial, list(base["hit_ids"]),
                                       scratch=scratch, clock=clock)
            worlds[world.key] = {"name": world.name, "what": world.what, "hidden": list(world.hidden),
                                 "trials": trials}
    last = trial_log.read_log(paths.log)[-1] if lines else {}
    return {
        "format": FORMAT, "session": session, "player": table.player, "decider": DECIDER,
        "decided_at": clock().isoformat(timespec="seconds"),
        "worlds": worlds,
        "trials_decided": sorted(worlds[CONTROL]["trials"]),
        "trials_without_baseline": [t for t in tr.TRIAL_IDS if t not in worlds[CONTROL]["trials"]],
        "baseline": {"sessions": list(frozen.sessions), "built": frozen.built, "clean_drives": frozen.drives,
                     **checks},
        "inputs": {"trial_log_lines": lines, "trial_log_last_hash": last.get("hash"),
                   "hit_table_sha256": hit_table_hash(paths.sessions_dir, session),
                   "hit_table_rows": len(table.rows)},
    }


def trials_finished(paths: tr.TrialPaths, session: str) -> tuple[list[str], list[str]]:
    """(the trials whose last step is in the trial log, the rest), from the log alone."""
    states = tr.read_states(paths.log, session)
    done = [t for t in tr.TRIAL_IDS if states[t].phase == "done"]
    return done, [t for t in tr.TRIAL_IDS if t not in done]


def load_answers(path: Path, session: str) -> dict[str, Any] | None:
    """The answers on file, or None when there are none yet. Raises ReplayError when the file is not this
    session's, or its answers no longer match the hash written with them."""
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ReplayError(f"can't read the answers in {path}: {exc}") from None
    if not isinstance(data, dict) or data.get("format") != FORMAT or data.get("session") != session:
        raise ReplayError(f"{path} is not a format-{FORMAT} replay of session {session}")
    if not isinstance(data.get("worlds"), dict) or digest(data) != data.get("sha256"):
        raise ReplayError(f"the answers in {path} were changed after they were written: their hash no longer matches")
    return data


def save_answers(path: Path, answers: dict[str, Any]) -> Path:
    """Seal the answers with their hash and write them once. They go to a temporary file beside the place, which
    is then hard-linked into place: that fails when answers are already there, so the first answers are never
    written over, even by two runs at the same moment. Raises ReplayError when answers are already on file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    answers["sha256"] = digest(answers)
    text = json.dumps(answers, indent=1, ensure_ascii=False) + "\n"
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with tmp.open("w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        try:
            os.link(tmp, path)
        except FileExistsError:
            raise ReplayError(f"answers are already on file in {path}: the first answers stand, and these were not "
                              "saved") from None
        except OSError:  # a disk that can't hard-link: create the file itself, still refusing to write over one
            try:
                with path.open("x", encoding="utf-8") as f:
                    f.write(text)
            except FileExistsError:
                raise ReplayError(f"answers are already on file in {path}: the first answers stand, and these were "
                                  "not saved") from None
    finally:
        tmp.unlink(missing_ok=True)
    return path


__all__ = ["CONTROL", "DECIDER", "FORMAT", "ReplayError", "WORLDS", "WORLD_KEYS", "World", "decide", "digest",
           "found_by", "hit_table_hash", "load_answers", "mask", "replay", "save_answers", "training_tables",
           "trials_finished", "world_baseline", "world_table", "write_sessions"]
