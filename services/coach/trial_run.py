"""The blind trials on court, one step at a time (claim C1, Prompt 12). Owner: aryan.

scripts/blind_trial.py is the command. This module is the routine it runs, and what makes it safe to stop.

Files (a dry run keeps its own copies under data/processed/trials-dryrun/<session>/, see TrialPaths.dry):

    data/processed/trials/order.json         the secret order, {"T01": "late", ...}, four of each condition.
                                             Only this routine (for the instruction screen) and the scorer read
                                             it, never the coach. Written once, never rolled again.
    data/processed/trials/order.salt         the random salt of the order's commitment (secret too)
    data/processed/trials/predictions.jsonl  the trial log (coach/trial_log.py), every line chained to the last

The order's commitment (SHA-256 of the order and its salt) is the first line written to the trial log, so
after the trials anyone can check the order wasn't changed once the results were known.

Each trial (T01 to T20, in that order; the conditions behind them are random):

1. instruction  The screen shows the trial and its condition in large type. The player sets GhostCapture's
                block to the trial (T07) and hits 5 baseline balls with the condition.
2. baseline     The routine waits until the hit table has the trial's 5 baseline drives (measure.build puts
                them there; --build runs it when a new clip arrives).
3. coach        The coach gets only the measurements: a new conversation, blind, pinned to this one trial
                (coach/tools.py). It names one fix and logs its prediction (log_prediction), or declines.
                --offline (no internet): the code's top fix is logged instead, and Claude's turn on the same
                balls is replayed later with `replay` and written as a REPLAYED line.
4. cue          The screen shows the fix in cyan (PREDICTED) and the cue is spoken. The player hits 5 retest
                balls, keeping the condition and changing only what the cue says.
5. retest       The code picks the 5 retest drives (the ones after the last hit in the table when the
                prediction was logged) and records the measured change (compare_retest). After a decline the
                player still hits 5 more balls, which are not scored.
6. done         The trial's time, and the log's last hash to put somewhere off this computer.

Stop and restart: each step is a "trial_step" line in the trial log, written when the step is over, and the
balls are in the hit table. A restart reads those two and carries on where each trial was: it never shows a
trial's coach a second time once it has answered, never logs a second answer (log_prediction refuses one),
and never scores a retest twice. A coach turn cut off before it answered is run again, because no answer
was logged. A turn that ended without an answer is "no answer" (a miss on a fault trial) and is not run again.

The step lines name the trial, never its condition. Nothing here hands the order to the coach: the coach's
only inputs are the trial's name and the tools.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import random
import secrets
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol

from coach import trial_log
from coach.baseline import BASELINES_DIR
from coach.baseline import load as load_baseline
from coach.height_lock import HeightLockError
from coach.height_lock import load as load_height_lock
from coach.hits import PROCESSED_SESSIONS, RAW_SESSIONS, REPO_ROOT, HitTable, HitTableError, finite, load_table
from coach.tools import (
    PLAYERS_DIR, PREDICTIONS_FILE, TRIALS_DIR, BlindTrialError, CoachTools, ToolContext, ToolInputError,
    check_blind_table,
)
from coach.trial_design import BASELINE_BALLS, CONDITIONS, RETEST_BALLS, TRIALS
from coach.trial_score import check_order

ORDER_FILE = "order.json"
SALT_FILE = "order.salt"
STEP_KIND = trial_log.STEP
REPLAY_KIND = trial_log.REPLAY
ORDER_KIND = trial_log.ORDER
REPLAYED = "REPLAYED"
CLAUDE = "claude"
CODE = "code (offline)"
DRY_ROOT = REPO_ROOT / "data" / "processed" / "trials-dryrun"
RUNNER_LOCK = "runner.lock"  # held by the one trial runner going on a trials folder (one_runner)
TRIAL_IDS: tuple[str, ...] = tuple(f"T{i:02d}" for i in range(1, TRIALS + 1))
BUILD_GAP_S = 20.0  # --build: at most one measure.build run every this many seconds

# What the screen tells the player for each condition: a title in large type and one line.
CONDITION_SCREEN: dict[str, tuple[str, str]] = {
    "late": ("LATE CONTACT", "Let the ball come back further than usual: meet it late, level with your front foot "
                             "or behind it."),
    "early": ("EARLY CONTACT", "Meet the ball early, further in front of your front foot than usual."),
    "open": ("OPEN FACE", "Tilt the racket face up (open) at contact."),
    "closed": ("CLOSED FACE", "Tilt the racket face down (closed) at contact."),
    "normal": ("PLAY NORMALLY", "Your usual straight drive."),
}
assert set(CONDITION_SCREEN) == set(CONDITIONS)

# A cue in plain words for each fix, when the coach's own cue is missing: offline, or a turn cut off after its
# prediction was logged. No numbers, at most twelve words, like the coach's cues.
CODE_CUES: dict[str, str] = {
    "contact_forward": "Meet the ball further in front of your front foot.",
    "contact_back": "Let the ball come back further before you hit it.",
    "close_face": "Roll the wrist over a little more through contact.",
    "open_face": "Roll the wrist over a little less through contact.",
    "firm_wrist": "Keep the wrist firm through contact.",
    "turn_shoulders_more": "Keep your chest turned to the side wall through contact.",
    "turn_shoulders_less": "Let your chest come round a little more at contact.",
    "straighten_elbow": "Reach a little further with the arm at contact.",
    "bend_elbow": "Keep a little more bend in the elbow at contact.",
    "close_stance": "Step across a little more with your front foot.",
    "hold_wrist_cock": "Keep the wrist cocked until contact.",
}
# What the fix changes, in plain words, for the ghost card (size and unit come from the prediction line).
FIX_WORDS: dict[str, str] = {
    "contact_forward": "meet the ball further forward", "contact_back": "let the ball come further back",
    "close_face": "roll the forearm over more (face down)", "open_face": "roll the forearm over less (face up)",
    "firm_wrist": "less forearm roll (firm wrist)", "turn_shoulders_more": "more shoulder turn held at contact",
    "turn_shoulders_less": "less shoulder turn held at contact", "straighten_elbow": "a straighter elbow",
    "bend_elbow": "more bend in the elbow", "close_stance": "a more closed stance",
    "hold_wrist_cock": "keep the wrist cocked",
}
OFFLINE_HYPOTHESIS = ("Logged offline on court: the code's top fix, written before the retest. Claude's turn on "
                      "the same balls is replayed afterwards.")


class TrialRunError(RuntimeError):
    """The trials can't go on; the message says what to do."""


class StopRequested(Exception):
    """The operator asked to stop. Everything done so far is on disk."""


class RunnerBusy(TrialRunError):
    """Another trial runner is going on the same trial log."""


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def trial_message(trial: str) -> str:
    """The coach's whole brief for one trial: its name and nothing else (the tools give the measurements)."""
    return (f"Trial {trial}: the baseline balls of this trial are in the hit table. Coach them: name the one fix "
            "you can back and log your prediction, or say you have none.")


# ---- where everything lives ---------------------------------------------------------------------------

@dataclass(frozen=True)
class TrialPaths:
    trials_dir: Path = TRIALS_DIR
    sessions_dir: Path = PROCESSED_SESSIONS
    baselines_dir: Path = BASELINES_DIR
    players_dir: Path = PLAYERS_DIR
    runs_dir: Path | None = None  # None: the coach's default, public/agent-runs
    raw_sessions_dir: Path = RAW_SESSIONS
    dry_run: bool = False

    @property
    def order(self) -> Path:
        return self.trials_dir / ORDER_FILE

    @property
    def salt(self) -> Path:
        return self.trials_dir / SALT_FILE

    @property
    def log(self) -> Path:
        return self.trials_dir / PREDICTIONS_FILE

    @classmethod
    def dry(cls, session: str, root: Path = DRY_ROOT) -> TrialPaths:
        """A dry run's own folder: its order, log, hit tables, baseline, notebook and agent recordings, so a
        rehearsal never touches the real trial log or the recordings C5 scores."""
        base = root / session
        return cls(trials_dir=base / "trials", sessions_dir=base / "sessions", baselines_dir=base / "baselines",
                   players_dir=base / "players", runs_dir=base / "agent-runs", raw_sessions_dir=base / "raw",
                   dry_run=True)


def remove_dry_run(session: str, root: Path = DRY_ROOT) -> bool:
    """Delete one dry run's folder (only ever under the dry-run root). True when there was one."""
    base = (root / session).resolve()
    if base.parent != root.resolve() or not session or "/" in session or session.startswith("."):
        raise TrialRunError(f"{session!r} is not a dry run's folder name")
    if not base.exists():
        return False
    shutil.rmtree(base)
    return True


# ---- the secret order -----------------------------------------------------------------------------------

def make_order(rng: random.Random | None = None) -> dict[str, str]:
    """T01 to T20 with four of each condition, shuffled by the system's random source (or rng, for tests)."""
    conditions = [c for c in CONDITIONS for _ in range(TRIALS // len(CONDITIONS))]
    (rng or secrets.SystemRandom()).shuffle(conditions)
    return check_order(dict(zip(TRIAL_IDS, conditions)))


def commitment(order: dict[str, str], salt: str) -> str:
    text = json.dumps(dict(sorted(order.items())), sort_keys=True, separators=(",", ":")) + "\n" + salt
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _write_secret(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)  # never overwrite, readable by the owner only
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(text)


def _session_lines(paths: TrialPaths, session: str) -> list[dict[str, Any]]:
    return [e for e in trial_log.read_log(paths.log) if e.get("session") == session]


def create_order(paths: TrialPaths, session: str, *, rng: random.Random | None = None,
                 clock: Callable[[], datetime] = utc_now) -> dict[str, Any]:
    """Make and store the secret order, and write its commitment to the trial log. Refuses when an order
    exists, or when the log already holds this session's trials (the order was lost: never roll a new one)."""
    if paths.order.exists():
        raise TrialRunError(f"there is already a secret order ({paths.order.name}); it is never made twice")
    trial_log.verify_chain(paths.log)
    if any(e.get("kind") != ORDER_KIND and e.get("trial") for e in _session_lines(paths, session)):
        raise TrialRunError(f"the trial log already has trials for {session} but there is no order file: "
                            "find the order; never make a new one for trials already played")
    order = make_order(rng)
    salt = secrets.token_hex(16)
    _write_secret(paths.order, json.dumps(order, indent=1) + "\n")
    _write_secret(paths.salt, salt + "\n")
    return trial_log.append(paths.log, {
        "kind": ORDER_KIND, "id": f"order-{uuid.uuid4().hex[:10]}", "time": clock().isoformat(timespec="seconds"),
        "session": session, "trials": len(order), "sha256": commitment(order, salt), "dry_run": paths.dry_run,
        "note": "SHA-256 of the secret order (sorted, compact JSON), a newline and its salt; check it after the trials",
    })


def read_secret_order(paths: TrialPaths) -> dict[str, str]:
    """The order, for the instruction screen and the dry-run player only. Never pass it to the coach."""
    try:
        return check_order(json.loads(paths.order.read_text(encoding="utf-8")))
    except (OSError, json.JSONDecodeError) as exc:
        raise TrialRunError(f"can't read the secret order: {exc}") from None


def check_commitment(log_path: Path, order_path: Path, salt_path: Path | None = None,
                     session: str | None = None) -> dict[str, Any]:
    """Does the order on disk match the commitment written before the trials? For trial_report."""
    salt_path = salt_path or order_path.parent / SALT_FILE
    lines = [e for e in trial_log.read_log(log_path) if e.get("kind") == ORDER_KIND
             and (session is None or e.get("session") == session)]
    if not lines:
        return {"status": "no commitment in the trial log",
                "note": "the order was made before blind_trial.py wrote commitments, or by hand"}
    if not salt_path.is_file():
        return {"status": "can't check: the salt file is missing", "committed": lines[0]["sha256"]}
    order = check_order(json.loads(order_path.read_text(encoding="utf-8")))
    got = commitment(order, salt_path.read_text(encoding="utf-8").strip())
    ok = got == lines[0]["sha256"]
    return {"status": "verified" if ok else "MISMATCH: the order file is not the one committed before the trials",
            "verified": ok, "committed": lines[0]["sha256"], "committed_at": lines[0].get("time")}


# ---- where each trial is ----------------------------------------------------------------------------

@dataclass
class TrialState:
    trial: str
    steps: dict[str, dict[str, Any]] = field(default_factory=dict)  # step -> its first line
    resumes: int = 0
    decision: dict[str, Any] | None = None  # the first prediction or decline: the one scored
    retest: dict[str, Any] | None = None  # the first retest line of that prediction
    replay: dict[str, Any] | None = None  # the first REPLAYED line

    @property
    def phase(self) -> str:
        if "done" in self.steps:
            return "done"
        if self.decision is not None or "coach" in self.steps:
            return "after"
        if "baseline" in self.steps:
            return "coach"
        return "baseline"

    @property
    def decided_by(self) -> str | None:
        return (self.steps.get("coach") or {}).get("decided_by")


def read_states(log_path: Path, session: str) -> dict[str, TrialState]:
    """Every trial's state in one pass over the log (trials with no line yet are in phase "baseline")."""
    states = {t: TrialState(t) for t in TRIAL_IDS}
    retests: dict[str, dict[str, Any]] = {}
    for e in trial_log.read_log(log_path):
        if e.get("kind") == "retest" and e.get("prediction_id"):
            retests.setdefault(str(e["prediction_id"]), e)
        if e.get("session") != session or e.get("trial") not in states:
            continue
        st = states[e["trial"]]
        kind = e.get("kind")
        if kind == STEP_KIND:
            if e.get("step") == "resumed":
                st.resumes += 1
            else:
                st.steps.setdefault(str(e.get("step")), e)
        elif kind in trial_log.DECISIONS and st.decision is None:
            st.decision = e
        elif kind == REPLAY_KIND and st.replay is None:
            st.replay = e
    for st in states.values():
        if st.decision is not None and st.decision.get("kind") == "prediction":
            st.retest = retests.get(str(st.decision.get("id")))
    return states


# ---- the coach's turn -------------------------------------------------------------------------------

@dataclass
class Outcome:
    answer: str  # "prediction", "decline" or "no answer"
    decided_by: str
    decision_id: str | None = None
    fix: str | None = None
    cue: str | None = None
    cue_source: str | None = None  # "coach" or "code"
    run_id: str | None = None
    why: str | None = None
    retry: bool = False  # cut off by a technical fault before any answer: the turn may run again
    seconds: float | None = None


class Agent(Protocol):
    decided_by: str

    def decide(self, ctx: ToolContext, trial: str, hit_ids: list[str]) -> Outcome: ...


def _decision(ctx: ToolContext, trial: str) -> dict[str, Any] | None:
    return trial_log.decided(ctx.trials_dir / PREDICTIONS_FILE, ctx.table.session, trial)


class ClaudeAgent:
    """Claude's turn, the same SessionAgent the app runs. client=None makes a real client (ANTHROPIC_API_KEY);
    tests pass a fake one."""

    decided_by = CLAUDE

    def __init__(self, client: Any = None, runs_dir: Path | None = None, record: bool = True,
                 reference: Any = "auto") -> None:
        self.client, self.runs_dir, self.record, self.reference = client, runs_dir, record, reference

    def decide(self, ctx: ToolContext, trial: str, hit_ids: list[str]) -> Outcome:
        from coach.session_agent import RUNS_DIR, SessionAgent  # noqa: PLC0415 - the SDK only when Claude runs

        start = time.monotonic()
        agent = SessionAgent(ctx=ctx, client=self.client, record=self.record, runs_dir=self.runs_dir or RUNS_DIR,
                             reference=self.reference)
        try:
            events = list(agent.run_turn(trial_message(trial)))
        except Exception as exc:  # noqa: BLE001 - any fault mid-turn: what was logged stands, the rest may run again
            events = [{"type": "error", "kind": "api", "message": f"the turn stopped: {type(exc).__name__}: {exc}"}]
        done = next((e for e in reversed(events) if e.get("type") == "done"), {})
        errors = [e for e in events if e.get("type") == "error"]
        decision = _decision(ctx, trial)
        seconds = round(time.monotonic() - start, 2)
        if decision is None:
            api = [e for e in errors if e.get("kind") in ("api", "hit_table")]
            why = "; ".join(str(e.get("message")) for e in errors) or "the turn ended without a prediction or decline"
            return Outcome("no answer", CLAUDE, run_id=agent.run_id, why=why, retry=bool(api), seconds=seconds)
        cue = done.get("cue") if decision.get("kind") == "prediction" else None
        return Outcome(decision["kind"], CLAUDE, decision_id=decision.get("id"), fix=decision.get("fix"),
                       cue=cue, cue_source="coach" if cue else None, run_id=agent.run_id,
                       why="; ".join(str(e.get("message")) for e in errors) or None, seconds=seconds)


class CodeAgent:
    """--offline: the code's top fix (find_smallest_fix's first backed change) is logged with log_prediction,
    or a decline when it backs none. No Claude, no internet."""

    decided_by = CODE

    def decide(self, ctx: ToolContext, trial: str, hit_ids: list[str]) -> Outcome:
        start = time.monotonic()
        ctx.new_turn()
        tools = CoachTools(ctx)
        try:
            found = tools.find_smallest_fix(hit_ids)
        except ToolInputError as exc:
            return Outcome("no answer", CODE, why=str(exc), seconds=round(time.monotonic() - start, 2))
        ctx.allowed.add_result(found)
        refused: list[str] = []
        for cand in (c for c in found["candidates"] if c.get("backed")):
            try:
                res = tools.log_prediction(hit_ids, cand["fix"], float(cand["size"]["value"]), OFFLINE_HYPOTHESIS)
            except ToolInputError as exc:
                refused.append(f"{cand['fix']}: {exc}")
                continue
            return Outcome("prediction", CODE, decision_id=res["prediction_id"], fix=cand["fix"],
                           cue=CODE_CUES.get(cand["fix"]), cue_source="code",
                           seconds=round(time.monotonic() - start, 2))
        line = tools.log_decline()
        why = "the code backed no change" if found.get("decline") else "; ".join(refused) or "no backed change"
        return Outcome("decline", CODE, decision_id=None if line is None else line["id"], why=why,
                       seconds=round(time.monotonic() - start, 2))


# ---- the screen, the voice and the operator ------------------------------------------------------------

class Screen(Protocol):
    def show(self, view: dict[str, Any]) -> None: ...


class Speaker(Protocol):
    def say(self, text: str) -> None: ...


class Operator(Protocol):
    """The person running the trials: interactive at the court, automatic in tests and auto dry runs."""

    auto: bool

    def ready(self, text: str) -> None: ...  # wait for Enter (the dry-run court's "I've hit them")

    def poll(self) -> str | None: ...  # a key typed while waiting: "s" skip, "q" stop, or None

    def choose(self, text: str, options: dict[str, str], default: str) -> str: ...

    def next_trial(self, text: str) -> None: ...

    def say(self, text: str) -> None: ...  # a line in the terminal


class Court(Protocol):
    label: str

    def hit(self, trial: str, phase: str, n: int | None = None) -> list[str]: ...


class NullScreen:
    def __init__(self) -> None:
        self.views: list[dict[str, Any]] = []

    def show(self, view: dict[str, Any]) -> None:
        self.views.append(view)


class NullSpeaker:
    def __init__(self) -> None:
        self.said: list[str] = []

    def say(self, text: str) -> None:
        self.said.append(text)


class AutoOperator:
    """No questions: Enter is pressed at once, nothing is skipped, an API failure retries then goes offline."""

    auto = True

    def __init__(self, echo: Callable[[str], None] | None = None) -> None:
        self.echo = echo or (lambda s: None)

    def ready(self, text: str) -> None:
        self.echo(text)

    def poll(self) -> str | None:
        return None

    def choose(self, text: str, options: dict[str, str], default: str) -> str:
        self.echo(f"{text} -> {options[default]}")
        return default

    def next_trial(self, text: str) -> None:
        self.echo(text)

    def say(self, text: str) -> None:
        self.echo(text)


# ---- measuring on court ---------------------------------------------------------------------------------

class Builder:
    """--build: run measure.build on the trial session's raw folder whenever a clip newer than the hit table
    arrives, at most once every BUILD_GAP_S seconds."""

    def __init__(self, raw_dir: Path, table_path: Path, run: Callable[[list[str]], int] | None = None,
                 mono: Callable[[], float] = time.monotonic) -> None:
        self.raw_dir, self.table_path, self.mono = raw_dir, table_path, mono
        self.run = run or (lambda cmd: subprocess.call(cmd, cwd=REPO_ROOT / "services"))
        self.last = -1e9

    def newest_clip(self) -> float | None:
        if not self.raw_dir.is_dir():
            return None
        times = [p.stat().st_mtime for p in self.raw_dir.rglob("*")
                 if p.is_file() and p.suffix.lower() in (".mov", ".mp4", ".m4v", ".wav", ".json", ".zip")]
        return max(times) if times else None

    def maybe_build(self) -> bool:
        newest = self.newest_clip()
        if newest is None or self.mono() - self.last < BUILD_GAP_S:
            return False
        if self.table_path.is_file() and self.table_path.stat().st_mtime >= newest:
            return False
        self.last = self.mono()
        self.run([sys.executable, "-m", "measure.build", str(self.raw_dir)])
        return True


# ---- the routine ------------------------------------------------------------------------------------------

def ghost_card(pred: dict[str, Any]) -> dict[str, Any]:
    """What the screen shows of a logged prediction: the fix in words, its size and the PREDICTED gain."""
    g, rg = pred.get("gain_cm") or {}, pred.get("retest_gain_cm") or {}
    return {"fix": pred.get("fix"), "words": FIX_WORDS.get(str(pred.get("fix")), str(pred.get("fix"))),
            "size": pred.get("size"), "unit": pred.get("size_unit"), "column": pred.get("column"),
            "gain_cm": g.get("middle"), "gain_low_cm": g.get("low"), "gain_high_cm": g.get("high"),
            "retest_low_cm": rg.get("low"), "retest_high_cm": rg.get("high"), "label": "PREDICTED",
            "basis": pred.get("basis")}


class TrialRunner:
    """Runs the trials (see the module docstring). Every outside thing is passed in, so tests run it with a
    fake coach, a dry-run court and no screen."""

    def __init__(self, paths: TrialPaths, session: str, *, agent: Agent, screen: Screen | None = None,
                 speaker: Speaker | None = None, operator: Operator | None = None, court: Court | None = None,
                 builder: Builder | None = None, clock: Callable[[], datetime] = utc_now, poll_s: float = 2.0,
                 sleep: Callable[[float], None] = time.sleep, max_tries: int = 2,
                 fallback: Agent | None = None, label: str | None = None) -> None:
        self.paths, self.session, self.agent = paths, session, agent
        self.screen = screen or NullScreen()
        self.speaker = speaker or NullSpeaker()
        self.operator = operator or AutoOperator()
        self.court, self.builder, self.clock, self.poll_s, self.sleep = court, builder, clock, poll_s, sleep
        self.max_tries = max_tries
        self.fallback = fallback if fallback is not None else CodeAgent()
        self.label = label or ("DRY RUN" if paths.dry_run else None)
        self.order = read_secret_order(paths)

    # ---- small pieces ----------------------------------------------------------------------------

    def _now(self) -> str:
        return self.clock().isoformat(timespec="milliseconds")

    def step(self, trial: str, step: str, **extra: Any) -> dict[str, Any]:
        """A trial_step line: never the condition, only the trial and what happened."""
        return trial_log.append(self.paths.log, {
            "kind": STEP_KIND, "id": f"step-{uuid.uuid4().hex[:10]}", "time": self._now(), "session": self.session,
            "trial": trial, "step": step, "dry_run": self.paths.dry_run, **extra})

    def state(self, trial: str) -> TrialState:
        return read_states(self.paths.log, self.session)[trial]

    def table(self) -> HitTable | None:
        try:
            return load_table(self.session, sessions_dir=self.paths.sessions_dir)
        except HitTableError:
            return None

    def drives(self, table: HitTable | None, trial: str, after: str | None = None) -> list[dict[str, Any]]:
        """The trial's drives in table order, only those after hit `after` when given."""
        if table is None:
            return []
        rows = table.rows
        if after is not None:
            ids = [str(r["hit_id"]) for r in rows]
            rows = rows[ids.index(after) + 1:] if after in ids else []
        return [r for r in rows if str(r.get("block")) == trial and r.get("event", "drive") == "drive"]

    def context(self, trial: str) -> ToolContext:
        table = self.table()
        if table is None:
            raise TrialRunError(f"there is no hit table for {self.session} yet")
        ctx = ToolContext(table=table, trials_dir=self.paths.trials_dir, players_dir=self.paths.players_dir,
                          baselines_dir=self.paths.baselines_dir, sessions_dir=self.paths.sessions_dir,
                          clock=self.clock, blind=True)
        ctx.pin_trial(trial)
        return ctx

    def view(self, trial: str, stage: str, **extra: Any) -> dict[str, Any]:
        title, line = CONDITION_SCREEN[self.order[trial]]
        v = {"stage": stage, "trial": trial, "index": TRIAL_IDS.index(trial) + 1, "of": len(TRIAL_IDS),
             "condition_title": title, "condition_text": line, "session": self.session, "label": self.label,
             "block_hint": f"GhostCapture block: {trial}", **extra}
        return v

    def show(self, trial: str, stage: str, **extra: Any) -> dict[str, Any]:
        v = self.view(trial, stage, **extra)
        self.screen.show(v)
        return v

    def wait(self, trial: str, stage: str, check: Callable[[], tuple[bool, dict[str, Any]]],
             skippable: bool = True) -> bool:
        """Poll until check() is done. True when done, False when the operator skipped. "q" stops."""
        if not self.operator.auto:
            how = ("the dry-run court adds them" if self.court is not None else
                   "--build measures each new clip" if self.builder is not None else
                   f"measure each clip: python -m measure.build {self.paths.raw_sessions_dir / self.session}")
            self.operator.say(f"{trial}: waiting for the {stage} balls in the hit table ({how}). "
                              "Type s then Enter to skip, q then Enter to stop.")
        while True:
            if self.builder is not None:
                self.builder.maybe_build()
            done, info = check()
            self.show(trial, stage, **info)
            if done:
                return True
            key = self.operator.poll()
            if key == "q":
                raise StopRequested()
            if key == "s" and skippable:
                return False
            if self.operator.auto:  # the court has played already: nothing more is coming
                raise TrialRunError(f"{trial}: stuck at {stage} in an auto run ({info.get('balls')})")
            self.sleep(self.poll_s)

    # ---- the trials -----------------------------------------------------------------------------

    def run(self, trials: list[str] | None = None) -> list[dict[str, Any]]:
        """Run every trial not done yet, in T01 to T20 order (or just `trials`). Returns one summary per trial run."""
        out = []
        for trial in trials or list(TRIAL_IDS):
            if self.state(trial).phase == "done":
                continue
            out.append(self.run_trial(trial))
        left = [t for t, s in read_states(self.paths.log, self.session).items() if s.phase != "done"]
        self.screen.show({"stage": "finished", "session": self.session, "label": self.label,
                          "left": left, "anchor": self._anchor()})
        return out

    def _anchor(self) -> str | None:
        try:
            return trial_log.anchor_line(self.paths.log)
        except trial_log.TrialLogError:
            return None

    def run_trial(self, trial: str) -> dict[str, Any]:
        st = self.state(trial)
        if st.steps:
            self.step(trial, "resumed", phase=st.phase)
        if "instruction" not in st.steps:
            self.show(trial, "instruction", balls={"have": 0, "need": BASELINE_BALLS})
            self.step(trial, "instruction")
        if st.phase == "baseline":
            if not self._baseline(trial):
                self.operator.say(f"{trial} skipped while waiting for its baseline balls; run it again later.")
                return {"trial": trial, "skipped": True}
            st = self.state(trial)
        if st.phase == "coach":
            self._coach(trial, st)
            st = self.state(trial)
        result = self._after(trial, st)
        st = self.state(trial)
        start = datetime.fromisoformat(st.steps["instruction"]["time"])
        seconds = round((self.clock() - start).total_seconds(), 2)
        self.step(trial, "done", seconds=seconds, resumes=st.resumes)
        anchor = self._anchor()
        self.show(trial, "done", result=result, seconds=seconds, anchor=anchor)
        self.operator.say(f"{trial} done in {seconds:.1f} s. Put this line somewhere off this computer: {anchor}")
        self.operator.next_trial("Press Enter for the next trial (Ctrl-C stops; run the same command to carry on).")
        return {"trial": trial, "seconds": seconds, "resumes": st.resumes, **result}

    def _baseline(self, trial: str) -> bool:
        if self.court is not None and len(self.drives(self.table(), trial)) < BASELINE_BALLS:
            self.show(trial, "instruction", balls={"have": len(self.drives(self.table(), trial)),
                                                    "need": BASELINE_BALLS})
            self.operator.ready(f"{trial}: hit the {BASELINE_BALLS} baseline balls, then press Enter "
                                f"(dry run: the court adds them).")
            have = len(self.drives(self.table(), trial))
            if have < BASELINE_BALLS:
                self.court.hit(trial, "baseline", BASELINE_BALLS - have)

        def check() -> tuple[bool, dict[str, Any]]:
            got = self.drives(self.table(), trial)
            walls = sum(finite(r.get("miss_m")) is not None for r in got)
            return len(got) >= BASELINE_BALLS, {"balls": {"have": len(got), "need": BASELINE_BALLS,
                                                          "with_wall_point": walls}}

        if not self.wait(trial, "baseline", check):
            return False
        table = self.table()
        assert table is not None
        got = self.drives(table, trial)
        self.step(trial, "baseline", hit_ids=[str(r["hit_id"]) for r in got], last_hit=str(table.rows[-1]["hit_id"]),
                  hits_in_table=len(table.rows),
                  with_wall_point=sum(finite(r.get("miss_m")) is not None for r in got))
        return True

    def _coach(self, trial: str, st: TrialState) -> None:
        hit_ids = list(st.steps["baseline"]["hit_ids"])
        agent: Agent = self.agent
        tries = 0
        while True:
            tries += 1
            self.show(trial, "coach", coach=agent.decided_by)
            try:
                ctx = self.context(trial)
            except (BlindTrialError, TrialRunError) as exc:
                raise TrialRunError(f"{trial}: the coach can't be given this hit table: {exc}") from None
            out = agent.decide(ctx, trial, hit_ids)
            if not out.retry:
                break
            self.operator.say(f"{trial}: the coach's turn failed before it answered ({out.why}).")
            if tries < self.max_tries:
                continue
            pick = self.operator.choose(
                f"{trial}: the coach could not answer.", {"r": "try Claude again", "o": "log the code's top fix "
                "now (offline) and replay Claude's turn later", "n": "no answer (a miss on a fault trial)"}, "o")
            if pick == "r":
                tries = 0
                continue
            if pick == "o":
                agent = self.fallback
                continue
            out = Outcome("no answer", agent.decided_by, why=out.why)
            break
        self.step(trial, "coach", answer=out.answer, decided_by=out.decided_by, decision_id=out.decision_id,
                  fix=out.fix, cue=out.cue, cue_source=out.cue_source, run_id=out.run_id, why=out.why,
                  agent_seconds=out.seconds, tries=tries)

    def _after(self, trial: str, st: TrialState) -> dict[str, Any]:
        decision, coach = st.decision, st.steps.get("coach") or {}
        base = st.steps["baseline"]
        if decision is not None and decision.get("kind") == "prediction":
            card = ghost_card(decision)
            cue = coach.get("cue") if coach.get("decision_id") == decision.get("id") else None
            source = "coach" if cue else "code"
            cue = cue or CODE_CUES.get(str(decision.get("fix")), "Make the change the ghost shows.")
            self.show(trial, "ghost", ghost=card, cue=cue, cue_source=source,
                      balls={"have": 0, "need": RETEST_BALLS})
            self.speaker.say(cue)
            if "cue" not in st.steps:
                self.step(trial, "cue", cue=cue, cue_source=source, decision_id=decision.get("id"))
            anchor = str(decision.get("last_hit_at_log") or base["last_hit"])
            retest = st.retest or self._retest(trial, decision, anchor, card, cue)
            measured = None if retest is None else retest.get("measured_gain_cm")
            if "retest" not in st.steps:
                self.step(trial, "retest", scored=retest is not None,
                          retest_id=None if retest is None else retest.get("id"),
                          why=None if retest is not None else "skipped before 5 retest drives had a wall point")
            return {"answer": "prediction", "fix": decision.get("fix"), "decided_by": coach.get("decided_by"),
                    "predicted_gain_cm": card["gain_cm"], "retest_range_cm": [card["retest_low_cm"],
                                                                               card["retest_high_cm"]],
                    "measured_gain_cm": measured,
                    "change_made_share": None if retest is None else retest.get("change_made_share")}
        answer = "decline" if decision is not None else "no answer"
        self.show(trial, "after", answer=answer, balls={"have": 0, "need": RETEST_BALLS})
        if "retest" not in st.steps:
            self._more_balls(trial, str(base["last_hit"]), answer)
            self.step(trial, "retest", scored=False, why=f"{answer}: the {RETEST_BALLS} balls after it are not scored")
        return {"answer": answer, "decided_by": coach.get("decided_by"), "why": coach.get("why")}

    def _court_hits(self, trial: str, after: str, text: str) -> None:
        if self.court is None:
            return
        have = len(self.drives(self.table(), trial, after=after))
        if have >= RETEST_BALLS:
            return
        self.operator.ready(text)
        have = len(self.drives(self.table(), trial, after=after))
        if have < RETEST_BALLS:
            self.court.hit(trial, "retest", RETEST_BALLS - have)

    def _retest(self, trial: str, decision: dict[str, Any], anchor: str, card: dict[str, Any],
                cue: str) -> dict[str, Any] | None:
        self._court_hits(trial, anchor, f"{trial}: hit the {RETEST_BALLS} retest balls, keeping the condition and "
                                        "changing only what the cue says, then press Enter.")
        ctx = self.context(trial)
        tools = CoachTools(ctx)
        found: dict[str, Any] = {}

        def check() -> tuple[bool, dict[str, Any]]:
            ctx.refresh()
            got = self.drives(ctx.table, trial, after=anchor)
            walls = sum(finite(r.get("miss_m")) is not None for r in got)
            info = {"ghost": card, "cue": cue, "balls": {"have": len(got), "need": RETEST_BALLS,
                                                         "with_wall_point": walls}}
            if walls < RETEST_BALLS:
                if len(got) >= RETEST_BALLS and self.operator.auto:
                    found["stuck"] = True  # no more balls are coming in an auto run
                    return True, info
                return False, info
            try:
                found["result"] = tools.compare_retest(str(decision["id"]))
            except ToolInputError as exc:
                info["note"] = str(exc)
                return False, info
            return True, info

        if not self.wait(trial, "retest", check) or "result" not in found:
            return None
        return self.state(trial).retest

    def _more_balls(self, trial: str, after: str, answer: str) -> None:
        self._court_hits(trial, after, f"{trial}: no fix this trial. Hit {RETEST_BALLS} more balls the same way, then "
                                       "press Enter.")

        def check() -> tuple[bool, dict[str, Any]]:
            got = self.drives(self.table(), trial, after=after)
            return len(got) >= RETEST_BALLS, {"answer": answer, "balls": {"have": len(got), "need": RETEST_BALLS}}

        self.wait(trial, "after", check)


# ---- before the trials, and after an offline day ---------------------------------------------------------

@contextlib.contextmanager
def one_runner(paths: TrialPaths) -> Iterator[None]:
    """Hold the trials folder for this runner alone. Two runners on one log would make the order twice or play the
    same trial's steps against each other, so the second one is refused (RunnerBusy) before it touches anything.
    The operating system lets the lock go when the runner stops, even by a crash, so it is never left behind.
    On a system without fcntl (Windows) it holds nothing."""
    paths.trials_dir.mkdir(parents=True, exist_ok=True)
    with open(paths.trials_dir / RUNNER_LOCK, "a+b") as handle:
        if not trial_log.flock(handle, 0.0):
            raise RunnerBusy(f"another blind_trial.py run is going on {paths.log}: stop it first (Ctrl-C in its "
                             "window), then run this again")
        yield


def preflight(paths: TrialPaths, session: str, *, offline: bool) -> list[str]:
    """Problems that would stop a trial, as plain sentences (empty when ready)."""
    problems = []
    if not paths.order.exists():
        problems.append("there is no secret order yet (run creates it)")
    try:
        trial_log.verify_chain(paths.log)
    except trial_log.TrialLogError as exc:
        problems.append(f"the trial log is broken: {exc}")
    else:
        drawn_for = [str(e.get("session")) for e in trial_log.read_log(paths.log) if e.get("kind") == ORDER_KIND]
        if paths.order.exists() and drawn_for and session not in drawn_for:
            problems.append(f"the secret order was drawn for {', '.join(drawn_for)}, not {session}: its commitment "
                            f"covers that session only, so run with --session {drawn_for[0]}")
    table: HitTable | None = None
    try:
        table = load_table(session, sessions_dir=paths.sessions_dir)
    except HitTableError:
        pass
    player = table.player if table is not None else "player1"
    baseline = load_baseline(player, paths.baselines_dir)
    if baseline is None:
        problems.append(f"there is no frozen baseline for {player}: build it from the training sessions first "
                        "(python -m coach.baseline <session> <session>)")
    elif table is not None:
        try:
            check_blind_table(table, baseline)
        except BlindTrialError as exc:
            problems.append(str(exc))
    # A height-slope lock file (coach/height_lock.py). No lock changes a prediction since 3 Dec 2026 and nothing
    # writes one, so there should be none, and none is fine. The coach still stops on one it can't read, or one
    # that names the trial's own session (tools.ToolContext), so a stray file is named here before the trial.
    clear_it = "No lock is used any more (docs/showcase/CLAIMS.md, C2): move or delete the file"
    try:
        lock = load_height_lock(player, paths.baselines_dir)
    except HeightLockError as exc:
        problems.append(f"a leftover height-slope lock file stops the coach: {exc}. {clear_it}")
    else:
        if lock is not None and session in lock.sessions:
            problems.append(f"a leftover height-slope lock file names {session} itself, and the coach stops a blind "
                            f"trial on that. {clear_it}")
    if "trial" not in session.lower():
        problems.append(f"the session name {session!r} should hold 'trial' (for example 2026-12-09-trial), so "
                        "every tool treats it as blind")
    if not offline and not os.environ.get("ANTHROPIC_API_KEY", "").strip():
        problems.append("ANTHROPIC_API_KEY is not set (it lives in .env.local): use --offline on a court with no "
                        "internet")
    return problems


def frozen_table(table: HitTable, last_hit: str) -> HitTable:
    """The table as it was when the baseline was measured: rows up to and including last_hit. Its source is
    not a hits.parquet, so the tools never read the file again (and never see the retest balls)."""
    ids = [str(r["hit_id"]) for r in table.rows]
    if last_hit not in ids:
        raise TrialRunError(f"hit {last_hit} is no longer in the hit table, so the baseline can't be rebuilt")
    rows = table.rows[: ids.index(last_hit) + 1]
    return HitTable(session=table.session, rows=rows, source=f"{table.source}#frozen-at-{last_hit}", mock=table.mock,
                    geometry=table.geometry, geometry_label=table.geometry_label, player=table.player)


def replay(paths: TrialPaths, session: str, agent: Agent, *, trials: list[str] | None = None,
           clock: Callable[[], datetime] = utc_now) -> list[dict[str, Any]]:
    """Claude's turn for each trial the code decided offline, on the hit table as it was when the baseline was
    measured (the retest balls hidden). Claude's answer goes into a scratch log, and one REPLAYED line per
    trial into the trial log. The on-court answer stays the trial's answer; the replay is reported beside it."""
    out = []
    states = read_states(paths.log, session)
    for trial in trials or list(TRIAL_IDS):
        st = states[trial]
        if st.decided_by != CODE or st.replay is not None or "baseline" not in st.steps:
            continue
        base = st.steps["baseline"]
        table = load_table(session, sessions_dir=paths.sessions_dir)
        frozen = frozen_table(table, str(base["last_hit"]))
        with tempfile.TemporaryDirectory(prefix="ghost-replay-") as scratch:
            ctx = ToolContext(table=frozen, trials_dir=Path(scratch) / "trials", players_dir=Path(scratch) / "players",
                              baselines_dir=paths.baselines_dir, sessions_dir=paths.sessions_dir, clock=clock,
                              blind=True)
            ctx.pin_trial(trial)
            got = agent.decide(ctx, trial, list(base["hit_ids"]))
            line = trial_log.decided(ctx.trials_dir / PREDICTIONS_FILE, session, trial)
        if got.retry:
            out.append({"trial": trial, "replayed": False, "why": got.why})
            continue
        entry: dict[str, Any] = {
            "kind": REPLAY_KIND, "label": REPLAYED, "id": f"replay-{uuid.uuid4().hex[:10]}",
            "time": clock().isoformat(timespec="seconds"), "session": session, "trial": trial,
            "replay_of": None if st.decision is None else st.decision.get("id"), "answer": got.answer,
            "decided_by": got.decided_by, "run_id": got.run_id, "hits_seen": len(frozen.rows), "why": got.why,
            "note": "Claude's turn run after the trial on the baseline balls alone, the retest balls hidden. It is "
                    "written after the result was known, so it is reported beside C1, never in it.",
        }
        if line is not None and line.get("kind") == "prediction":
            entry.update({k: line.get(k) for k in ("fix", "size", "size_unit", "column", "gain_cm", "retest_gain_cm",
                                                   "naive", "basis", "hypothesis")})
        written = trial_log.append(paths.log, entry)
        out.append({"trial": trial, "replayed": True, "answer": got.answer, "fix": entry.get("fix"),
                    "id": written["id"]})
    return out


def status(paths: TrialPaths, session: str) -> list[dict[str, Any]]:
    """Where each trial is, with no condition in sight."""
    rows = []
    for trial, st in read_states(paths.log, session).items():
        rows.append({"trial": trial, "phase": st.phase, "answer": None if st.decision is None else st.decision["kind"],
                     "decided_by": st.decided_by, "retested": st.retest is not None,
                     "replayed": None if st.replay is None else st.replay.get("answer"), "resumes": st.resumes,
                     "seconds": (st.steps.get("done") or {}).get("seconds")})
    return rows


__all__ = [
    "CLAUDE", "CODE", "CODE_CUES", "CONDITION_SCREEN", "ClaudeAgent", "CodeAgent", "AutoOperator", "Builder",
    "DRY_ROOT", "NullScreen", "NullSpeaker", "ORDER_KIND", "Outcome", "REPLAYED", "REPLAY_KIND", "RUNNER_LOCK",
    "RunnerBusy", "STEP_KIND", "StopRequested", "TRIAL_IDS", "TrialPaths", "TrialRunError", "TrialRunner", "TrialState",
    "check_commitment", "commitment", "create_order", "frozen_table", "make_order", "one_runner", "preflight",
    "read_secret_order",
    "read_states", "remove_dry_run", "replay", "status", "trial_message", "utc_now",
]
