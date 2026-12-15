"""The nine tools the Claude coach agent calls. Owner: aryan.

Code measures, Claude decides and explains. Every tool returns plain JSON in which every
number is an object {"value", "unit", "label"}, with "unc" when there is an uncertainty.
Labels: MEASURED (the measuring code produced it for that hit), PREDICTED (simulated, or a
change the code proposes), MOCK (from the made-up fixture), ASSUMED (a standard or an
assumption, never measured). Results from the fixture also say "mock": true at the top.

    get_session()                        who, where, and which measurements to trust today
    get_swing(hit_id)                    one row of the hit table
    get_history(n)                       the last n hits, simple trends, the player's notebook
    find_smallest_fix(hit_ids)           single changes, the backed ones first (a change from the usual swing first)
    simulate(hit_id, change, size)       the PREDICTED ball for one change
    show(view, hit_id, caption, ...)     put the ghost, the wall panel and a caption on screen
    log_prediction(hit_ids, fix, ...)    write the prediction down, chained (coach/trial_log.py)
    compare_retest(prediction_id)        the next 5 drives, picked by the code, against the logged prediction
    remember(note)                       one line in data/processed/players/<player>.json

Offered only when the session has tracking overlays (coach/vision_check.py, showcase add-on 3):

    check_tracking(hit_id)               a picture of one hit's tracking: contact frame | wall frame
    record_tracking_check(hit_id, ...)   Claude's three yes-or-no answers; a "no" leaves the hit out this turn

Offered only when analysis is on (GHOST_AGENT_ANALYSIS=1, or the model card session; never in a blind
trial) (coach/analysis.py, showcase add-on 2):

    run_analysis(code, purpose)          Claude's own statistics script on the hits, result tagged with its hash

Text Claude passes in (a caption, a hypothesis, a note) goes through the number checker
first: it may only hold numbers a tool returned in this turn.

The player's frozen baseline (coach/baseline.py) sets the own range, the usual swing a change is
measured from (the training days' Normal blocks), and one ball's miss spread. A change is backed
only when the low end of its PREDICTED gain beats what a 5-ball retest can detect, near swings
the player has played.

Blind trials (audit C4). A trial session is blind when GHOST_BLIND=1, when its name holds
"trial", or when any block is named like a trial (T01). Then:
- every block must be named T01 to T99 (or warmup), no text in the table may hold a condition
  word (late, early, open, closed, normal), and the player's frozen baseline must exist and
  must not include the trial session; otherwise the session is refused before Claude sees it;
- every tool result and tool error is scanned for the condition words, and one that holds one
  is withheld (text Claude passed in itself, such as a caption, is left out of the scan);
- one conversation is one trial: the trial named in the first message (T05), else the table's
  last block, and hits from any other block are refused, so Claude can't line up trials;
- get_session and get_history show only that trial's hits and no notebook, and remember is
  off, so no note carries one trial into the next.
Code strings never use the condition words: the training days' Normal blocks are "the usual
swing" in every tool result.

A feature a session left out on purpose (coach/hit_table.py LEFT_OUT: hand speed in a 4K60 session) is said where
it shows: get_swing gives the reason under "left_out", and find_smallest_fix lists it under "left_out_features"
(the fix finder sizes and judges the hits on the features every one of them has, coach/baseline.py) and, when a
stored learned model reads it, says the model was not used and the finder stayed on RULES.

compare_retest scores the next 5 drives with a measured wall point, picked by the code, and
refuses any other set (audit H7). On a real table they are the drives after the last hit that
was in the table when the prediction was logged, so they were played after it; on the MOCK
table they follow the prediction's own hits. Hits that struck the front wall past its middle
are not straight drives and are not coached (audit L3); a group of hits is judged by its median.

This module has no Anthropic SDK code. coach/session_agent.py wraps these methods as tools.
"""

from __future__ import annotations

import functools
import hashlib
import json
import math
import os
import re
import statistics
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from acoustic.geometry import SERVICE_LINE_M
from physics.ball import COURT_WIDTH_M, FRONT_OUT_M, TIN_M

from coach import analysis, own_swing, trial_log, vision_check
from coach.baseline import BASELINES_DIR, NEAR_K, Z80, Baseline, Noise, noise_for
from coach.baseline import for_table as baseline_for_table
from coach.height_lock import HeightLock, HeightLockError
from coach.height_lock import for_table as height_lock_for_table
from coach.hit_table import BALL, BODY, FEATURE_COLUMNS, TIMING, WATCH, unit_of
from coach.hits import PROCESSED_SESSIONS, REPO_ROOT, HitTable, HitTableError, features_left_out, finite, left_out
from coach.hits import load_table
from coach.numbers import AllowedNumbers, direction_word
from coach.rules_fix import (
    FIX_COLUMNS, ROLL_CLOSES, RULES_BASIS, FixError, change_for, hit_prediction, own_range, predict_change,
    smallest_fix,
)
from coach.trial_design import NAIVE_GUESS, RETEST_BALLS
from model.agent import fix_finder_basis, learned_finder, model_left_out

TRIALS_DIR = REPO_ROOT / "data" / "processed" / "trials"
PLAYERS_DIR = REPO_ROOT / "data" / "processed" / "players"
MOCK_DIR = REPO_ROOT / "data" / "processed" / "mock"  # practice on the MOCK table never touches the real logs
PREDICTIONS_FILE = "predictions.jsonl"

DECIMALS = {"m": 2, "cm": 0, "m/s": 1, "km/h": 0, "deg": 1, "deg/s": 0, "s": 3, "ms": 1, "%": 0}
MAX_NOTE_CHARS = 200
MAX_CAPTION_CHARS = 160
MAX_HITS_PER_CALL = 30
VIEWS = ("ghost", "wall", "both")
AUTO = "auto"  # ToolContext.baseline and .blind: work it out from the table
# Blind trials (audit C4): the words that would name a trial's condition, and the block names allowed.
CONDITION_WORDS = re.compile(r"\b(late|early|open|closed|normal)\b", re.IGNORECASE)
TRIAL_BLOCK = re.compile(r"^(T\d{2}|warm-?up)$", re.IGNORECASE)
BLIND_ENV = "GHOST_BLIND"
# A ball that strikes the front wall past its middle is a cross-court shot, not a straight drive (audit L3).
STRAIGHT_MAX_WALL_X_M = COURT_WIDTH_M / 2
# The direction word a signed number goes out with (audit H6), so the number checker can refuse a quote
# that says the opposite: VALUE_SENSE for a column's value, CHANGE_SENSE for a change in it (default
# "more"). The senses and their words are in coach/numbers.py.
VALUE_SENSE = {"hand_vs_front_foot_m": "front", "launch_dir_deg": "right"}
CHANGE_SENSE = {
    "hand_vs_front_foot_m": "forward", "launch_dir_deg": "rightward", "launch_elev_deg": "higher",
    "wall_y_m": "higher", "contact_height_m": "higher", "elbow_deg": "straighter", "stance_deg": "opens_stance",
    "forearm_roll_deg": "closes_face" if ROLL_CLOSES > 0 else "opens_face",
}

TOOL_NAMES = ("get_session", "get_swing", "get_history", "find_smallest_fix", "simulate", "show",
              "log_prediction", "compare_retest", "remember")
VISION_TOOL_NAMES = ("check_tracking", "record_tracking_check")
VISION_LOG = "vision_checks.jsonl"
ANALYSIS_TOOL_NAMES = ("run_analysis",)
ANALYSIS_ENV = "GHOST_AGENT_ANALYSIS"


class ToolInputError(ValueError):
    """Claude asked for something the tool cannot do. The message goes back to Claude."""


class BlindTrialError(HitTableError):
    """A blind trial's hit table could tell the coach the condition, or has no frozen baseline."""


def is_blind_table(table: HitTable) -> bool:
    if os.environ.get(BLIND_ENV, "").strip().lower() in ("1", "true", "yes"):
        return True
    if "trial" in table.session.lower():
        return True
    return any(re.match(r"^T\d{2}$", str(r.get("block") or "")) for r in table.rows)


def check_blind_table(table: HitTable, baseline: Baseline | None | str = None) -> None:
    """Refuse a blind trial table that could tell the coach the condition, or that has no frozen
    baseline to measure the trials against. The message goes to the person running the trial."""
    bad = [r for r in table.rows if not TRIAL_BLOCK.match(str(r.get("block") or ""))]
    if bad:
        raise BlindTrialError(
            f"blind trial: every block must be named T01 to T99 (or warmup), so that no block name can tell the "
            f"coach the condition. {len(bad)} hits are in other blocks, the first {bad[0]['hit_id']} in block "
            f"{bad[0].get('block')!r}. Rename the blocks in session.yaml and measure the session again.")
    if CONDITION_WORDS.search(table.session):
        raise BlindTrialError(f"blind trial: the session name {table.session!r} holds a word that could name a "
                              "condition. Rename the session and measure it again.")
    for r in table.rows:
        for k, v in r.items():
            if isinstance(v, str) and CONDITION_WORDS.search(v):
                raise BlindTrialError(f"blind trial: hit {r.get('hit_id')} has {k} {v!r}, which holds a word that "
                                      "could name the condition. Rename it and measure the session again.")
    if not isinstance(baseline, Baseline):
        raise BlindTrialError(
            f"blind trial: there is no frozen baseline for {table.player}, so the trials would be measured against "
            "the trial session itself. Build it from the training sessions first: python -m coach.baseline "
            "<session> <session>")
    if not baseline.mock and table.session in baseline.sessions:
        raise BlindTrialError(f"blind trial: the frozen baseline was built from this trial session "
                              f"({table.session}). Build it again from the training sessions only.")


WITHHELD = ("blind trial: the tool's answer held a word that could name the trial's condition, so it was "
            "withheld. Tell the player the trial's data needs checking before the trial goes on.")


def _echoes(args: tuple[Any, ...], kwargs: dict[str, Any]) -> set[str]:
    """The text Claude passed in, as given and as one line (a caption is echoed back one-lined)."""
    out: set[str] = set()
    for a in (*args, *kwargs.values()):
        for s in (a if isinstance(a, list) else [a]):
            if isinstance(s, str):
                out |= {s, " ".join(s.split())}
    return out


def _without(x: Any, echoes: set[str]) -> Any:
    if isinstance(x, str):
        return "" if x in echoes else x
    if isinstance(x, dict):
        return {k: _without(v, echoes) for k, v in x.items()}
    if isinstance(x, list):
        return [_without(v, echoes) for v in x]
    return x


def _guarded(fn: Callable[..., dict[str, Any]]) -> Callable[..., dict[str, Any]]:
    """In a blind trial, withhold any tool result or tool error that holds a word that could name the
    condition. Text Claude passed in itself (a caption) is left out of the scan."""
    @functools.wraps(fn)
    def tool(self: "CoachTools", *args: Any, **kwargs: Any) -> dict[str, Any]:
        if not self.ctx.blind:
            return fn(self, *args, **kwargs)
        try:
            result = fn(self, *args, **kwargs)
        except ToolInputError as exc:
            if CONDITION_WORDS.search(str(exc)):
                raise ToolInputError(WITHHELD) from None
            raise
        scanned = json.dumps(_without(result, _echoes(args, kwargs)), ensure_ascii=False, default=str)
        if CONDITION_WORDS.search(scanned):
            raise ToolInputError(WITHHELD)
        return result
    return tool


def source_label(table: HitTable) -> str:
    """Where the hit table came from, relative to the repo when it is inside it (no home folder names)."""
    path = Path(table.source)
    try:
        return str(path.resolve().relative_to(REPO_ROOT)) if path.is_absolute() else table.source
    except ValueError:
        return path.name


def _round(v: float, nd: int) -> float | int:
    r = round(v, nd)
    return int(r) if nd == 0 else r


def q(value: Any, unit: str, label: str, unc: Any = None, sense: str | None = None, size_sign: float | None = None,
      **extra: Any) -> dict[str, Any] | None:
    """A number the way the tools return it, or None when it was not measured. With a sense, the number
    gets the word it is quoted with ("direction": "further away"); a size (always positive) takes the
    way its fix changes the column from size_sign."""
    v = finite(value)
    if v is None:
        return None
    nd = DECIMALS.get(unit, 2)
    out: dict[str, Any] = {"value": _round(v, nd), "unit": unit, "label": label}
    u = finite(unc)
    if u is not None:
        out["unc"] = _round(u, nd)
    word = direction_word(sense, out["value"] * (1.0 if size_sign is None else size_sign))
    if word:
        out["direction"] = word
    out.update(extra)
    return out


def change_sense(column: str) -> str:
    return CHANGE_SENSE.get(column, "more")


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


@dataclass
class ToolContext:
    """What the tools share during one agent session."""

    table: HitTable
    trials_dir: Path = TRIALS_DIR
    players_dir: Path = PLAYERS_DIR
    allowed: AllowedNumbers = field(default_factory=AllowedNumbers)  # numbers the tools returned this turn
    clock: Callable[[], datetime] = _utc_now
    logged_this_turn: list[str] = field(default_factory=list)  # prediction ids written this turn
    fix_search_this_turn: dict[str, Any] | None = None  # the last find_smallest_fix result this turn
    baselines_dir: Path = BASELINES_DIR
    baseline: Baseline | None | str = AUTO  # AUTO finds it; None means no baseline
    blind: bool | str = AUTO  # AUTO: blind when the table is a trial session (is_blind_table)
    # A height-slope lock (coach/height_lock.py). Unused since 3 Dec 2026: no lock changes a prediction, whatever
    # it says (height_lock.fitted answers None), and nothing writes one. The reading is left in place until after
    # the showcase: AUTO still reads the player's lock file from baselines_dir, but only when the baseline is
    # found there too. A context handed its baseline (tests, dry runs) gets no lock unless it is handed one.
    height_lock: HeightLock | None | str = AUTO
    trial_block: str | None = None  # a blind conversation's one trial (see pin_trial)
    # The tracking check (coach/vision_check.py). AUTO: offered when the session has overlay files, or on the
    # MOCK table when GHOST_VISION_QA=1. vision_mode AUTO: "exclude" only once results.json shows the check
    # catches at least half of the hand-fixed hits, else "advise" (it reports and leaves every hit in).
    vision: bool | str = AUTO
    vision_mode: str = AUTO
    vision_shown: dict[str, str] = field(default_factory=dict)  # hit_id -> sha256 of the picture Claude was shown
    vision_unclean: dict[str, list[str]] = field(default_factory=dict)  # hit_id -> failed questions, this turn
    vision_images: dict[str, bytes] = field(default_factory=dict)  # pictures waiting for the tool wrapper
    vision_left_out: list[str] = field(default_factory=list)  # hits the last multi-hit tool left out
    # Claude's own statistics (coach/analysis.py). AUTO: on when GHOST_AGENT_ANALYSIS=1. Always off in a blind trial.
    analysis: bool | str = AUTO
    analysis_runs: list[dict[str, Any]] = field(default_factory=list)  # every run this session, oldest first
    # The ghost from the player's own swings (coach/own_swing.py). AUTO: the agreement rule is on for a real session
    # with a frozen baseline, on the MOCK table only with GHOST_OWN_SWING=1; GHOST_OWN_SWING=0 turns it off.
    own_swing: bool | str = AUTO
    sessions_dir: Path = PROCESSED_SESSIONS  # where the training days' hit tables and skeleton files are

    def __post_init__(self) -> None:
        lock_error: HeightLockError | None = None
        if self.height_lock == AUTO:
            try:
                self.height_lock = (height_lock_for_table(self.table, self.baselines_dir) if self.baseline == AUTO
                                    else None)
            except HeightLockError as exc:
                self.height_lock, lock_error = None, exc
        if self.baseline == AUTO:
            self.baseline = baseline_for_table(self.table, self.baselines_dir)
        if self.blind == AUTO:
            self.blind = is_blind_table(self.table)
        self.blind = bool(self.blind)
        if lock_error is not None:
            # A lock file that can't be read still stops the coach, as it did under the dropped rule. It could
            # change no prediction now (height_lock.fitted); moving or deleting the stray file clears this.
            raise BlindTrialError(f"blind trial: {lock_error}") if self.blind else lock_error
        if self.blind:
            check_blind_table(self.table, self.baseline)
            if isinstance(self.height_lock, HeightLock) and self.table.session in self.height_lock.sessions:
                # Left from the dropped rule too: no lock changes a prediction, but one that names the trial's own
                # session is still refused until this reading goes, after the showcase.
                raise BlindTrialError(f"blind trial: a leftover height-slope lock file names this trial session "
                                      f"({self.table.session}). No lock is used any more (docs/showcase/CLAIMS.md, "
                                      f"C2): move or delete the file")
        if self.vision == AUTO:
            on_mock = os.environ.get(vision_check.VISION_ENV, "").strip().lower() in ("1", "true", "yes")
            self.vision = (self.table.mock and on_mock) or vision_check.has_overlays(self.table)
        self.vision = bool(self.vision)
        if self.vision_mode == AUTO:
            self.vision_mode = vision_check.vision_mode()
        if self.vision_mode not in ("exclude", "advise"):
            raise ValueError(f"vision_mode must be 'exclude' or 'advise', not {self.vision_mode!r}")
        if self.analysis == AUTO:
            self.analysis = os.environ.get(ANALYSIS_ENV, "").strip().lower() in ("1", "true", "yes")
        self.analysis = bool(self.analysis) and not self.blind
        if self.own_swing == AUTO:
            self.own_swing = own_swing.enabled(self.table, self.baseline if isinstance(self.baseline, Baseline) else None)
        self.own_swing = bool(self.own_swing)

    def pin_trial(self, block: str | None = None) -> str | None:
        """A blind conversation's trial: the block named (from the first message), else the table's last
        block. Fixed the first time it is asked for, and never changed after. None when not blind."""
        if not self.blind:
            return None
        if self.trial_block is None:
            if block is not None:
                known = {str(r.get("block")).lower(): str(r.get("block")) for r in self.table.rows}
                block = known.get(block.lower(), block.upper())
            elif self.table.rows:
                block = str(self.table.rows[-1].get("block"))
            self.trial_block = block
        return self.trial_block

    def refresh(self) -> bool:
        """Read a real session's hit table again, so hits measured since the table was read appear (the
        retest balls). Keeps the old table when the file can't be read right now; raises BlindTrialError
        when a blind trial's new table could tell the coach the condition. True when reloaded."""
        if self.table.mock:
            return False
        src = Path(self.table.source)
        if src.name != "hits.parquet" or src.parent.name != self.table.session:
            return False
        try:
            table = load_table(self.table.session, sessions_dir=src.parent.parent, player=self.table.player)
        except HitTableError:
            return False
        if self.blind:
            check_blind_table(table, self.baseline)
        self.table = table
        return True

    @classmethod
    def for_table(cls, table: HitTable, **kwargs: Any) -> "ToolContext":
        """A context whose trial log and notebook match the table: the real ones, or MOCK copies."""
        if table.mock:
            kwargs.setdefault("trials_dir", MOCK_DIR / "trials")
            kwargs.setdefault("players_dir", MOCK_DIR / "players")
        return cls(table=table, **kwargs)

    @classmethod
    def from_files(cls, **kwargs: Any) -> "ToolContext":
        return cls.for_table(load_table(), **kwargs)

    def new_turn(self) -> None:
        self.allowed.clear()
        self.logged_this_turn = []
        self.fix_search_this_turn = None
        self.vision_unclean = {}  # a "no" leaves a hit out for the turn it was given in
        self.vision_images = {}
        self.vision_left_out = []


class CoachTools:
    """The tool functions. Each returns a JSON-able dict. Bad input raises ToolInputError."""

    def __init__(self, ctx: ToolContext) -> None:
        self.ctx = ctx

    # ---- helpers ---------------------------------------------------------------------

    @property
    def t(self) -> HitTable:
        return self.ctx.table

    @property
    def label(self) -> str:
        """The label of every number read from the hit table."""
        return self.t.data_label

    @property
    def b(self) -> Baseline | None:
        return self.ctx.baseline if isinstance(self.ctx.baseline, Baseline) else None

    @property
    def noise(self) -> Noise:
        return noise_for(self.b)

    @property
    def height(self) -> HeightLock | None:
        """A height-slope lock the context was handed or found on disk, or None. RULES predicts with the ASSUMED
        slope either way: no lock changes it (coach/height_lock.py)."""
        return self.ctx.height_lock if isinstance(self.ctx.height_lock, HeightLock) else None

    def _learned(self) -> Any:
        """The learned fix finder when the stored model's held-out result has earned it, else None: RULES."""
        return learned_finder(self.t, blind=self.ctx.blind)

    def _baseline_info(self) -> dict[str, Any]:
        b = self.b
        if b is None:
            return {"frozen": False, "note": "no baseline built yet: own ranges come from today's session, there is "
                                             "no usual swing to compare with, and the miss spread is ASSUMED"}
        return {"frozen": not b.mock, "label": b.label, "sessions": list(b.sessions), "clean_drives": b.drives,
                "note": "built from the MOCK table itself" if b.mock else
                        "frozen from the training sessions: own ranges, the usual swing and the miss spread"}

    def _noise_info(self) -> dict[str, Any]:
        n = self.noise
        return {"miss_spread": q(100 * n.sd_m, "cm", n.label, note=n.source), "retest_balls": RETEST_BALLS}

    def _head(self) -> dict[str, Any]:
        head: dict[str, Any] = {"session": self.t.session, "mock": self.t.mock}
        if self.t.mock:
            head["warning"] = "MOCK data: made-up hits for building the agent, not measurements"
        return head

    def _row(self, hit_id: str) -> dict[str, Any]:
        try:
            row = self.t.row(hit_id)
        except HitTableError as exc:
            raise ToolInputError(str(exc)) from None
        self._pin([row])
        failed = self.ctx.vision_unclean.get(str(row["hit_id"]))
        if failed:
            raise ToolInputError(f"hit {row['hit_id']} failed the tracking check this turn ({', '.join(failed)}), so "
                                 "it is unclean and left out of this turn. Use another hit.")
        return row

    def _rows(self, hit_ids: list[str]) -> list[dict[str, Any]]:
        if not hit_ids:
            raise ToolInputError("give at least one hit_id")
        ids = list(dict.fromkeys(str(h) for h in hit_ids))
        if len(ids) > MAX_HITS_PER_CALL:
            raise ToolInputError(f"at most {MAX_HITS_PER_CALL} hits per call")
        try:
            rows = [self.t.row(h) for h in ids]
        except HitTableError as exc:
            raise ToolInputError(str(exc)) from None
        self._pin(rows)
        self.ctx.vision_left_out = [str(r["hit_id"]) for r in rows if str(r["hit_id"]) in self.ctx.vision_unclean]
        if self.ctx.vision_left_out:
            rows = [r for r in rows if str(r["hit_id"]) not in self.ctx.vision_unclean]
            if not rows:
                raise ToolInputError("every one of these hits failed the tracking check this turn, so none can be "
                                     "used. Use other hits.")
        return rows

    def _left_out(self) -> dict[str, Any]:
        """What the last multi-hit call left out because the tracking check said no (empty when nothing)."""
        if not self.ctx.vision_left_out:
            return {}
        return {"left_out_by_tracking_check": list(self.ctx.vision_left_out)}

    def _trial_rows(self) -> list[dict[str, Any]]:
        """The rows this conversation may see: one trial's in a blind trial, else the whole table."""
        if not self.ctx.blind:
            return self.t.rows
        trial = self.ctx.pin_trial()
        return [r for r in self.t.rows if str(r.get("block")) == trial]

    def _pin(self, rows: list[dict[str, Any]]) -> None:
        """Blind trial: one conversation is one trial, so hits from any other block are refused."""
        if not self.ctx.blind:
            return
        trial = self.ctx.pin_trial()
        other = sorted({str(r.get("block")) for r in rows} - {trial})
        if other:
            raise ToolInputError(f"blind trial: this conversation is trial {trial}, so hits from {', '.join(other)} "
                                 "can't be looked at here. Each trial gets a new conversation.")

    def _straight_only(self, rows: list[dict[str, Any]]) -> None:
        """Refuse shots that struck the front wall past its middle: not straight drives, not coached (L3).
        A group of hits is judged by its median, so one stray ball doesn't drop a block."""
        xs = [x for x in (finite(r.get("wall_x_m")) for r in rows) if x is not None]
        if xs and statistics.median(xs) > STRAIGHT_MAX_WALL_X_M:
            what = f"hit {rows[0]['hit_id']} struck" if len(rows) == 1 else "these hits' median struck"
            raise ToolInputError(
                f"not a straight drive, not coached: {what} the front wall past its middle, more than "
                f"{STRAIGHT_MAX_WALL_X_M:g} m from the forehand side wall. The coach only coaches forehand straight "
                "drives.")

    def _check_text(self, text: str, what: str, limit: int) -> str:
        text = " ".join(str(text).split())  # one line
        if not text:
            raise ToolInputError(f"the {what} is empty")
        if len(text) > limit:
            raise ToolInputError(f"the {what} has {len(text)} characters; the limit is {limit}")
        bad = self.ctx.allowed.unsourced(text)
        if bad:
            raise ToolInputError(
                f"the {what} has numbers that match no number from this turn's tools, with the same unit and "
                f"direction: {'; '.join(bad)}. Quote the tools' numbers as they gave them, or use none.")
        return text

    def _value(self, row: dict[str, Any], col: str, **extra: Any) -> dict[str, Any] | None:
        """One hit-table cell as a labelled number with its unit and uncertainty."""
        unc = None
        if col == "speed_launch_mps":
            unc = row.get("speed_launch_unc_mps")
        elif col in ("wall_x_m", "wall_y_m", "miss_m"):
            unc = row.get("wall_unc_m")
        if col == "flight_time_s":
            v = finite(row.get(col))
            return q(None if v is None else 1000.0 * v, "ms", self.label, **extra)
        return q(row.get(col), unit_of(col) or "", self.label, unc, sense=VALUE_SENSE.get(col), **extra)

    def _fh(self, court_x: float) -> float:
        """Court x as the distance from the forehand side wall (the hit table's wall_x_m)."""
        return self.t.geometry.forehand_x(court_x)

    def _gain(self, mid: float, low: float, high: float, **extra: Any) -> dict[str, Any]:
        return {"middle": q(mid, "cm", "PREDICTED", sense="closer"), "low": q(low, "cm", "PREDICTED", sense="closer"),
                "high": q(high, "cm", "PREDICTED", sense="closer"), "clears_zero": low > 0,
                "meaning": "how much closer to the target the ball lands (negative = further away)", **extra}

    # ---- 1. get_session ----------------------------------------------------------------

    @_guarded
    def get_session(self) -> dict[str, Any]:
        t, geo, pos = self.t, self.t.geometry, self.t.geometry_label
        rows = self._trial_rows()

        def trust(col: str) -> dict[str, Any]:
            counts = {k: sum(r.get(col) == k for r in rows) for k in ("auto", "hand", "failed")}
            share = (counts["auto"] + counts["hand"]) / max(1, len(rows))
            return {**counts, "usable": q(100 * share, "%", self.label),
                    "verdict": "trust" if share >= 0.8 else "check first: many failed"}

        speed_unc = [100 * u / s for u, s in ((finite(r.get("speed_launch_unc_mps")), finite(r.get("speed_launch_mps")))
                                              for r in rows) if u is not None and s]
        sync_unc = [v for v in (finite(r.get("sync_unc_ms")) for r in rows) if v is not None]
        blocks: list[dict[str, Any]] = []
        for r in rows:
            if not blocks or blocks[-1]["block"] != r.get("block"):
                blocks.append({"block": r.get("block"), "hits": 0, "first_hit_id": r["hit_id"]})
            blocks[-1]["hits"] += 1
            blocks[-1]["last_hit_id"] = r["hit_id"]
        out = {
            **self._head(),
            "player": t.player,
            "hand": geo.hand,
            "stroke": "forehand straight drive",
            "hit_table": source_label(t),
            "court": {"width": q(COURT_WIDTH_M, "m", "ASSUMED", note="standard court"),
                      "tin_top": q(TIN_M, "m", "ASSUMED"),
                      "service_line": q(SERVICE_LINE_M, "m", "ASSUMED"),
                      "front_out_line": q(FRONT_OUT_M, "m", "ASSUMED")},
            "positions_label": pos,
            "phone": {"from_front_wall": q(geo.phone[2], "m", pos),
                      "from_forehand_wall": q(self._fh(geo.phone[0]), "m", pos),
                      "height": q(geo.phone[1], "m", pos)},
            "hitting_spot": {"from_front_wall": q(geo.contact[2], "m", pos),
                             "from_forehand_wall": q(self._fh(geo.contact[0]), "m", pos)},
            "target": {"from_forehand_wall": q(self._fh(geo.target[0]), "m", pos),
                       "height": q(geo.target[1], "m", pos), "note": "on the front wall"},
            "hits": len(rows),
            "clean_hits": sum(bool(r.get("clean")) for r in rows),
            "blocks": blocks,
            "trust": {
                "contact_time": trust("src_contact"),
                "wall_time": trust("src_wall_time"),
                "wall_point": trust("src_wall_point"),
                "speed_uncertainty_median": q(statistics.median(speed_unc) if speed_unc else None, "%", self.label),
                "watch_sync_uncertainty_median": q(statistics.median(sync_unc) if sync_unc else None, "ms",
                                                   self.label),
            },
            "fix_finder": fix_finder_basis(self.t, blind=self.ctx.blind),
            "baseline": self._baseline_info(),
            "retest_noise": self._noise_info(),
        }
        if self.ctx.blind:
            out["trial"] = {"block": self.ctx.trial_block,
                            "note": "a trial session: this conversation sees this trial's hits only, and the "
                                    "notebook is off"}
        return out

    # ---- 2. get_swing ------------------------------------------------------------------

    @_guarded
    def get_swing(self, hit_id: str) -> dict[str, Any]:
        r = self._row(hit_id)
        speed, unc = finite(r.get("speed_launch_mps")), finite(r.get("speed_launch_unc_mps"))
        miss = finite(r.get("miss_m"))
        ball = {c: self._value(r, c) for c in ("speed_launch_mps", "speed_wall_mps", "wall_x_m", "wall_y_m",
                                                 "miss_m", "launch_elev_deg", "launch_dir_deg")}
        if ball["wall_x_m"]:
            ball["wall_x_m"]["note"] = "from the forehand side wall"
        if ball["launch_dir_deg"]:
            ball["launch_dir_deg"]["note"] = "+ = towards the right wall"
        ball["speed_launch_kmh"] = q(None if speed is None else 3.6 * speed, "km/h", self.label,
                                     None if unc is None else 3.6 * unc)
        ball["speed_launch_unc_pct"] = q(100 * unc / speed if speed and unc is not None else None, "%", self.label)
        ball["miss_cm"] = q(None if miss is None else 100 * miss, "cm", self.label,
                            note="distance from the target on the front wall")
        body = {c: self._value(r, c) for c in BODY}
        if body.get("elbow_deg"):
            body["elbow_deg"]["note"] = "180 = straight arm"
        if body.get("shoulder_turn_deg"):
            body["shoulder_turn_deg"]["note"] = "turn held at contact"
        return {
            **self._head(),
            "hit_id": r["hit_id"], "block": r.get("block"), "hit_no": r.get("hit_no"),
            "clip": r.get("clip"), "contact_frame": r.get("contact_frame"),
            "timing": {"t_contact": self._value(r, "t_contact_s"), "t_wall": self._value(r, "t_wall_s"),
                       "flight_time": self._value(r, "flight_time_s")},
            "ball": ball,
            "body_at_contact": body,
            "watch_at_contact": {c: self._value(r, c) for c in WATCH},
            "quality": {k: r.get(k) for k in ("src_contact", "src_wall_time", "src_wall_point", "clean")},
            "not_measured": [c for c in (*TIMING, *BALL, *BODY, *WATCH) if finite(r.get(c)) is None],
            **({"left_out": features_left_out([r], FEATURE_COLUMNS)} if left_out(r) else {}),
        }

    # ---- 3. get_history ----------------------------------------------------------------

    @_guarded
    def get_history(self, n: int = 8) -> dict[str, Any]:
        n = int(n)
        if not 1 <= n <= 200:
            raise ToolInputError("n must be between 1 and 200")
        rows = self._trial_rows()[-n:]
        hits = [{"hit_id": r["hit_id"], "block": r.get("block"), "clean": r.get("clean"),
                 "speed_launch_mps": self._value(r, "speed_launch_mps"),
                 "wall_x_m": self._value(r, "wall_x_m"), "wall_y_m": self._value(r, "wall_y_m"),
                 "miss_m": self._value(r, "miss_m"),
                 "shoulder_turn_deg": self._value(r, "shoulder_turn_deg"),
                 "launch_dir_deg": self._value(r, "launch_dir_deg")} for r in rows]
        trends: dict[str, Any] = {}
        for col in ("speed_launch_mps", "wall_x_m", "wall_y_m", "miss_m", "launch_dir_deg", *FEATURE_COLUMNS):
            vals = [v for v in (finite(r.get(col)) for r in rows) if v is not None]
            if len(vals) < 4:
                continue
            half = len(vals) // 2
            first, second = statistics.mean(vals[:half]), statistics.mean(vals[half:])
            unit = unit_of(col) or ""
            sense = VALUE_SENSE.get(col)
            trends[col] = {"mean": q(statistics.mean(vals), unit, self.label, sense=sense),
                           "sd": q(statistics.stdev(vals), unit, self.label),
                           "first_half_mean": q(first, unit, self.label, sense=sense),
                           "second_half_mean": q(second, unit, self.label, sense=sense),
                           "change": q(second - first, unit, self.label, sense=change_sense(col)), "hits": len(vals)}
        out = {**self._head(), "hits_returned": len(rows), "hits": hits, "trends": trends,
               "notebook": [] if self.ctx.blind else self._notebook()["notes"][-10:]}
        if self.ctx.blind:
            out["notebook_note"] = "off in a trial session, so nothing carries from one trial to the next"
        return out

    # ---- 4. find_smallest_fix ----------------------------------------------------------

    @_guarded
    def find_smallest_fix(self, hit_ids: list[str]) -> dict[str, Any]:
        rows = self._rows(hit_ids)
        self._straight_only(rows)
        learned = self._learned()  # the stored model's held-out result decides, every call (model/agent.py)
        finder = learned.smallest_fix if learned else functools.partial(smallest_fix, height=self.height)
        found = finder(self.t, rows, baseline=self.b, noise=self.noise)
        noise: Noise = found["noise"]
        cands = []
        for i, c in enumerate(found["candidates"], start=1):
            unit = unit_of(c["column"]) or ""
            vs = VALUE_SENSE.get(c["column"])
            item: dict[str, Any] = {
                "rank": i, "fix": c["fix"], "changes": c["column"], "why_suggested": c["source"],
                "size": q(c["size"], unit, "PREDICTED", sense=change_sense(c["column"]),
                          size_sign=FIX_COLUMNS[c["fix"]][1],
                          note="the change to make, kept inside the player's own range"),
                "fires_on": c["fires_on"],
                "capped_by_own_range": c["capped_by_own_range"],
                "own_range": None if c["own_range"] is None else {
                    "p10": q(c["own_range"][0], unit, self.label, sense=vs),
                    "p90": q(c["own_range"][1], unit, self.label, sense=vs)},
            }
            if c.get("aim_error_deg") is not None:
                item["aim_error"] = q(c["aim_error_deg"], "deg", self.label, sense="right",
                                      note="median launch direction minus the line to the target")
            if c.get("height_error_deg") is not None:
                item["height_error"] = q(c["height_error_deg"], "deg", self.label, sense="higher",
                                         note="median launch angle minus the angle that reaches the target's height")
            if c.get("rule"):
                item["rule"] = {"threshold": q(c["rule"]["threshold"], "deg", "ASSUMED"),
                                "target": q(c["rule"]["target"], "deg", "ASSUMED")}
            if c.get("deviation"):
                d, bl = c["deviation"], self.b.label if self.b else self.label
                item["change_from_usual"] = {
                    "now": q(d["now"], unit, self.label, sense=vs, note="median of these hits"),
                    "usual": q(d["normal"], unit, bl, sense=vs,
                               note="median of the player's usual swing on the training days"),
                    "spreads_from_usual": q(d["z"], "sd", bl, sense="more",
                                            note="(now - the usual median) / the usual swing's spread"),
                }
            if c["gain"]:
                g = c["gain"]
                item["gain"] = self._gain(g["mid"], g["low"], g["high"], hits_used=g["hits"])
                item["model"] = c["basis"]
                lo, hi = c["measured_range"]
                item["retest"] = {
                    "detectable": q(c["detectable_cm"], "cm", noise.label,
                                    note="the smallest gain a retest can tell from the noise of the balls"),
                    "beats_noise": c["beats_noise"],
                    "measured_range": {"low": q(lo, "cm", "PREDICTED", sense="closer"),
                                       "high": q(hi, "cm", "PREDICTED", sense="closer"),
                                       "note": "80% range of the gain the retest should measure, the noise of "
                                               "the balls included"},
                    "balls_before": c["balls_before"], "balls_after": c["balls_after"],
                }
            else:
                item["gain"] = None
                item["why_no_gain"] = c.get("why_no_gain")
            item["near_swings"] = None if c["near_hits"] is None else {
                "training_drives_near": c["near_hits"], "needed": NEAR_K,
                "note": "training drives near the changed swing; with fewer, the changed swing is one the player "
                        "never played"}
            item["clears_zero"] = c["clears_zero"]
            item["backed"] = c["backed"]
            cands.append(item)
        if self.ctx.own_swing:
            pool, _ = own_swing.training_pool(self.t, self.b, rows, self.ctx.sessions_dir)
            for item, c in zip(cands, found["candidates"]):
                item["similar_swings"] = self._similar_swings(c, rows, pool, item)
        rec = next((c for c in cands if c["backed"]), None)
        result = {
            **self._head(), "basis": learned.basis if learned else RULES_BASIS, "label": "PREDICTED",
            "hit_ids": [r["hit_id"] for r in rows],
            "baseline": self._baseline_info(), "retest_noise": self._noise_info(),
            "candidates": cands,
            "recommended": None if rec is None else {"fix": rec["fix"], "size": rec["size"], "rank": rec["rank"]},
            "decline": None if rec is not None else (
                "No change is backed: none has a PREDICTED gain whose low end beats what a retest can detect, on a "
                "swing near ones the player has played"
                + (", that the player's own similar swings agree with" if self.ctx.own_swing else "")
                + ". Say there is no fix you can back, and give no fix and no cue."),
            "not_checked": found["not_checked"],
            **self._left_out(),
        }
        if gone := features_left_out(rows, FEATURE_COLUMNS):  # hand speed at 4K60: never filled in
            result["left_out_features"] = gone
            if not learned and (skipped := model_left_out(self.t, blind=self.ctx.blind)):
                result["learned_model_not_used"] = (
                    f"the stored learned model reads {', '.join(skipped)}, which this session left out, so the fix "
                    f"finder is {RULES_BASIS}")
        self.ctx.fix_search_this_turn = result
        return result

    def _similar_swings(self, c: dict[str, Any], rows: list[dict[str, Any]], pool: list[dict[str, Any]],
                        item: dict[str, Any]) -> dict[str, Any]:
        """The agreement rule (coach/own_swing.py): what the player's own training swings nearest to this fix
        measured, and whether that points the same way as the model. A disagreement un-backs the candidate."""
        try:
            ch = change_for(c["fix"], c["size"])
        except FixError as exc:
            return {"checked": False, "why": str(exc)}
        sim = own_swing.similar_swings(ch.column, ch.delta, self.t, rows, self.b, self.ctx.sessions_dir, pool=pool)
        label = own_swing.SIMILAR + (" (MOCK)" if self.t.mock else "")
        if not sim["available"]:
            return {"checked": False, "why": sim["why"], "label": label}
        nb, emp = sim["neighbours"], sim["empirical"]
        out: dict[str, Any] = {"checked": True, "label": label, "similar_hits": len(nb.rows),
                               "nearest": [str(r.get("hit_id")) for r in nb.rows],
                               "note": "the player's own training drives nearest to the changed swing: what they "
                                       "MEASURED, minus the same over these hits"}
        units = {"speed_launch_mps": "m/s", "wall_y_m": "m", "wall_x_m": "m"}
        for col, unit in units.items():
            e = emp.get(col)
            if e is None:
                continue
            out[col] = {"similar": q(e["similar"]["mean"], unit, label),
                        "change": q(e["change"]["mean"], unit, label,
                                    range=sorted([q(e["change"]["p10"], unit, label)["value"],
                                                  q(e["change"]["p90"], unit, label)["value"]]),
                                    note="mean change, with the change in the 10th and 90th percentiles")}
        gain = item.get("gain") or {}
        mid = (gain.get("middle") or {}).get("value") if gain else None
        agree = own_swing.agreement(None if mid is None else float(mid), emp)
        if agree["checked"]:
            out["measured_gain"] = q(agree["measured_gain_cm"], "cm", label, sense="closer",
                                     note="the current hits' mean miss minus the similar swings' mean miss")
            out["agrees_with_model"] = agree["agree"]
            if not agree["agree"] and item["backed"]:
                item["backed"] = False
                item["not_backed_because"] = (
                    "the player's own similar swings MEASURED the miss going the other way from the model's "
                    "PREDICTED gain")
        else:
            out["agrees_with_model"] = None
            out["why_not_compared"] = agree["why"]
        return out

    def _own_ghost(self, row: dict[str, Any], ch: Any) -> dict[str, Any]:
        """The ghost for show(): the average of the player's own similar swings, or the geometric edit."""
        rows = [r for r in self.t.rows if r.get("block") == row.get("block")] or [row]
        built = own_swing.build_ghost(ch.column, ch.delta, self.t, rows, self.b, self.ctx.sessions_dir)
        if built["ghost"] != own_swing.REAL:
            return {"source": own_swing.GEOMETRIC, "why_not_real": built["why"]}
        path = own_swing.save_ghost(built["swing"], self.t.session, f"{ch.fix}-{ch.size:g}", self.ctx.sessions_dir)
        try:
            shown = str(path.resolve().relative_to(REPO_ROOT))
        except ValueError:
            shown = path.name
        label = built["empirical_label"]
        emp = built["empirical"]
        ball = {}
        for col, unit in (("speed_launch_mps", "m/s"), ("wall_y_m", "m"), ("wall_x_m", "m")):
            e = emp.get(col)
            if e is not None:
                ball[col] = {"similar": q(e["similar"]["mean"], unit, label),
                             "p10": q(e["similar"]["p10"], unit, label), "p90": q(e["similar"]["p90"], unit, label)}
        return {"source": own_swing.REAL, "swing_file": shown, "hits_averaged": built["averaged"].hits,
                "measured_on_similar_swings": ball, "label": label}

    # ---- 5. simulate -------------------------------------------------------------------

    @_guarded
    def simulate(self, hit_id: str, change: str, size: float) -> dict[str, Any]:
        row = self._row(hit_id)
        self._straight_only([row])
        try:
            ch = change_for(change, size)
        except FixError as exc:
            raise ToolInputError(str(exc)) from None
        unit = unit_of(ch.column) or ""
        now = finite(row.get(ch.column))
        after = None if now is None else now + ch.delta
        own = own_range(self.t, ch.column, self.b)
        vs = VALUE_SENSE.get(ch.column)
        result: dict[str, Any] = {
            **self._head(), "basis": RULES_BASIS, "hit_id": row["hit_id"],
            "change": {"fix": ch.fix, "column": ch.column,
                       "size": q(ch.size, unit, "PREDICTED", sense=change_sense(ch.column), size_sign=ch.sign),
                       "from": q(now, unit, self.label, sense=vs), "to": q(after, unit, "PREDICTED", sense=vs),
                       "inside_own_range": None if (own is None or after is None) else own[0] <= after <= own[1],
                       "own_range": None if own is None else {"p10": q(own[0], unit, self.label, sense=vs),
                                                              "p90": q(own[1], unit, self.label, sense=vs)}},
        }
        pred = hit_prediction(self.t, row, ch, height=self.height)
        if not pred["available"]:
            result.update(available=False, why=pred["why"])
            return result
        lo, mid, hi = pred["low_k"], pred["mid_k"], pred["high_k"]
        gains = sorted(p["gain_cm"] for p in (lo, mid, hi))
        xs = sorted(round(self._fh(p["wall"][0]), 2) for p in (lo, hi))
        result.update(
            available=True, label="PREDICTED", model=pred["basis"],
            ball_now={"wall_x_m": self._value(row, "wall_x_m"), "wall_y_m": self._value(row, "wall_y_m"),
                      "miss": q(pred["miss_now_m"], "m", self.label),
                      "launch_dir_deg": self._value(row, "launch_dir_deg")},
            ball_after={"wall_x_m": q(self._fh(mid["wall"][0]), "m", "PREDICTED", range=xs),
                        "wall_y_m": q(mid["wall"][1], "m", "PREDICTED"),
                        "miss": q(mid["miss_m"], "m", "PREDICTED"),
                        "launch_dir_deg": q(mid["launch_dir_deg"], "deg", "PREDICTED", sense="right")},
            gain=self._gain(mid["gain_cm"], gains[0], gains[-1]),
        )
        return result

    # ---- 6. show -----------------------------------------------------------------------

    @_guarded
    def show(self, view: str, hit_id: str, caption: str, fix: str | None = None,
             size: float | None = None) -> dict[str, Any]:
        if view not in VIEWS:
            raise ToolInputError(f"view must be one of {list(VIEWS)}")
        row = self._row(hit_id)
        caption = self._check_text(caption, "caption", MAX_CAPTION_CHARS)
        display: dict[str, Any] = {"view": view, "hit_id": row["hit_id"], "caption": caption,
                                   "hand": self.t.geometry.hand, "mock": self.t.mock, "fix": None}
        predicted = None
        if fix is not None or size is not None:
            if fix is None or size is None:
                raise ToolInputError("give both fix and size, or neither")
            self._straight_only([row])
            try:
                ch = change_for(fix, size)
            except FixError as exc:
                raise ToolInputError(str(exc)) from None
            display["fix"] = {"fix": ch.fix, "column": ch.column,
                              "size": q(ch.size, unit_of(ch.column) or "", "PREDICTED", sense=change_sense(ch.column),
                                        size_sign=ch.sign)}
            pred = hit_prediction(self.t, row, ch, height=self.height)
            if pred["available"]:
                m, lo, hi = pred["mid_k"], pred["low_k"], pred["high_k"]
                predicted = {"wall_x_m": round(self._fh(m["wall"][0]), 3), "wall_y_m": round(float(m["wall"][1]), 3),
                             "range_wall_x_m": sorted(round(self._fh(p["wall"][0]), 3) for p in (lo, hi)),
                             "label": "PREDICTED"}
        if view in ("wall", "both"):
            target = self.t.geometry.target
            display["wall"] = {
                "width_m": COURT_WIDTH_M, "tin_m": TIN_M, "service_line_m": SERVICE_LINE_M, "out_line_m": FRONT_OUT_M,
                "x_from": "forehand side wall",
                "target": {"wall_x_m": round(self._fh(target[0]), 3), "wall_y_m": round(float(target[1]), 3),
                           "label": self.t.geometry_label},
                "this_hit": {"wall_x_m": finite(row.get("wall_x_m")), "wall_y_m": finite(row.get("wall_y_m")),
                             "label": self.label},
                "same_block": [{"hit_id": r["hit_id"], "wall_x_m": finite(r.get("wall_x_m")),
                                "wall_y_m": finite(r.get("wall_y_m"))}
                               for r in self.t.rows if r.get("block") == row.get("block") and r is not row
                               and finite(r.get("wall_x_m")) is not None and finite(r.get("wall_y_m")) is not None],
                "predicted": predicted,
            }
        if view in ("ghost", "both"):
            display["ghost"] = {"clip": row.get("clip"), "contact_frame": row.get("contact_frame"),
                                "note": "the 3D ghost replays this clip's skeleton with the fix applied"}
            if self.ctx.own_swing and display["fix"] is not None:
                ghost = self._own_ghost(row, ch)
                display["ghost"].update(ghost)
                if ghost["source"] == own_swing.REAL:
                    display["ghost"]["note"] = ("the ghost is the average of the player's own swings nearest to "
                                                "the fix, bones kept at their own length")
        return {**self._head(), "shown": True, "display": display}

    # ---- 7. log_prediction -------------------------------------------------------------

    @_guarded
    def log_prediction(self, hit_ids: list[str], fix: str, size: float, hypothesis: str) -> dict[str, Any]:
        if self.ctx.logged_this_turn:
            raise ToolInputError(f"one prediction per turn: {self.ctx.logged_this_turn[-1]} is already logged")
        try:
            self.ctx.refresh()  # the anchor below must be the last hit measured before this prediction
        except HitTableError as exc:
            raise ToolInputError(f"the hit table can't be used right now, so nothing was logged: {exc}") from None
        rows = self._rows(hit_ids)
        self._straight_only(rows)
        self._one_decision_per_trial()
        hypothesis = self._check_text(hypothesis, "hypothesis", MAX_NOTE_CHARS)
        learned = self._learned()
        basis = learned.basis if learned else RULES_BASIS
        try:
            ch = change_for(fix, size)
            predict = learned.predict_change if learned else functools.partial(predict_change, height=self.height)
            pred = predict(self.t, rows, ch, baseline=self.b, noise=self.noise)
        except FixError as exc:
            raise ToolInputError(str(exc)) from None
        g = pred["gain"]
        if g["low"] <= 0:
            raise ToolInputError(
                f"not logged: the PREDICTED gain for {ch.fix} on these hits has a low end of {g['low']:.0f} cm, "
                "so it could make things worse. Pick a change whose low end is above zero, or decline.")
        if not pred["beats_noise"]:
            raise ToolInputError(
                f"not logged: the PREDICTED gain for {ch.fix} has a low end of {g['low']:.0f} cm, and a retest of "
                f"{pred['balls_after']} balls can only tell {pred['detectable_cm']:.0f} cm from noise. Pick a backed "
                "change, or decline.")
        if pred["off_manifold"]:
            raise ToolInputError(
                f"not logged: only {pred['near_hits']} of the player's training drives are near the changed swing "
                f"(at least {NEAR_K} needed), so it is a swing they have never played. Pick another change, or decline.")
        unit = unit_of(ch.column) or ""
        noise: Noise = pred["noise"]
        lo, hi = pred["measured_range"]
        pid = f"pred-{uuid.uuid4().hex[:10]}"
        entry = {
            "kind": "prediction", "id": pid, "time": self.ctx.clock().isoformat(timespec="seconds"),
            "session": self.t.session, "player": self.t.player, "mock": self.t.mock, "basis": basis,
            "hit_ids": [r["hit_id"] for r in rows], "fix": ch.fix, "column": ch.column,
            "size": round(ch.size, 2), "size_unit": unit,
            "column_before": None if pred["column_now"] is None else round(pred["column_now"], 2),
            "miss_before_m": round(pred["miss_now_m"], 3), "miss_after_m": round(pred["miss_after_m"], 3),
            "gain_cm": {"middle": round(g["mid"], 1), "low": round(g["low"], 1), "high": round(g["high"], 1)},
            "retest_gain_cm": {"low": round(lo, 1), "high": round(hi, 1)},
            "noise": {"miss_sd_m": round(noise.sd_m, 3), "label": noise.label, "source": noise.source,
                      "balls_before": pred["balls_before"], "balls_after": pred["balls_after"],
                      "se_cm": round(pred["se_cm"], 1), "detectable_cm": round(pred["detectable_cm"], 1)},
            "near_hits": pred["near_hits"],
            "baseline": None if self.b is None else {"sessions": list(self.b.sessions), "built": self.b.built,
                                                     "mock": self.b.mock},
            "trial": self.ctx.trial_block,
            # The retest is the drives after this hit: the last one (of the trial, in a blind trial) in the
            # table when this line was written.
            "last_hit_at_log": self._trial_rows()[-1]["hit_id"], "hits_in_table_at_log": len(self.t.rows),
            "speed_change_mps": pred.get("speed_change_mps"),
            "speed_note": pred.get("speed_note", "the RULES model changes aim or launch angle only; it predicts no "
                                                 "change in speed"),
            "naive": self._naive(rows),
            "hypothesis": hypothesis, "model": pred["basis"],
        }
        try:
            written = trial_log.append(self.ctx.trials_dir / PREDICTIONS_FILE, entry)
        except trial_log.TrialLogError as exc:
            raise ToolInputError(f"the trial log is broken, so nothing was written: {exc}") from None
        self.ctx.logged_this_turn.append(pid)
        return {
            **self._head(), "logged": True, "prediction_id": pid, "time": written["time"],
            "hash": written["hash"][:12], "basis": basis,
            "fix": ch.fix, "size": q(ch.size, unit, "PREDICTED", sense=change_sense(ch.column), size_sign=ch.sign),
            "predicted_gain": self._gain(g["mid"], g["low"], g["high"], hits_used=g["hits"]),
            "retest_range": {"low": q(lo, "cm", "PREDICTED", sense="closer"),
                             "high": q(hi, "cm", "PREDICTED", sense="closer"),
                             "note": "80% range of the gain the retest should measure, the noise of the balls included"},
            "detectable": q(pred["detectable_cm"], "cm", noise.label),
            "miss_before": q(pred["miss_now_m"], "m", self.label),
            "miss_after": q(pred["miss_after_m"], "m", "PREDICTED"),
            "note": "locked: every later line chains to this line's hash, so it cannot be edited",
            **self._left_out(),
        }

    # ---- 8. compare_retest -------------------------------------------------------------

    @_guarded
    def compare_retest(self, prediction_id: str, hit_ids: list[str] | None = None) -> dict[str, Any]:
        path = self.ctx.trials_dir / PREDICTIONS_FILE
        try:
            pred = trial_log.find(path, prediction_id)
        except trial_log.TrialLogError as exc:
            raise ToolInputError(str(exc)) from None
        if pred["session"] != self.t.session:
            raise ToolInputError(f"{prediction_id} was logged for session {pred['session']}, not {self.t.session}")
        before = self._rows(pred["hit_ids"])
        after, skipped, anchor, anchor_note = self._retest_rows(pred)
        if hit_ids is not None and set(map(str, hit_ids)) != {r["hit_id"] for r in after}:
            raise ToolInputError(
                f"the retest is the next {RETEST_BALLS} drives after the prediction, picked by the code: "
                f"{', '.join(r['hit_id'] for r in after)}. Leave hit_ids out.")

        def misses(rows: list[dict[str, Any]]) -> list[float]:
            return [v for v in (finite(r.get("miss_m")) for r in rows) if v is not None]

        mb, ma = misses(before), misses(after)
        if not mb or not ma:
            raise ToolInputError("the retest needs hits with a measured wall point, before and after")
        gain = 100 * (statistics.mean(mb) - statistics.mean(ma))
        se = 100 * math.sqrt((statistics.variance(mb) / len(mb) if len(mb) > 1 else 0.0)
                             + (statistics.variance(ma) / len(ma) if len(ma) > 1 else 0.0))
        col = pred["column"]
        cb = [v for v in (finite(r.get(col)) for r in before) if v is not None]
        ca = [v for v in (finite(r.get(col)) for r in after) if v is not None]
        made = statistics.mean(ca) - statistics.mean(cb) if (ca and cb) else None
        asked = FIX_COLUMNS[pred["fix"]][1] * pred["size"]
        g = pred["gain_cm"]
        rg = pred.get("retest_gain_cm") or {"low": g["low"], "high": g["high"]}  # older lines: the model's range
        naive = (pred.get("naive") or {}).get("gain_cm")
        verdict = {
            "direction_correct": (gain > 0) == (g["middle"] > 0),
            "inside_predicted_range": rg["low"] <= gain <= rg["high"],
            "inside_model_range": g["low"] <= gain <= g["high"],
            "change_made_share": None if made is None or asked == 0 else round(made / asked, 2),
            # C1 claims the prediction's error only where it beats the naive guess (audit C2)
            "beats_naive": None if naive is None else abs(g["middle"] - gain) < abs(naive - gain),
        }
        unit, cs = pred["size_unit"], change_sense(col)

        def gain_q(v: float, label: str = "PREDICTED", **extra: Any) -> dict[str, Any] | None:
            return q(v, "cm", label, sense="closer", **extra)

        result = {
            **self._head(), "prediction_id": prediction_id, "basis": pred["basis"],
            "logged": {"fix": pred["fix"],
                       "size": q(pred["size"], unit, "PREDICTED", sense=cs, size_sign=FIX_COLUMNS[pred["fix"]][1]),
                       "gain": {"middle": gain_q(g["middle"]), "low": gain_q(g["low"]), "high": gain_q(g["high"])},
                       "retest_range": {"low": gain_q(rg["low"]), "high": gain_q(rg["high"])},
                       "time": pred["time"]},
            "measured": {
                "gain": gain_q(gain, self.label, unc=Z80 * se, note="80% range is value plus or minus unc"),
                "miss_before": q(statistics.mean(mb), "m", self.label),
                "miss_after": q(statistics.mean(ma), "m", self.label),
                "hits_before": len(mb), "hits_after": len(ma),
                "change_made": q(made, unit, self.label, sense=cs),
                "change_asked": q(asked, unit, "PREDICTED", sense=cs),
            },
            "retest_hits": {"hit_ids": [r["hit_id"] for r in after], "picked_by": "code", "after_hit": anchor,
                            "note": anchor_note, "skipped_no_wall_point": skipped},
            "naive": None if naive is None else {"gain": gain_q(naive), "note": NAIVE_GUESS},
            "verdict": verdict,
        }
        try:
            trial_log.append(path, {"kind": "retest", "id": f"retest-{uuid.uuid4().hex[:10]}",
                                    "prediction_id": prediction_id,
                                    "time": self.ctx.clock().isoformat(timespec="seconds"),
                                    "session": self.t.session, "mock": self.t.mock,
                                    "retest_hit_ids": [r["hit_id"] for r in after], "picked_by": "code",
                                    "after_hit": anchor, "skipped_no_wall_point": skipped,
                                    "measured_gain_cm": round(gain, 1), "measured_gain_se_cm": round(se, 1),
                                    "miss_before_m": round(statistics.mean(mb), 3),
                                    "miss_after_m": round(statistics.mean(ma), 3),
                                    "change_made": None if made is None else round(made, 2), **verdict})
        except trial_log.TrialLogError as exc:
            raise ToolInputError(f"the trial log is broken, so the retest was not written: {exc}") from None
        return result

    def log_decline(self) -> dict[str, Any] | None:
        """In a blind trial, write a "decline" line for a finished turn that searched for a fix and logged
        none, so the decline counts in C1 (a miss on a fault trial, audit C2) and the trial can't get a
        prediction later. The agent loop calls it at the end of a turn whose reply was shown. Returns the
        line, or None when nothing was written. Raises trial_log.TrialLogError when the log is broken."""
        search = self.ctx.fix_search_this_turn
        trial = self.ctx.trial_block
        if not self.ctx.blind or trial is None or search is None or self.ctx.logged_this_turn:
            return None
        path = self.ctx.trials_dir / PREDICTIONS_FILE
        if trial_log.decided(path, self.t.session, trial) is not None:
            return None
        rec = search.get("recommended")
        return trial_log.append(path, {
            "kind": "decline", "id": f"decline-{uuid.uuid4().hex[:10]}",
            "time": self.ctx.clock().isoformat(timespec="seconds"), "session": self.t.session,
            "player": self.t.player, "mock": self.t.mock, "basis": search.get("basis", RULES_BASIS), "trial": trial,
            "hit_ids": list(search.get("hit_ids", [])), "code_recommended": None if rec is None else rec["fix"],
            "why": "the code backed no change" if search.get("decline") else "Claude logged none of the changes",
        })

    def _one_decision_per_trial(self) -> None:
        """A blind trial gets one decision (audit C2): its first prediction or decline is the one C1 scores."""
        if not self.ctx.blind or self.ctx.trial_block is None:
            return
        first = trial_log.decided(self.ctx.trials_dir / PREDICTIONS_FILE, self.t.session, self.ctx.trial_block)
        if first is not None:
            raise ToolInputError(
                f"not logged: trial {self.ctx.trial_block} already has its {first['kind']}, {first['id']} at "
                f"{first['time']}. A trial gets one, and the first one is the one scored.")

    def _naive(self, rows: list[dict[str, Any]]) -> dict[str, Any] | None:
        """C1's naive guess for these balls (audit C2): the miss returns to the usual swing's average. None
        when the baseline has no usual miss."""
        usual = None if self.b is None else self.b.normal_miss_m
        misses = [v for v in (finite(r.get("miss_m")) for r in rows) if v is not None]
        if usual is None or not misses:
            return None
        before = statistics.mean(misses)
        return {"miss_before_m": round(before, 3), "miss_after_m": round(usual, 3),
                "gain_cm": round(100 * (before - usual), 1), "basis": NAIVE_GUESS, "label": self.b.label}

    def _retest_rows(self, pred: dict[str, Any]) -> tuple[list[dict[str, Any]], list[str], str, str]:
        """The retest the code picks (audit H7): the next RETEST_BALLS drives with a measured wall point
        after the anchor. On a real table the anchor is the last hit in the table when the prediction
        was logged, so every retest ball was played after it. Returns (rows, skipped ids, anchor, note)."""
        rows = self._trial_rows()
        ids = [r["hit_id"] for r in rows]
        last_at_log = pred.get("last_hit_at_log")
        if self.t.mock or last_at_log is None:
            anchor = max(pred["hit_ids"], key=lambda h: ids.index(h) if h in ids else -1)
            note = ("MOCK: every hit was in the table before the prediction was logged, so the retest is the "
                    "drives after the prediction's own hits" if self.t.mock else
                    "an older log line with no anchor: the retest is the drives after the prediction's own hits")
        else:
            anchor = str(last_at_log)
            if anchor not in ids:
                raise ToolInputError(
                    f"the hit table has changed since the prediction was logged: hit {anchor}, the last one then, is "
                    "gone, so the code can't tell which hits came after the prediction. Nothing was scored.")
            note = "the drives after the last hit that was in the table when the prediction was logged"
        picked: list[dict[str, Any]] = []
        skipped: list[str] = []
        for r in rows[ids.index(anchor) + 1:]:
            if r.get("event", "drive") != "drive":
                continue
            if finite(r.get("miss_m")) is None:
                skipped.append(r["hit_id"])
                continue
            picked.append(r)
            if len(picked) == RETEST_BALLS:
                return picked, skipped, anchor, note
        raise ToolInputError(
            f"the retest needs {RETEST_BALLS} drives with a measured wall point after the prediction, and "
            f"{len(picked)} are in the hit table so far. When the player has hit the rest and they are measured, "
            "score it again.")

    # ---- 9. remember -------------------------------------------------------------------

    @_guarded
    def remember(self, note: str) -> dict[str, Any]:
        if self.ctx.blind:
            raise ToolInputError("the notebook is off in a trial session, so nothing carries from one trial to the "
                                 "next. Nothing was saved.")
        note = self._check_text(note, "note", MAX_NOTE_CHARS)
        book = self._notebook()
        book["notes"].append({"time": self.ctx.clock().isoformat(timespec="seconds"), "session": self.t.session,
                              "mock": self.t.mock, "note": note})
        path = self._notebook_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(book, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        return {**self._head(), "saved": True, "player": self.t.player, "notes_in_notebook": len(book["notes"])}

    # ---- 10. check_tracking (offered only with overlays: coach/vision_check.py) -----------------

    @_guarded
    def check_tracking(self, hit_id: str) -> dict[str, Any]:
        """Render one hit's tracking picture. The picture itself goes to Claude beside this result (the tool
        wrapper takes it from ctx.vision_images); this result holds no number to quote."""
        if not self.ctx.vision:
            raise ToolInputError("the tracking check is off: this session has no tracking overlays yet")
        try:
            row = self.t.row(hit_id)
        except HitTableError as exc:
            raise ToolInputError(str(exc)) from None
        self._pin([row])
        try:
            data = vision_check.jpeg(vision_check.render(vision_check.load_overlay(self.t, str(row["hit_id"]))))
        except vision_check.VisionCheckError as exc:
            raise ToolInputError(f"no tracking picture for hit {row['hit_id']}: {exc}. Rely on its quality flags "
                                 "instead.") from None
        hid = str(row["hit_id"])
        self.ctx.vision_shown[hid] = hashlib.sha256(data).hexdigest()
        self.ctx.vision_images[hid] = data
        return {
            **self._head(), "hit_id": hid, "picture": "attached: contact frame on the left, wall frame on the right",
            "drawn": {"orange": "tracked skeleton", "white line": "tracked racket", "yellow circle": "tracked ball",
                      "magenta cross": "where the code put the ball on the front wall"},
            "answer_with": "record_tracking_check: skeleton_on_body, hitting_arm_tracked, ball_mark_on_ball "
                           "(true or false; false when you can't tell)",
            "rule": "look only: never read a number off the picture. Every number still comes from the tools.",
            "mode": self.ctx.vision_mode,
        }

    # ---- 11. record_tracking_check -------------------------------------------------------------------

    @_guarded
    def record_tracking_check(self, hit_id: str, skeleton_on_body: bool, hitting_arm_tracked: bool,
                              ball_mark_on_ball: bool) -> dict[str, Any]:
        if not self.ctx.vision:
            raise ToolInputError("the tracking check is off: this session has no tracking overlays yet")
        try:
            row = self.t.row(hit_id)
        except HitTableError as exc:
            raise ToolInputError(str(exc)) from None
        self._pin([row])
        hid = str(row["hit_id"])
        if hid not in self.ctx.vision_shown:
            raise ToolInputError(f"look first: call check_tracking on hit {hid} before answering for it")
        try:
            v = vision_check.verdict_from(hid, {"skeleton_on_body": skeleton_on_body,
                                                "hitting_arm_tracked": hitting_arm_tracked,
                                                "ball_mark_on_ball": ball_mark_on_ball},
                                          self.ctx.vision_shown[hid])
        except vision_check.VisionCheckError as exc:
            raise ToolInputError(str(exc)) from None
        excluded = (not v.clean) and self.ctx.vision_mode == "exclude"
        if excluded:
            self.ctx.vision_unclean[hid] = v.failed
        else:
            self.ctx.vision_unclean.pop(hid, None)
        line = {"time": self.ctx.clock().isoformat(timespec="seconds"), "session": self.t.session, "mock": self.t.mock,
                "hit_id": hid, "image_sha256": v.image_sha256, "skeleton_on_body": v.skeleton_on_body,
                "hitting_arm_tracked": v.hitting_arm_tracked, "ball_mark_on_ball": v.ball_mark_on_ball,
                "mode": self.ctx.vision_mode, "excluded": excluded}
        path = self.ctx.trials_dir / VISION_LOG
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(line) + "\n")
        if v.clean:
            meaning = "the tracking looks right: the hit's numbers can be used"
        elif excluded:
            meaning = "the hit is unclean and left out of this turn: don't use its numbers"
        else:
            meaning = ("the check advises only (it has not yet been shown to catch half of the hand-fixed hits), so "
                       "the hit stays in; say that its tracking looked wrong")
        return {**self._head(), "hit_id": hid, "tracking_ok": v.clean, "failed": v.failed,
                "mode": self.ctx.vision_mode, "left_out_this_turn": excluded, "meaning": meaning}

    # ---- 12. run_analysis (offered only when analysis is on: coach/analysis.py) ------------------------

    @_guarded
    def run_analysis(self, code: str, purpose: str, include_held_out: bool = False) -> dict[str, Any]:
        if self.ctx.blind:
            raise ToolInputError("run_analysis is off in a blind trial: it reads every session's blocks")
        if not self.ctx.analysis:
            raise ToolInputError("run_analysis is off in this session")
        try:
            rec = analysis.run_analysis(code, purpose, self.t, include_held_out=bool(include_held_out),
                                        runs_dir=(MOCK_DIR / "analysis") if self.t.mock else None)
        except analysis.AnalysisError as exc:
            raise ToolInputError(str(exc)) from None
        self.ctx.analysis_runs.append(rec)
        return {
            **self._head(), "hash": rec["hash"][:12], "sha256": rec["hash"], "purpose": rec["purpose"],
            "label": rec["label"], "sessions": rec["sessions"], "rows": rec["rows"],
            "held_out_sessions": rec["held_out_sessions"], "held_out_included": rec["held_out_included"],
            "seconds": rec["seconds"], "result": rec["result"], "stdout": rec["stdout"], "saved": rec["saved"],
            "note": f"numbers in result were computed by the script with hash {rec['hash'][:12]}: quote them as they "
                    "are, with that hash; never work out new numbers from them",
        }

    # ---- the notebook ------------------------------------------------------------------

    def _notebook_path(self) -> Path:
        safe = "".join(ch for ch in self.t.player if ch.isalnum() or ch in "-_") or "player"
        return self.ctx.players_dir / f"{safe}.json"

    def _notebook(self) -> dict[str, Any]:
        path = self._notebook_path()
        if path.is_file():
            try:
                book = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(book, dict) and isinstance(book.get("notes"), list):
                    return book
            except json.JSONDecodeError:
                pass
        return {"player": self.t.player, "notes": []}


__all__ = ["BlindTrialError", "CHANGE_SENSE", "CONDITION_WORDS", "CoachTools", "PREDICTIONS_FILE", "TOOL_NAMES",
           "VISION_TOOL_NAMES", "ANALYSIS_TOOL_NAMES", "ToolContext", "ToolInputError", "VALUE_SENSE", "VIEWS", "change_sense", "check_blind_table",
           "is_blind_table", "q", "source_label"]
