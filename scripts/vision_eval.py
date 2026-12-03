"""Can Claude tell which instruction a blind trial gave from its contact sheets alone? (Prompt 14, stretch.)

Run from services/, once all 20 blind trials are finished:

    python ../scripts/vision_eval.py
    python ../scripts/vision_eval.py --session 2026-12-09-trial

For each blind trial it shows Claude only the contact sheets of the trial's 5 baseline hits, each one the player's
hit (top row) above the same reference hit (bottom row) at five phases of the swing (reference/contact_sheet.py),
and asks which of the five instructions the player was given: late contact, early contact, open face, closed face
or play normally. Claude gets the pictures and the five instructions, nothing else: no hit ids, no numbers, no hit
table, no trial log and nothing the coach said. Each trial is its own request, so no answer can lean on another.

The order of things, so no answer can be fitted to the secret order:
1. It refuses to run, and asks and writes nothing, until the trial log (data/processed/trials/predictions.jsonl)
   says every trial is finished: each of T01 to T20 has its decision (a prediction or a decline) and each
   prediction has its retest line. It decides this from the log alone. The trial ids come from the design
   (coach/trial_design.py), never from the secret order.
2. It appends each answer to vision_eval.jsonl beside the trial log as soon as Claude gives it, hash-chained like
   the trial log (coach/trial_log.py). A trial with a line there is never asked again: the first answer stands, so
   running the script twice can't keep the better run. A refusal, a cut-off reply or an answer outside the five is
   logged as no answer. An API error (rate limit, network) logs nothing and stops the run: run it again and it
   carries on with the trials still to ask.
3. Only when every trial has its line does it read the secret order (order.json beside the trial log) and score:
   right out of all 20 trials against chance at 1 in 5, with the 95% Wilson interval and the chance of doing at
   least as well by guessing. A trial with no answer counts as wrong, and no trial is dropped.
4. Beside that score, and never changing it, it sets these answers against the coach's on C1's own trials: eyes
   against instruments (coach/eyes_score.py holds the rules, fixed on 3 Dec 2026). The trials are the fault trials
   C1 counts, and the coach is right or wrong on each exactly as coach/trial_score.py scores C1. The eyes are
   right when the answer logged here is the trial's own condition: "play normally", a refusal and no answer are
   misses. Both are held to C1's bar at chance 1 in 4, with the paired table and an exact McNemar p. Before it
   compares anything it checks the order against the commitment written before the trials, the way
   scripts/trial_report.py does (trial_run.check_commitment), and refuses the comparison on a mismatch.

The baseline hits, fixed before any trial: the trial block's drives in hit order, up to the last hit that was in
the table when the prediction was logged (its last_hit_at_log; for an older line without one, the latest of its own
hit_ids), never one of its retest hits, and of those the first five (BASELINE_BALLS). A decline gives no cue, so
every drive in its block was hit under the instruction alone: its block's first five drives. A hit whose contact
sheet can't be made (no skeleton file) is listed in the answer line and not replaced. The reference is the coach's
(coach/reference_tools.py: the template on file, or GHOST_REFERENCE_SESSION and GHOST_REFERENCE_PLAYER), and every
sheet shows the same reference hit: the clean one whose launch speed is nearest the reference median.

It writes `vision_eval` into docs/showcase/results.json, never from MOCK. --mock runs on the MOCK practice log
(data/processed/mock/trials/) with the MOCK table and the MOCK reference, and never writes results.json. It needs
ANTHROPIC_API_KEY in .env.local at the repo root while there are trials to ask. Like the trial log, the answers'
last hash can go somewhere with a time stamp you don't control:

    python -m coach.trial_log anchor --log ../data/processed/trials/vision_eval.jsonl

It writes the comparison as `eyes_vs_instruments`, under the same conditions and three more: never from a dry run,
only when the order matches its commitment, and only when `c1` in results.json is this session's finished count,
so the page never shows two counts for the coach. So run scripts/trial_report.py first:

    python ../scripts/trial_report.py
    python ../scripts/vision_eval.py

Run in the other order, it writes `vision_eval`, says the comparison is waiting for c1, and writes it on the next
run. A second run asks Claude nothing: every trial already has its answer line.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol

import anthropic

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "services"))

from coach import eyes_score, trial_log, trial_run  # noqa: E402
from coach.env import load_env  # noqa: E402
from coach.eyes_score import EyesScoreError  # noqa: E402
from coach.hits import PROCESSED_SESSIONS, RAW_SESSIONS, HitTable, HitTableError, load_mock, load_table  # noqa: E402
from coach.tools import MOCK_DIR, PREDICTIONS_FILE, TRIALS_DIR  # noqa: E402
from coach.trial_design import BASELINE_BALLS, CONDITIONS, TRIALS  # noqa: E402
from coach.trial_log import DECISIONS, TrialLogError  # noqa: E402
from coach.trial_score import (  # noqa: E402
    ALPHA, TrialScoreError, bar, binomial_tail, read_order, trial_records, wilson,
)
from coach.vision_check import image_block  # noqa: E402

RESULTS = ROOT / "docs" / "showcase" / "results.json"
ORDER_FILE = "order.json"
ANSWERS_FILE = "vision_eval.jsonl"
ANSWER_KIND = "vision_answer"
TRIAL_IDS: tuple[str, ...] = tuple(f"T{i:02d}" for i in range(1, TRIALS + 1))
CHANCE = 1 / len(CONDITIONS)  # one of five instructions at random
MODEL = "claude-opus-5-5"
MAX_TOKENS = 16000
EFFORT = "high"
MAX_WHY_CHARS = 400

ANSWERED = "answered"
REFUSED, CUT_OFF, UNREADABLE, NO_SHEETS = "refused", "cut off", "unreadable", "no sheets"
STATUSES = (ANSWERED, REFUSED, CUT_OFF, UNREADABLE, NO_SHEETS)
NO_ANSWER = "no answer"  # what a trial whose status isn't ANSWERED said, in the confusion table

# What the player was told, in the words the prompt uses. The keys are the trial conditions.
INSTRUCTIONS: dict[str, str] = {
    "late": "late contact: meet the ball later than usual, further back",
    "early": "early contact: meet the ball earlier than usual, further in front",
    "open": "open face: the racket face tilted up at contact",
    "closed": "closed face: the racket face tilted down at contact",
    "normal": "play normally: the usual swing, with no change",
}
assert tuple(INSTRUCTIONS) == CONDITIONS

PROMPT = """These are {n} contact sheets, one per forehand drive, all hit by one squash player in one block of a \
blind trial. Before the block the player was given one of five instructions, each equally likely, and hit every \
one of these drives with it:

{instructions}

In each picture the top row is the player at five moments of the swing (backswing, top, forward, contact, \
finish), with an orange skeleton drawn on. The bottom row is the same five moments of one clean forehand by a \
reference player, with a violet skeleton. It is the same reference hit in every picture, and the reference is a \
different person, so some differences are only style. A panel is either a video frame or the skeleton alone, and \
the skeleton has no racket. A left-hander's panels are mirrored, so both rows swing like right-handers.

Which instruction was the player given? Pick exactly one. Look only: don't estimate any angle, speed, distance or \
other number. In "why", say in at most 40 words what you saw that decided it."""

ANSWER_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "instruction": {"type": "string", "enum": list(CONDITIONS)},
        "why": {"type": "string"},
    },
    "required": ["instruction", "why"],
    "additionalProperties": False,
}

RULE = ("Each of the 20 blind trials is one request: Claude sees only the contact sheets of the trial's baseline hits "
        "(its block's first 5 drives hit before its decision, never a retest hit) beside one reference hit, and picks "
        "one of the five instructions. Every answer is logged, hash-chained, before the secret order is read, and the "
        "first answer for a trial stands. Scored as right out of all 20 trials against chance at 1 in 5: a refusal, "
        "a cut-off or unreadable reply, or a trial with no contact sheet counts as wrong.")


class VisionEvalError(ValueError):
    """The eval can't run or can't be scored."""


class NotFinished(VisionEvalError):
    """The trial log doesn't say every trial is finished yet."""


class SheetError(ValueError):
    """No contact sheet for this hit."""


class Sheets(Protocol):
    """Makes the contact sheets. sheet() raises SheetError when a hit has none."""
    mock: bool
    reference: dict[str, Any]

    def sheet(self, hit_id: str) -> tuple[bytes, dict[str, Any]]: ...


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _shown(path: Path) -> str:
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


# ---- 1. the trial log says every trial is finished ---------------------------------------------------

@dataclass(frozen=True)
class Finished:
    session: str
    decisions: dict[str, dict[str, Any]]  # trial -> its first prediction or decline line
    retests: dict[str, dict[str, Any]]  # prediction id -> its first retest line


def finished(entries: list[dict[str, Any]], *, session: str | None = None, allow_mock: bool = False) -> Finished:
    """Every trial's decision, once the log says all of T01 to T20 are finished. Raises NotFinished, naming what is
    missing, otherwise. It reads the trial log only, never the order. MOCK lines are skipped unless allow_mock."""
    ids = set(TRIAL_IDS)
    lines = [e for e in entries if e.get("kind") in DECISIONS and e.get("trial") in ids
             and (allow_mock or not e.get("mock"))]
    if session is None:
        sessions = sorted({str(e.get("session")) for e in lines})
        if len(sessions) > 1:
            raise NotFinished(f"the trial log answers trials in more than one session ({', '.join(sessions)}): "
                              "name the trial session with --session")
        if not sessions:
            raise NotFinished("no trial has a prediction or a decline in the trial log yet")
        session = sessions[0]
    decisions: dict[str, dict[str, Any]] = {}
    for e in lines:
        if str(e.get("session")) == session:
            decisions.setdefault(str(e["trial"]), e)  # a trial's first decision is the one that counts
    retests: dict[str, dict[str, Any]] = {}
    for e in entries:
        if e.get("kind") == "retest" and e.get("prediction_id"):
            retests.setdefault(str(e["prediction_id"]), e)
    missing = []
    for trial in TRIAL_IDS:
        d = decisions.get(trial)
        if d is None:
            missing.append(f"{trial} (no prediction or decline)")
        elif d["kind"] == "prediction" and str(d.get("id")) not in retests:
            missing.append(f"{trial} (prediction {d.get('id')} has no retest line)")
    if missing:
        raise NotFinished(f"{len(missing)} of {TRIALS} trials in session {session} aren't finished in the trial log: "
                          + ", ".join(missing))
    return Finished(session, decisions, retests)


# ---- 2. the baseline hits and their contact sheets --------------------------------------------------

def baseline_hits(table: HitTable, trial: str, decision: dict[str, Any],
                  retest: dict[str, Any] | None) -> tuple[list[str], str]:
    """The trial's baseline hits, the rule in the module docstring, and how the cut was made."""
    ids = [str(r["hit_id"]) for r in table.rows
           if str(r.get("block")) == trial and r.get("event", "drive") == "drive"]
    if not ids:
        return [], f"block {trial} has no drives in the hit table"
    if decision.get("kind") != "prediction":
        return ids[:BASELINE_BALLS], "a decline gives no cue: the block's first drives"
    last = decision.get("last_hit_at_log")
    if last is not None and str(last) in ids:
        cut, how = ids.index(str(last)), "the block's first drives up to the last hit in the table at the prediction"
    else:
        own = [ids.index(str(h)) for h in decision.get("hit_ids") or [] if str(h) in ids]
        if not own:
            return [], ("can't tell which of the block's hits came before the prediction: neither its "
                        "last_hit_at_log nor its own hits are in the hit table")
        cut, how = max(own), "the block's first drives up to the latest of the prediction's own hits"
    after = {str(h) for h in (retest or {}).get("retest_hit_ids") or []}
    return [h for h in ids[:cut + 1] if h not in after][:BASELINE_BALLS], how


class ContactSheets:
    """The contact sheets, made by the coach's own reference tools (coach/reference_tools.py get_contact_sheet), so
    the eval sees the pictures watch-both shows. They are saved with the session's other sheets."""

    def __init__(self, table: HitTable, *, sessions_dir: Path = PROCESSED_SESSIONS, raw_dir: Path = RAW_SESSIONS,
                 sheets_dir: Path | None = None) -> None:
        from coach.reference_tools import reference_tools_for
        from coach.tools import CoachTools, ToolContext

        # Not blind: Claude gets none of the coach's tool results here, only the pictures, which hold no words but
        # the phase names (and MOCK).
        ctx = ToolContext(table=table, blind=False, baseline=None, vision=False, vision_mode="advise",
                          analysis=False, own_swing=False, sessions_dir=sessions_dir)
        tools = reference_tools_for(ctx, CoachTools(ctx), asked=True, sessions_dir=sessions_dir, raw_dir=raw_dir,
                                    sheets_dir=sheets_dir, pro_template=None)
        if tools is None:
            raise VisionEvalError("no reference to put beside the hits: make the reference template first "
                                  "(python -m reference.template <session>), with GHOST_REFERENCE unset or 1")
        self.tools = tools
        self.mock = tools.mock
        self.reference = {"session": tools.source.ref.session, "player": tools.source.ref.player,
                          "label": tools.ref_label}

    def sheet(self, hit_id: str) -> tuple[bytes, dict[str, Any]]:
        from coach.tools import ToolInputError

        try:
            result = self.tools.get_contact_sheet(hit_id)
        except ToolInputError as exc:
            raise SheetError(str(exc)) from None
        data = self.tools.images.pop(result["sheet_id"])
        return data, {"sheet_id": result["sheet_id"], "reference_hit_id": result["reference"]["hit_id"],
                      "panels": result["you"].get("source")}


# ---- 3. asking Claude -------------------------------------------------------------------------------

@dataclass(frozen=True)
class Reply:
    status: str
    answer: str | None = None
    why: str | None = None
    served_model: str | None = None


def prompt(n: int) -> str:
    return PROMPT.format(n=n, instructions="\n".join(f'- "{c}": {INSTRUCTIONS[c]}' for c in CONDITIONS))


def request(sheets: list[bytes]) -> dict[str, Any]:
    """The one request for one trial: each picture as an image block under its number, then the question."""
    content: list[dict[str, Any]] = []
    for i, data in enumerate(sheets, start=1):
        content += [{"type": "text", "text": f"Hit {i} of {len(sheets)}:"}, image_block(data)]
    content.append({"type": "text", "text": prompt(len(sheets))})
    return {"model": MODEL, "max_tokens": MAX_TOKENS, "messages": [{"role": "user", "content": content}],
            "output_config": {"effort": EFFORT, "format": {"type": "json_schema", "schema": ANSWER_SCHEMA}}}


def ask_claude(client: Any, sheets: list[bytes]) -> Reply:
    """Claude's answer for one trial's pictures (structured output, streamed). API errors are raised, not answers."""
    with client.messages.stream(**request(sheets)) as stream:
        message = stream.get_final_message()
    served = getattr(message, "model", None)
    reason = getattr(message, "stop_reason", None)
    if reason == "refusal":
        return Reply(REFUSED, served_model=served)
    if reason in ("max_tokens", "model_context_window_exceeded"):
        return Reply(CUT_OFF, served_model=served)
    text = next((b.text for b in message.content if getattr(b, "type", None) == "text"), None)
    try:
        data = json.loads(text) if text is not None else None
    except json.JSONDecodeError:
        data = None
    answer = data.get("instruction") if isinstance(data, dict) else None
    if answer not in CONDITIONS:
        return Reply(UNREADABLE, served_model=served)
    return Reply(ANSWERED, answer, str(data.get("why") or "")[:MAX_WHY_CHARS], served)


def answered(path: Path, session: str) -> dict[str, dict[str, Any]]:
    """The trials that already have an answer line for this session, each with its first line."""
    out: dict[str, dict[str, Any]] = {}
    for e in trial_log.read_log(path):
        if e.get("kind") == ANSWER_KIND and e.get("session") == session and e.get("trial") in TRIAL_IDS:
            out.setdefault(str(e["trial"]), e)
    return out


def ask_all(done: Finished, table: HitTable, sheets: Sheets, client: Any, answers_path: Path, *,
            clock: Callable[[], datetime] = _now, out: Callable[[str], None] = print) -> dict[str, dict[str, Any]]:
    """Ask about every trial without an answer line yet, in trial order, appending each answer as it comes."""
    have = answered(answers_path, done.session)
    for trial in TRIAL_IDS:
        if trial in have:
            continue
        decision = done.decisions[trial]
        hit_ids, how = baseline_hits(table, trial, decision, done.retests.get(str(decision.get("id"))))
        shown: list[tuple[str, bytes, dict[str, Any]]] = []
        no_sheet: list[dict[str, str]] = []
        for hit_id in hit_ids:
            try:
                data, info = sheets.sheet(hit_id)
            except SheetError as exc:
                no_sheet.append({"hit_id": hit_id, "why": str(exc)})
                continue
            shown.append((hit_id, data, info))
        reply = ask_claude(client, [data for _, data, _ in shown]) if shown else Reply(NO_SHEETS)
        reference = dict(sheets.reference)
        if shown:
            reference["hit_id"] = shown[0][2].get("reference_hit_id")
        have[trial] = trial_log.append(answers_path, {
            "kind": ANSWER_KIND, "id": f"vision-{uuid.uuid4().hex[:10]}",
            "time": clock().isoformat(timespec="seconds"), "session": done.session, "trial": trial,
            "mock": bool(sheets.mock or table.mock), "model": MODEL, "served_model": reply.served_model,
            "decision": {"kind": decision.get("kind"), "id": decision.get("id")}, "baseline": how,
            "hit_ids": [h for h, _, _ in shown], "no_sheet": no_sheet,
            "sheets": [{"hit_id": h, "sheet_id": info.get("sheet_id"), "panels": info.get("panels"),
                        "sha256": hashlib.sha256(data).hexdigest()} for h, data, info in shown],
            "reference": reference, "status": reply.status, "answer": reply.answer, "why": reply.why,
        })
        said = f" ({reply.answer})" if reply.answer else ""
        out(f"{trial}: {reply.status}{said}, {len(shown)} contact sheet{'s' if len(shown) != 1 else ''}")
    return have


# ---- 4. scoring, only after every answer is logged ---------------------------------------------------

def _share(p: float) -> str:
    return "less than 0.1%" if p < 0.001 else f"{p:.1%}"


def score(answers: dict[str, dict[str, Any]], order: dict[str, str], *, session: str, answers_path: Path,
          clock: Callable[[], datetime] = _now) -> dict[str, Any]:
    """The vision_eval entry: right out of all 20 trials against chance at 1 in 5."""
    if set(order) != set(TRIAL_IDS):
        raise TrialScoreError(f"the order's trials ({', '.join(order)}) aren't the design's {TRIAL_IDS[0]} to "
                              f"{TRIAL_IDS[-1]}")
    missing = [t for t in TRIAL_IDS if t not in answers]
    if missing:  # never reached through run(): it reads the order only once every trial has its line
        raise VisionEvalError(f"no answer line yet for {', '.join(missing)}: nothing is scored")
    n = len(TRIAL_IDS)
    confusion = {c: {s: 0 for s in (*CONDITIONS, NO_ANSWER)} for c in CONDITIONS}
    statuses = dict.fromkeys(STATUSES, 0)
    trials, references = [], []
    for trial in TRIAL_IDS:
        line, given = answers[trial], order[trial]
        said = line.get("answer") if line.get("status") == ANSWERED and line.get("answer") in CONDITIONS else None
        confusion[given][said or NO_ANSWER] += 1
        statuses[str(line.get("status"))] = statuses.get(str(line.get("status")), 0) + 1
        trials.append({"trial": trial, "given": given, "said": said, "status": line.get("status"),
                       "right": said == given, "hits_shown": len(line.get("hit_ids") or [])})
        ref = {k: (line.get("reference") or {}).get(k) for k in ("session", "player", "label", "hit_id")}
        if line.get("sheets") and ref not in references:
            references.append(ref)
    right = sum(t["right"] for t in trials)
    lo, hi = wilson(right, n) or (0.0, 1.0)
    p = binomial_tail(right, n, CHANCE)
    b = bar(n, CHANCE)
    lines = [answers[t] for t in TRIAL_IDS]
    sheets = [s for line in lines for s in line.get("sheets") or []]
    label = "MOCK" if any(line.get("mock") for line in lines) else "MEASURED"
    last = trial_log.read_log(answers_path)
    return {
        "claim": "Vision eval (Prompt 14 stretch): which instruction a blind trial gave, told from the contact "
                 "sheets of its baseline hits alone",
        "label": label, "session": session, "model": MODEL,
        "result": (("MOCK: " if label == "MOCK" else "")
                   + f"Claude named the instruction in {right} of {n} blind trials from the contact sheets alone, "
                   f"against {n * CHANCE:g} by chance (1 in 5). 95% Wilson interval {lo:.0%} to {hi:.0%}; guessing "
                   f"does at least this well {_share(p)} of the time."),
        "right": right, "of": n, "chance": CHANCE, "p_value": round(p, 4), "bar": b, "met": None if b is None else right >= b,
        "alpha": ALPHA, "wilson_95": [round(lo, 3), round(hi, 3)],
        "answered": statuses[ANSWERED], "no_answer": {s: statuses[s] for s in STATUSES if s != ANSWERED},
        "by_instruction": {c: {"right": sum(t["right"] for t in trials if t["given"] == c),
                               "of": sum(t["given"] == c for t in trials)} for c in CONDITIONS},
        "confusion": confusion,
        "hits_shown": len(sheets), "shown_as_video": sum(s.get("panels") == "video" for s in sheets),
        "hits_without_sheet": sum(len(line.get("no_sheet") or []) for line in lines),
        "references": references, "trials": trials,
        "answers_log": _shown(answers_path), "answers_last_hash": last[-1]["hash"] if last else None,
        "rule": RULE, "scored_at": clock().isoformat(timespec="seconds"),
    }


# ---- 5. eyes against instruments, on C1's own trials -------------------------------------------------

def eyes_vs_instruments(log_path: Path, order_path: Path, order: dict[str, str], vision: dict[str, Any], *,
                        session: str, answers_path: Path, allow_mock: bool = False,
                        clock: Callable[[], datetime] = _now) -> dict[str, Any]:
    """The eyes_vs_instruments entry: the vision answers just scored, set against the coach's on the fault trials C1
    counts (coach/eyes_score.py). Call it only after score(), so every answer was logged before the order was read.
    It checks the order against its commitment first, the way scripts/trial_report.py does, and raises
    TrialScoreError on a mismatch. Raises EyesScoreError when the two don't cover the same finished trials."""
    commitment = trial_run.check_commitment(log_path, order_path, session=session)
    if commitment.get("verified") is False:
        raise TrialScoreError(f"the secret order does not match its commitment in the trial log "
                              f"({commitment['committed'][:16]}..., written {commitment.get('committed_at')}): "
                              "the order was changed after the trials began, so the eyes are not set against the "
                              "instruments")
    entries = trial_log.read_log(log_path)
    # finished() has already found every trial's decision in the log, so every trial counts as played whatever
    # the hit table holds: these are the fault trials scripts/trial_report.py counts for C1.
    records = trial_records(order, entries, session=session, allow_mock=allow_mock)
    unplayed = [t.trial for t in records if not t.played]
    if unplayed:  # never reached through run(): finished() refuses first
        raise EyesScoreError(f"{', '.join(unplayed)} not played yet: nothing is compared until every trial is finished")
    entry = eyes_score.compare(records, vision["trials"], mock=allow_mock or vision["label"] != "MEASURED")
    entry["dry_run"] = any(e.get("dry_run") for e in entries if e.get("session") == session)
    if entry["dry_run"]:
        entry["result"] = f"DRY RUN on made-up or old hits, not a result: {entry['result']}"
    return {**entry, "session": session, "model": vision["model"], "order_commitment": commitment,
            "trial_log": _shown(log_path), "trial_log_last_hash": entries[-1]["hash"] if entries else None,
            "answers_log": _shown(answers_path), "answers_last_hash": vision["answers_last_hash"],
            "script": "scripts/vision_eval.py", "scored_at": clock().isoformat(timespec="seconds")}


def c1_in(results_path: Path) -> Any:
    """The `c1` entry scripts/trial_report.py wrote, or None when there is none to read."""
    try:
        results = json.loads(results_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return results.get("c1") if isinstance(results, dict) else None


# ---- the run -----------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Scored:
    vision: dict[str, Any]  # the vision_eval entry: right out of all 20
    eyes: dict[str, Any] | None  # the eyes_vs_instruments entry, or None when it was refused
    eyes_refused: str | None = None  # why


def make_client() -> Any:
    """The API client, once the key is in the environment (.env.local at the repo root; never printed)."""
    load_env()
    if not os.environ.get("ANTHROPIC_API_KEY", "").strip():
        raise VisionEvalError("ANTHROPIC_API_KEY is not set: add it to .env.local at the repo root")
    return anthropic.Anthropic()


def table_for(session: str, *, allow_mock: bool, sessions_dir: Path) -> HitTable:
    if allow_mock:
        return load_mock()
    table = load_table(session, sessions_dir=sessions_dir)
    if table.mock or table.session != session:
        raise HitTableError(f"no hit table for session {session}")
    return table


def run(log_path: Path, *, answers_path: Path | None = None, order_path: Path | None = None,
        session: str | None = None, allow_mock: bool = False, sessions_dir: Path = PROCESSED_SESSIONS,
        raw_dir: Path = RAW_SESSIONS, clock: Callable[[], datetime] = _now,
        out: Callable[[str], None] = print) -> Scored:
    """Check the trial log, ask about every trial not asked yet, then read the order and score, and set the eyes
    against the instruments. Raises NotFinished (nothing asked or written), VisionEvalError, TrialLogError,
    HitTableError, TrialScoreError (every answer is logged, nothing scored) and anthropic.APIError (the answers so
    far are logged). A comparison that is refused doesn't stop the all-20 score: Scored says why."""
    trial_log.verify_chain(log_path)
    done = finished(trial_log.read_log(log_path), session=session, allow_mock=allow_mock)
    out(f"All {TRIALS} trials of session {done.session} are finished in the trial log.")
    answers_path = answers_path or log_path.parent / ANSWERS_FILE
    order_path = order_path or log_path.parent / ORDER_FILE
    trial_log.verify_chain(answers_path)
    have = answered(answers_path, done.session)
    if len(have) < TRIALS:
        out(f"{len(have)} of {TRIALS} trials already answered; asking about the other {TRIALS - len(have)}.")
        client = make_client()
        table = table_for(done.session, allow_mock=allow_mock, sessions_dir=sessions_dir)
        sheets = ContactSheets(table, sessions_dir=sessions_dir, raw_dir=raw_dir)
        have = ask_all(done, table, sheets, client, answers_path, clock=clock, out=out)
    else:
        out(f"All {TRIALS} trials already answered in {answers_path.name}: nothing to ask.")
    trial_log.verify_chain(answers_path)
    if len(have) < TRIALS:  # pragma: no cover - ask_all gives every trial a line or raises
        raise VisionEvalError("not every trial has an answer line, so the order is not read")
    order = read_order(order_path)  # the first time the secret order is opened
    vision = score(have, order, session=done.session, answers_path=answers_path, clock=clock)
    try:
        eyes = eyes_vs_instruments(log_path, order_path, order, vision, session=done.session,
                                   answers_path=answers_path, allow_mock=allow_mock, clock=clock)
    except (TrialScoreError, EyesScoreError) as exc:
        return Scored(vision, None, str(exc))
    return Scored(vision, eyes)


def write_results(path: Path, entry: dict[str, Any], key: str = "vision_eval") -> None:
    """Set results["vision_eval"] (or another key of this script's), keeping every other entry as it is."""
    try:
        results = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(results, dict):
            raise ValueError("results.json is not an object")
    except FileNotFoundError:
        results = {}
    results[key] = entry
    path.write_text(json.dumps(dict(sorted(results.items())), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--session", help="the trial session (default: the one session the log's trial lines name)")
    parser.add_argument("--log", type=Path, help="the trial log (default: data/processed/trials/predictions.jsonl)")
    parser.add_argument("--order", type=Path, help=f"the secret order (default: {ORDER_FILE} beside the trial log)")
    parser.add_argument("--answers", type=Path, help=f"the answer log (default: {ANSWERS_FILE} beside the trial log)")
    parser.add_argument("--sessions-dir", type=Path, default=PROCESSED_SESSIONS,
                        help="the sessions' hit tables, skeletons and reference template (default: data/processed/sessions)")
    parser.add_argument("--raw-dir", type=Path, default=RAW_SESSIONS,
                        help="the sessions' phone clips, for video panels (default: data/raw/sessions)")
    parser.add_argument("--results", type=Path, default=RESULTS)
    parser.add_argument("--mock", action="store_true", help="the MOCK practice log; never writes results.json")
    parser.add_argument("--no-write", action="store_true", help="print the entry without writing results.json")
    args = parser.parse_args(argv)
    log_path = args.log or (MOCK_DIR / "trials" if args.mock else TRIALS_DIR) / PREDICTIONS_FILE
    try:
        scored = run(log_path, answers_path=args.answers, order_path=args.order, session=args.session,
                     allow_mock=args.mock, sessions_dir=args.sessions_dir, raw_dir=args.raw_dir)
    except NotFinished as exc:
        print(f"Not run: {exc}. Nothing was asked or written.", file=sys.stderr)
        return 2
    except TrialScoreError as exc:
        print(f"Every answer is logged, but not scored: {exc}", file=sys.stderr)
        return 1
    except anthropic.APIError as exc:
        print(f"Stopped by the API ({type(exc).__name__}: {exc}). The answers so far are logged; run it again to "
              "carry on.", file=sys.stderr)
        return 1
    except (VisionEvalError, TrialLogError, HitTableError) as exc:
        print(f"Not run: {exc}", file=sys.stderr)
        return 1
    entry, eyes = scored.vision, scored.eyes
    print(entry["result"])
    if eyes is not None:
        print(f"Eyes against instruments: {eyes['result']}")
        print(eyes["reading"])
    if args.mock or args.no_write or entry["label"] != "MEASURED":
        print("results.json not touched.")
        return 0
    write_results(args.results, entry)
    print(f"wrote vision_eval to {_shown(args.results)}")
    # The comparison is written only when it is real, its order was checked, and c1 holds the same count.
    key = eyes_score.KEY
    if eyes is None:
        print(f"{key} not written: {scored.eyes_refused}.", file=sys.stderr)
        return 1
    if eyes["label"] != "MEASURED" or eyes["dry_run"]:
        print(f"{key} not written: a dry run or MOCK never goes into results.json.")
        return 0
    waiting = eyes_score.c1_mismatch(c1_in(args.results), eyes)
    if waiting is not None:
        print(f"{key} not written yet: {waiting}. It stands beside c1, so run scripts/trial_report.py first, then "
              "this again: nothing is asked twice.")
        return 0
    write_results(args.results, eyes, key)
    print(f"wrote {key} to {_shown(args.results)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
