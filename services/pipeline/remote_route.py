"""POST /remote/coach: the phone asks the coach about the clip it just sent. Owner: aryan.

The phone as the remote (3 Dec 2026): swing, the phone speaks the coach's cue, swing again. GhostCapture
sends a clip (pipeline/capture_route.py), reads that reply, and then asks this route to coach the clip's
hits, so nobody has to walk to the laptop:

    POST /remote/coach   {"session": "2026-12-05-data1", "hit_ids": ["2026-12-05-data1-GC_..._B01-001", ...]}
    POST /remote/coach   {"rehearsal": true}

with the same X-Ghost-Token header as the upload (capture_route.token_refusal: with GHOST_CAPTURE_TOKEN unset
every request is refused). `hit_ids` is the capture reply's table["hit_ids"]. `"voice": false` leaves the
ElevenLabs call out, for a phone that will not play it.

What it does: one turn of the showcase coach agent (coach/session_agent.py, the agent behind /agent/turn) on
those hits, run to its end instead of streamed, with the message "Coach me on these hits: <ids>." The agent
works exactly as it does for the web page: it measures nothing itself, its tools compute every number, its
number checker reads every sentence before it is kept, and the turn is recorded in public/agent-runs/ so the
web coach panel can replay it. A clip with more than 30 hits is coached on its last 30, the most one tool call
takes, and the reply's `note` says so.

The reply (200):

    ok          true
    session     the session coached
    label       "MEASURED" or "MOCK": what the hits are
    basis       the fix finder's mark, from model/agent.py fix_finder_basis: "RULES, not learned" or the
                learned model's own line
    hit_ids     the hits the coach was asked about
    cue         the spoken cue, or null when the coach named no fix
    fix         null, or {"id", "name", "size", "caption"}: the fix the coach logged a prediction for. size
                is the tool's own number, name is the id with spaces, caption is the coach's caption from
                its show call (or null)
    prediction  null, or {"label": "PREDICTED", "prediction_id", "basis", "gain": {"middle", "low", "high"},
                "hits_used", "retest_range": {"low", "high"}, "miss_before", "miss_after", "detectable"}
    declined    true when the coach searched for a fix and backed none
    message     plain words on what happened, always there: with no fix it says so
    text        the coach's own short reply, as its number checker passed it
    audioUrl    "data:audio/mpeg;base64,..." of ElevenLabs saying exactly `cue` (coach/voice.py), or null
    audio_note  null, or why there is no audio (no key, the call failed, not asked for)
    ghost_path  the web path to open for this turn (see below)
    ghost_note  what that page shows
    run_id      the recorded run, public/agent-runs/<run_id>.json
    rehearsal   true for a MOCK rehearsal
    note        null, or something the player should know (hits left out)
    seconds     how long the route took

Numbers: this route never works one out and never writes one. Every number under `fix` and `prediction` is
copied, with its unit, label and direction word, from the result of the log_prediction tool call the agent
made in this same turn: {"value", "unit", "label"} plus "unc" and "direction" when the tool gave them. Each
keeps its own label, so miss_before says MEASURED (or MOCK) inside a PREDICTED prediction. With no prediction
logged this turn, `fix` and `prediction` are null and `message` says the coach named no fix.

ghost_path is "/ghost#agent-heading": the coach panel of the web page, where this turn is the newest
recorded run and Replay shows its caption, its front wall with the PREDICTED point, and its cue. The web
page has no address that picks one session hit and draws its ghost in 3D yet (?swing= finds catalogue
swings only), so that is the nearest page there is. Only ghost_path() needs to change when one exists.

A rehearsal is the same turn on the MOCK fixture's late block, for testing the whole chain at home, where
there is no ball and so no hits to coach. Everything in its reply is labelled MOCK.

Trials: the blind trial routine (scripts/blind_trial.py) coaches trial sessions, and the phone must never
trigger or log a trial prediction. So a session whose name has the role trial (measure/session_name.py),
and any table coach/tools.is_blind_table calls blind (a T01-style block, GHOST_BLIND=1), is refused with a
409 before a table is read or an agent is made, and again if the table turns blind while the turn runs. And
this route never writes the trial log (data/processed/trials/): its agent's log_prediction writes to
data/processed/remote/trials/ instead (GHOST_REMOTE_DIR moves it), with its own notebook beside it, so
nothing the phone does is read by the trial tools, scored as a trial, or carried into the web coach's notes.
A MOCK rehearsal keeps the MOCK copies (data/processed/mock/). One thing is shared on purpose: the recording
in public/agent-runs/, like every other turn, so a phone turn on a real session counts among C5's recorded
turns (scripts/agent_eval.py).

Refusals and failures are JSON, {"ok": false, "stage_failed": ..., "detail": "plain words"}, never a stack
trace: 503 and 401 for the token, 400, 413 and 422 for a bad request, 404 for a session with no hit table,
409 for a trial, 429 when a turn is already running (one at a time), 502 when the agent or the Claude API
failed or its reply failed the number check twice, 504 when the turn passed GHOST_REMOTE_TIMEOUT_S (150 s),
408 when the phone hung up (nobody reads that one). A turn that could not start says why when the reason was
written for a person (the hit table's, the height-slope lock's); any other error is named by its type only.
A failed or missing voice is not a failure: audioUrl is null and the cue stays. No API key is ever put in a
reply or a log: a failure is reported by the agent's own fixed message, by one of those written reasons or
by an exception's type name, and any configured key or token is cut out of every reply before it leaves.

If the phone hangs up (Cancel), the turn stops at its next step and is rolled back.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import math
import os
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Header, Request
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from starlette.concurrency import run_in_threadpool
from starlette.requests import ClientDisconnect
from starlette.responses import JSONResponse

from coach.env import load_env
from coach.height_lock import HeightLockError
from coach.hits import REPO_ROOT, HitTable, HitTableError, load_mock, load_table
from coach.tools import MAX_HITS_PER_CALL, TRIALS_DIR, BlindTrialError, ToolContext, is_blind_table
from measure.session_name import SessionNameError, parse
from model.agent import fix_finder_basis
from pipeline.capture_route import SESSION_RE, Refused, out_sessions, token_refusal

log = logging.getLogger(__name__)

router = APIRouter()

HIT_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,239}$")
MAX_HIT_IDS = 500  # a clip's hits (capture takes `played` up to 500); the coach is asked about the last 30
MAX_BODY_BYTES = 256 * 1024
TURN_TIMEOUT_S = 150.0  # a turn usually takes 30 to 90 s
VOICE_TIMEOUT_S = 12.0
POLL_S = 0.2  # how often the route looks at the turn, and at whether the phone is still there
REMOTE_DIR = REPO_ROOT / "data" / "processed" / "remote"  # the phone's own prediction log and notebook
REHEARSAL_BLOCK = "late"  # the MOCK fixture's block a rehearsal coaches
GHOST_PATH = "/ghost#agent-heading"
GHOST_NOTE = ("the coach panel: this turn is the newest recorded run there (Replay). The web page does not "
              "draw a session hit's ghost in 3D yet.")
TRIAL_REASON = ("this is a trial session, so the phone does not ask the coach: the blind trial routine coaches "
                "trials (scripts/blind_trial.py)")
SECRET_ENV = ("ANTHROPIC_API_KEY", "ELEVENLABS_API_KEY", "GHOST_CAPTURE_TOKEN")
QUANTITY_KEYS = ("value", "unit", "label", "unc", "direction")

_TURN_LOCK = threading.Lock()  # one phone turn at a time; a second one is told so, not queued


class CoachRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    session: str | None = Field(default=None, min_length=1, max_length=100)
    hit_ids: list[str] | None = Field(default=None, min_length=1, max_length=MAX_HIT_IDS)
    rehearsal: bool = False
    voice: bool = True


class PhoneContext(ToolContext):
    """The coach's tools for a turn the phone asked for. The agent reads the hit table again when a turn starts
    and before it logs a prediction; if that table has become a blind one (a T01 block arrived, GHOST_BLIND was
    set), the turn stops there and nothing is logged."""

    def refresh(self) -> bool:
        reloaded = super().refresh()
        if is_blind_table(self.table):
            raise HitTableError(TRIAL_REASON)
        return reloaded


# ---- what the tests replace: the table, the agent, the voice ----------------------------------------

def remote_dir() -> Path:
    return Path(os.environ.get("GHOST_REMOTE_DIR") or REMOTE_DIR)


def turn_timeout_s() -> float:
    try:
        seconds = float(os.environ.get("GHOST_REMOTE_TIMEOUT_S") or TURN_TIMEOUT_S)
    except ValueError:
        return TURN_TIMEOUT_S
    return seconds if math.isfinite(seconds) and seconds > 0 else TURN_TIMEOUT_S


def load_hits(session: str) -> HitTable:
    """The session's hit table, where the capture route keeps it."""
    return load_table(session, sessions_dir=out_sessions())


def phone_context(table: HitTable, **kwargs: Any) -> ToolContext:
    """The tools' shared state for a phone turn. Its prediction log is never the trial log: a real session's
    is remote_dir()/trials, with its notebook beside it, and the MOCK table keeps the MOCK copies
    (data/processed/mock/). kwargs are ToolContext's own fields, for tests."""
    if not table.mock:
        base = remote_dir()
        kwargs.setdefault("trials_dir", base / "trials")
        kwargs.setdefault("players_dir", base / "players")
        kwargs.setdefault("sessions_dir", out_sessions())
    ctx = PhoneContext.for_table(table, **kwargs)
    if ctx.trials_dir.resolve() == TRIALS_DIR.resolve():
        raise RuntimeError("the phone's coach must not write the trial log")
    return ctx


def new_agent(table: HitTable) -> Any:
    """The coach agent for one phone turn: the same SessionAgent /agent/turn uses, on phone_context."""
    from coach.session_agent import SessionAgent

    load_env()  # the keys, from .env.local; never read or printed here
    return SessionAgent(ctx=phone_context(table))


def has_key(name: str) -> bool:
    load_env()
    return bool(os.environ.get(name, "").strip())


def synthesize(text: str) -> bytes:
    """MP3 bytes of ElevenLabs saying `text` (coach/voice.py; raises when it can't)."""
    from coach import voice

    return voice.synthesize(text, timeout_s=VOICE_TIMEOUT_S)


# ---- small pieces ---------------------------------------------------------------------------------

def turn_message(hit_ids: list[str]) -> str:
    """The player's side of the turn: the hits, and nothing the coach could mistake for a measurement."""
    return f"Coach me on these hits: {', '.join(hit_ids)}."


def ghost_path(hit_id: str | None = None) -> str:
    """The web path to open for a coached hit (see the module doc: no page picks a session hit yet)."""
    return GHOST_PATH


def data_label(table: HitTable) -> str:
    """MOCK or MEASURED: the fixture is MOCK, and so is a session whose summary.json says so."""
    if table.mock:
        return "MOCK"
    try:
        summary = json.loads((Path(table.source).parent / "summary.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return "MEASURED"
    mock = isinstance(summary, dict) and str(summary.get("label", "")).upper() == "MOCK"
    return "MOCK" if mock else "MEASURED"


def cue_audio(cue: str) -> tuple[str | None, str | None]:
    """(a data URL of the voice saying exactly this cue, None), or (None, why there is no audio)."""
    if not has_key("ELEVENLABS_API_KEY"):
        return None, "no ELEVENLABS_API_KEY on the Mac, so the cue is a caption only"
    try:
        audio = synthesize(cue)
    except Exception as exc:  # noqa: BLE001 - the voice is optional: the cue still shows as a caption
        log.warning("phone coach: no voice for the cue (%s)", type(exc).__name__)
        return None, "the voice call failed, so the cue is a caption only"
    if not audio:
        return None, "the voice call returned nothing, so the cue is a caption only"
    return "data:audio/mpeg;base64," + base64.b64encode(audio).decode("ascii"), None


def _safe(text: str) -> str:
    """text with any configured key or token cut out of it (none should be there in the first place)."""
    for name in SECRET_ENV:
        value = os.environ.get(name, "").strip()
        if len(value) >= 8 and value in text:
            text = text.replace(value, "[hidden]")
    return text


def _error(status: int, stage: str, reason: str) -> JSONResponse:
    return JSONResponse({"ok": False, "stage_failed": stage, "detail": _safe(reason)}, status_code=status)


def _quantity(x: Any) -> dict[str, Any] | None:
    """A tool's number as the tool gave it: value, unit and label, plus unc and direction when present.
    None for anything that is not one."""
    if not isinstance(x, dict):
        return None
    value, unit, label = x.get("value"), x.get("unit"), x.get("label")
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    if not isinstance(unit, str) or not isinstance(label, str):
        return None
    return {k: x[k] for k in QUANTITY_KEYS if k in x}


def _shown_text(events: list[dict[str, Any]]) -> str:
    """The reply the web page would show: the checked sentences, with the retracted ones taken back."""
    shown: list[dict[str, Any]] = []
    for e in events:
        if e.get("type") == "text":
            shown.append(e)
        elif e.get("type") == "retract":
            shown = [] if e.get("scope") == "turn" else [s for s in shown if s.get("msg") != e.get("msg")]
    return "".join(str(e.get("text", "")) for e in shown).strip()


def _logged_prediction(events: list[dict[str, Any]], done: dict[str, Any]) -> dict[str, Any] | None:
    """The result of this turn's log_prediction call, when the turn logged one."""
    ids = {str(i) for i in done.get("prediction_ids") or []}
    for e in reversed(events):
        result = e.get("result")
        if (e.get("type") == "tool_result" and e.get("name") == "log_prediction" and isinstance(result, dict)
                and result.get("logged") is True and str(result.get("prediction_id")) in ids):
            return result
    return None


def _fix(result: dict[str, Any], caption: str | None) -> dict[str, Any] | None:
    fix_id = result.get("fix")
    if not isinstance(fix_id, str) or not fix_id:
        return None
    return {"id": fix_id, "name": fix_id.replace("_", " "), "size": _quantity(result.get("size")),
            "caption": caption}


def _prediction(result: dict[str, Any]) -> dict[str, Any]:
    gain = result.get("predicted_gain") if isinstance(result.get("predicted_gain"), dict) else {}
    retest = result.get("retest_range") if isinstance(result.get("retest_range"), dict) else {}
    used = gain.get("hits_used")
    return {
        "label": "PREDICTED",
        "prediction_id": result.get("prediction_id"),
        "basis": result.get("basis") if isinstance(result.get("basis"), str) else None,
        "gain": {k: _quantity(gain.get(k)) for k in ("middle", "low", "high")},
        "hits_used": used if isinstance(used, int) and not isinstance(used, bool) else None,
        "retest_range": {k: _quantity(retest.get(k)) for k in ("low", "high")},
        "miss_before": _quantity(result.get("miss_before")),
        "miss_after": _quantity(result.get("miss_after")),
        "detectable": _quantity(result.get("detectable")),
    }


def start_failure(exc: BaseException) -> tuple[int, str, str]:
    """(status, stage, plain reason) for a turn that could not start, or broke off. A reason written for a
    person is passed on: the hit table's, or the height-slope lock's (coach/height_lock.py). Any other error is
    named by its type only, so nothing an unexpected error carries reaches the phone."""
    if isinstance(exc, BlindTrialError) or (isinstance(exc, HitTableError) and str(exc) == TRIAL_REASON):
        return 409, "trial", TRIAL_REASON
    if isinstance(exc, HitTableError):
        return 502, "hits", f"the hit table can't be used: {exc}"
    if isinstance(exc, HeightLockError):
        return 502, "coach", f"the height-slope lock can't be used: {exc}"
    return 502, "coach", f"the coach could not run: {type(exc).__name__}"


def turn_failure(events: list[dict[str, Any]]) -> tuple[int, str, str] | None:
    """(status, stage, plain reason) when the turn gave the player nothing to act on, else None."""
    done = next((e for e in reversed(events) if e.get("type") == "done"), None)
    for e in events:
        if e.get("type") != "error":
            continue
        kind = e.get("kind")
        if kind in ("hit_table", "blind_trial"):
            return 409, "trial", TRIAL_REASON
        if kind == "checks_failed":
            return 502, "coach", ("the coach's reply failed the number check twice, so nothing is shown: "
                                  "try again")
        if kind == "api":
            return 502, "coach", str(e.get("message") or "the Claude API call failed")
        if done is None or not done.get("ok"):
            return 502, "coach", str(e.get("message") or "the coach's turn failed")
    if done is None:
        return 502, "coach", "the coach stopped before the turn finished: try again"
    if not done.get("ok"):
        return 502, "coach", "the coach's turn did not finish cleanly: try again"
    return None


def turn_reply(events: list[dict[str, Any]]) -> dict[str, Any]:
    """What a finished, clean turn gives the phone: the cue, the fix and its PREDICTED numbers. Every number
    is copied from this turn's log_prediction result; none is worked out here."""
    done = next(e for e in reversed(events) if e.get("type") == "done")
    cue = done.get("cue") if isinstance(done.get("cue"), str) and done["cue"].strip() else None
    display = next((e.get("display") for e in reversed(events)
                    if e.get("type") == "show" and isinstance(e.get("display"), dict)), None) or {}
    caption = display.get("caption") if isinstance(display.get("caption"), str) else None
    logged = _logged_prediction(events, done)
    fix = None if logged is None else _fix(logged, caption)
    declined = done.get("declined") is True
    if fix is not None and cue:
        message = "The coach named one fix and logged its prediction before the next swing."
    elif fix is not None:
        message = "The coach logged a prediction for one fix but gave no cue."
    elif declined:
        message = "The coach named no fix: it found no change it can back on these hits."
    else:
        message = "The coach named no fix this turn."
    return {
        "cue": cue,
        "fix": fix,
        "prediction": None if fix is None else _prediction(logged),
        "declined": declined,
        "message": message,
        "text": _shown_text(events),
        "shown_hit_id": display.get("hit_id") if isinstance(display.get("hit_id"), str) else None,
    }


# ---- the request ------------------------------------------------------------------------------------

async def _read_request(request: Request) -> CoachRequest:
    declared = request.headers.get("content-length")
    if declared is not None and (not declared.isdigit() or int(declared) > MAX_BODY_BYTES):
        raise Refused(413, "request", "the request is too big")
    body = bytearray()
    try:
        async for chunk in request.stream():
            body += chunk
            if len(body) > MAX_BODY_BYTES:
                raise Refused(413, "request", "the request is too big")
    except ClientDisconnect:
        raise Refused(400, "request", "the phone hung up before the request arrived") from None
    try:
        data = json.loads(bytes(body))
    except ValueError:
        raise Refused(400, "request", "the request is not JSON") from None
    try:
        return CoachRequest.model_validate(data)
    except ValidationError as exc:
        problems = "; ".join(f"{'.'.join(str(p) for p in e['loc']) or 'request'}: {e['msg']}"
                             for e in exc.errors(include_input=False, include_url=False)[:3])
        raise Refused(422, "request", f"the request is not what /remote/coach takes ({problems})") from None


def pick_hits(ask: CoachRequest) -> tuple[HitTable, list[str], str | None]:
    """The table and the hits to coach, and a note for the player. Refused for a trial, before any table
    is read, and for a blind table, before any agent is made."""
    if ask.rehearsal:
        table = load_mock()
        if is_blind_table(table):
            raise Refused(409, "trial", "the Mac is set for blind trials (GHOST_BLIND), so there is no rehearsal")
        block = [str(r["hit_id"]) for r in table.rows if str(r.get("block")) == REHEARSAL_BLOCK]
        ids = (block or table.ids()[-8:])[-MAX_HITS_PER_CALL:]
        return table, ids, "MOCK rehearsal: made-up hits, not your swing."
    if ask.session is None or ask.hit_ids is None:
        raise Refused(422, "request", "send the session and its hit_ids, as the upload's reply gave them")
    if not SESSION_RE.match(ask.session):
        raise Refused(422, "request", "a session is named by its folder, such as 2026-12-05-data1")
    try:
        role = parse(ask.session).role
    except SessionNameError as exc:
        raise Refused(422, "request", str(exc)) from None
    if role == "trial" or "trial" in ask.session.lower():
        raise Refused(409, "trial", TRIAL_REASON)
    wanted = list(dict.fromkeys(ask.hit_ids))
    if not all(HIT_ID_RE.match(h) for h in wanted):
        raise Refused(422, "request", "hit ids are letters, digits, _ and -")
    try:
        table = load_hits(ask.session)
    except HitTableError as exc:
        raise Refused(404, "hits", f"the hit table can't be read: {exc}") from None
    if is_blind_table(table):
        raise Refused(409, "trial", TRIAL_REASON)
    known = set(table.ids())
    unknown = [h for h in wanted if h not in known]
    if unknown:
        more = "" if len(unknown) == 1 else f" and {len(unknown) - 1} more"
        raise Refused(422, "hits", f"{unknown[0]}{more} not in session {ask.session}'s hit table: send the clip "
                                   "again, or measure the session")
    note = None
    if len(wanted) > MAX_HITS_PER_CALL:
        note = (f"The coach looked at the last {MAX_HITS_PER_CALL} of this clip's {len(wanted)} hits, the most "
                "one look takes.")
        wanted = wanted[-MAX_HITS_PER_CALL:]
    return table, wanted, note


# ---- the turn ---------------------------------------------------------------------------------------

@dataclass
class _Job:
    table: HitTable
    hit_ids: list[str]
    cancel: threading.Event = field(default_factory=threading.Event)
    done: threading.Event = field(default_factory=threading.Event)
    events: list[dict[str, Any]] = field(default_factory=list)
    run_id: str | None = None
    error: BaseException | None = None


def _work(job: _Job) -> None:
    """One coach turn in its own thread, so the route can answer at the time limit or stop when the phone
    hangs up. A turn cut short is closed at its next step, which makes the agent roll it back."""
    try:
        agent = new_agent(job.table)
        job.run_id = getattr(agent, "run_id", None)
        turn = agent.run_turn(turn_message(job.hit_ids))
        try:
            for event in turn:
                job.events.append(event)
                if job.cancel.is_set():
                    break
        finally:
            close = getattr(turn, "close", None)
            if close is not None:
                close()
    except Exception as exc:  # noqa: BLE001 - the phone gets a plain JSON error, never a stack trace
        job.error = exc
    finally:
        _TURN_LOCK.release()
        job.done.set()


async def _wait(request: Request, job: _Job, deadline: float) -> str:
    """"done", or "timeout" / "gone" (the phone hung up) after telling the turn to stop."""
    while not job.done.is_set():
        if time.monotonic() >= deadline:
            job.cancel.set()
            return "timeout"
        if await request.is_disconnected():
            job.cancel.set()
            return "gone"
        await asyncio.sleep(POLL_S)
    return "done"


@router.post("/remote/coach")
async def remote_coach(request: Request, x_ghost_token: str | None = Header(None)) -> JSONResponse:
    started = time.monotonic()
    bad_token = token_refusal(x_ghost_token)
    if bad_token is not None:
        return _error(bad_token.status, "token", bad_token.reason)
    try:
        ask = await _read_request(request)
        table, hit_ids, note = await run_in_threadpool(pick_hits, ask)
    except Refused as exc:
        return _error(exc.status, exc.stage, exc.reason)
    except Exception as exc:  # noqa: BLE001 - a table that can't be read is the phone's to hear about
        log.warning("phone coach: the hits could not be picked (%s)", type(exc).__name__)
        return _error(502, "hits", f"the hit table could not be used: {type(exc).__name__}")
    if not _TURN_LOCK.acquire(blocking=False):
        return _error(429, "busy", "the coach is still on the last turn: give it a moment, then try again")
    job = _Job(table=table, hit_ids=hit_ids)
    try:
        threading.Thread(target=_work, args=(job,), name="remote-coach", daemon=True).start()
    except Exception as exc:  # noqa: BLE001 - no thread, no turn: free the lock the thread would have freed
        _TURN_LOCK.release()
        return _error(502, "coach", f"the coach could not start: {type(exc).__name__}")
    outcome = await _wait(request, job, started + turn_timeout_s())
    if outcome == "timeout":
        log.warning("phone coach: the turn passed the time limit")
        return _error(504, "timeout", f"the coach took longer than {turn_timeout_s():.0f} s, so the turn was "
                                      "stopped: try again")
    if outcome == "gone":
        return _error(408, "cancelled", "the phone hung up, so the turn was stopped")
    if job.error is not None:
        log.warning("phone coach: the turn failed (%s)", type(job.error).__name__)
        return _error(*start_failure(job.error))
    failure = turn_failure(job.events)
    if failure is not None:
        return _error(*failure)
    try:
        body = turn_reply(job.events)
        label = data_label(table)
        basis = fix_finder_basis(table, blind=False)
    except Exception as exc:  # noqa: BLE001
        log.warning("phone coach: the reply could not be built (%s)", type(exc).__name__)
        return _error(502, "coach", f"the coach's turn could not be read: {type(exc).__name__}")
    audio_url: str | None = None
    audio_note: str | None = None
    if body["cue"] is None:
        audio_note = "no cue, so nothing to say"
    elif not ask.voice:
        audio_note = "the phone did not ask for the voice"
    else:
        audio_url, audio_note = await run_in_threadpool(cue_audio, body["cue"])
    reply = {
        "ok": True, "session": table.session, "label": label, "basis": basis, "hit_ids": hit_ids,
        **body,
        "audio_note": audio_note,
        "ghost_path": ghost_path(body["shown_hit_id"]), "ghost_note": GHOST_NOTE,
        "run_id": job.run_id, "rehearsal": ask.rehearsal, "note": note,
    }
    reply = json.loads(_safe(json.dumps(reply, ensure_ascii=False, default=str)))  # no key, whatever was said
    reply["audioUrl"] = audio_url
    reply["seconds"] = round(time.monotonic() - started, 1)
    return JSONResponse(reply)


__all__ = ["router"]
