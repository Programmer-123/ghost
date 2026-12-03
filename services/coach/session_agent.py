"""The Claude coach agent: Claude runs the coaching session by calling the nine tools. Claim C5.

Code measures, Claude decides and explains. The loop is the Anthropic SDK's tool runner on
the Messages API, streamed, hosted inside the local FastAPI service because the tools read
local files. One turn = one message from the player (or the trial script) and everything
Claude does until it stops calling tools.

What reaches the screen, and when (run_turn yields these events):

    session      once, first: which hit table, MOCK or not
    turn         the turn starts
    tool_call    Claude has started a tool call (name only, as it streams)
    tool_result  the tool ran: its input and its JSON result (or tool_error)
    show         the show tool put the ghost / wall panel / caption on screen
    sheet        get_contact_sheet made a contact sheet (the player above the reference); its PNG is at
                 GET /agent/reference/sheets/<sheet_id>
    difference   check_difference measured a difference Claude saw: SUPPORTED, NOT SUPPORTED or CANNOT MEASURE
    text         one sentence of Claude's reply that passed the number checker
    retract      take back this turn's text (a retry is coming)
    cue          the spoken cue, after every check has passed
    error        something the player must see: failed checks, API trouble
    done         the turn is over: seconds, tokens, tool calls, declined or not

The number checker (coach/numbers.py) sits between Claude and the screen. Every sentence is
checked against the numbers this turn's tools returned, by size, unit and direction word,
before it is shown, so an unchecked sentence never appears. After the first sentence that
fails, nothing more from that pass is shown; at the end of the turn Claude is asked once to
write its reply again with the offending numbers named. If the second reply fails too, the
player sees an error instead of a reply. The cue line ("Cue: ...") is held back until the end
and must be at most 12 words with no numbers, and it is only allowed when a prediction was
logged in the same turn.

Every turn is recorded to public/agent-runs/<run_id>.json (no keys, no names) so the web
page can replay it, labelled RECORDED.

The reference tools (coach/reference_tools.py: the reference player's template, the contact sheet and
check_difference, and PRO SHAPE's tools when its template is on file) are added when they are on; that
module decides, and it is imported only then. Each find_smallest_fix candidate then carries
toward_reference, shown only: it never changes which fix is picked.

Each turn first reads the hit table again, so hits measured since the last turn (the retest
balls) appear. In a blind trial (coach/tools.py) a message that holds a condition word is
refused before Claude sees it, the trial named in a message (T05) becomes the conversation's
one trial, and a tool that fails for an unexpected reason returns no error text to Claude. A
trial turn whose reply was shown after a fix search, with no prediction logged, writes a
"decline" line to the trial log, so the decline counts in C1 (coach/trial_score.py).
"""

from __future__ import annotations

import json
import os
import re
import time
import uuid
from collections.abc import Callable, Iterator
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import anthropic
from anthropic import beta_tool
from anthropic.lib.tools import ToolError

from coach import trial_log, vision_check
from coach.analysis import quotable
from coach.hits import REPO_ROOT, HitTableError
from coach.numbers import CUE_PREFIX, AllowedNumbers, cue_problems
from coach.rules_fix import RULES_BASIS
from coach.tools import CONDITION_WORDS, CoachTools, ToolContext, ToolInputError, source_label
from model.agent import fix_finder_basis

MODEL = "claude-opus-5-5"
EFFORT = "high"  # several tool calls and one judgement per turn; high keeps it careful
MAX_TOKENS = 16000
MAX_ITERATIONS = 16  # assistant replies per pass, a safety stop for a looping turn
BETAS = ["server-side-fallback-2026-07-01"]  # the refusal fallback settings cue.py uses
FALLBACKS = "default"
MAX_JSON_RESTARTS = 2  # a tool call whose streamed input is not valid JSON: start that reply again
RUNS_DIR = REPO_ROOT / "public" / "agent-runs"

SYSTEM_PROMPT = """\
You coach one squash player through a practice session of forehand straight drives. You are an \
experimenter, not a commentator. The code is your instrument: it measures every hit (ball speed \
from the racket and wall sounds, where the ball struck the front wall, the swing at contact from \
video and the watch) and it predicts what a single change would do. You decide what to test and \
you explain it in plain words.

Each coaching turn, work like this:
1. Look at the measurements for the hits in question (get_history, get_swing). get_session says \
which measurements to trust today; check it once per session.
2. Form one hypothesis about what is costing the player accuracy.
3. Ask the code for the smallest fix (find_smallest_fix on those hits) and check the fix you pick \
with simulate on one of the hits. When a change has change_from_usual, these hits moved away from \
the player's usual swing in that column: that is what changed, so say so.
4. Write the prediction down with log_prediction before the player swings again. It is locked \
once written, and it is what the next swings will test.
5. Put the ghost and the wall panel on screen with show, with a short caption.
6. End your reply with the spoken cue on its own last line, written "Cue: " and then the cue. The \
cue is one sentence of plain words, at most twelve words, with no numbers. The player hears it \
between swings.

If find_smallest_fix recommends nothing, no change is backed: none has a predicted gain whose low \
end beats what the retest balls can tell from noise, on a swing near ones the player has played. \
Then say plainly that you have no fix you can back, log nothing, and give no cue. Declining when \
the measurements do not support a fix is a correct answer, not a failure. When you do predict, \
quote the retest range: it is what the next balls will be scored against.

When the player has hit the retest balls, score the logged prediction with compare_retest (the code \
picks the retest balls itself) and say whether it held. Use remember for at most one short line worth \
keeping for next session.

Numbers: you may only state a number that a tool returned in this turn. Quote it as the tool \
gave it, or rounded, in the tool's unit. When a number has a "direction" ("closer", "further away", \
"behind", "more", "less" and so on), say it that way round. Never work a number out yourself: no \
differences, sums, averages, unit conversions or percentages of your own. If you need one, call the \
tool that gives it. Write counts in words ("three of the eight hits"). A checker compares every \
number in your reply with this turn's tool results, by size, unit and direction, and a reply that \
fails is not shown to the player.

Labels: MEASURED numbers come from the measuring code and PREDICTED ones from the model; ASSUMED \
ones are standards or assumptions. If a result says "mock": true, the hits are made up for \
testing: say so once. The fix finder today is "RULES, not learned": its gains come from simple \
aim and height physics, so present them as predictions with their range, never as promises.

Keep the reply short: a few sentences on what you saw, what you are testing and what you \
expect, then the cue.\
"""

# Added to the system prompt only when run_analysis is offered (coach/analysis.py).
ANALYSIS_PROMPT = """

Your own statistics: when a question needs a number no other tool gives (a correlation, a shuffle \
test, a comparison across blocks), write a short script and run it with run_analysis. Put every number \
you will quote in result, keyed with its unit. Numbers from a run carry its hash; never work out a new \
number from them yourself, run the code again instead.\
"""

# Added to the system prompt only when the agreement rule is on (coach/own_swing.py).
OWN_SWING_PROMPT = """

The player's own swings: each fix from find_smallest_fix carries similar_swings, what the player's own \
training drives nearest to that change MEASURED. A fix is backed only when those swings and the model \
agree on the direction. When you mention them, say they are the player's own swings and keep their \
label; never mix their numbers with the PREDICTED ones. When show returns a ghost whose source is \
REAL-SWING AVERAGE, the ghost is built from swings the player really played; GEOMETRIC EDIT means it \
is the clip's own skeleton with one joint moved.\
"""

# Added to the system prompt only when the tracking check is offered (the session has overlays).
VISION_PROMPT = """

Tracking check: before you rely on a hit's numbers (the hits you give find_smallest_fix, simulate \
or log_prediction), look at its tracking with check_tracking and answer with record_tracking_check. \
You may check several hits at once. Look only: never read a number off the picture. If a check says \
the hit is left out of this turn, don't use it. If check_tracking says there is no picture for a hit, \
rely on its quality flags instead.\
"""

Event = dict[str, Any]

_SENTENCE_END = re.compile(r"[.!?][\"”')\]*_]*\s+")
_CUE_LINE = re.compile(r"^\s*(?:[-*•>]\s+)?(?:\*\*|__)?\s*cue\s*(?:\*\*|__)?\s*:", re.IGNORECASE)
_PARTIAL_PREFIX = re.compile(r"^\s*(?:[-*•>]\s+)?(?:\*\*|__)?\s*")
_REDACT = (
    (re.compile(r"sk-ant-[A-Za-z0-9_\-]+"), "[key removed]"),
    (re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+"), "[email removed]"),
)


# ---- the gate between Claude's text and the screen -----------------------------------


def _could_become_cue(line: str) -> bool:
    rest = _PARTIAL_PREFIX.sub("", line).lower()
    return len(rest) < 4 and "cue:".startswith(rest)


def _cue_text(line: str) -> str:
    text = re.sub(r"^\s*(?:[-*•>]\s+)?", "", line)
    return CUE_PREFIX.sub("", text).strip().strip("*_").strip().strip('"“”').strip()


class TextGate:
    """Lets Claude's text through one checked sentence at a time and holds back the cue line."""

    def __init__(self, allowed: AllowedNumbers) -> None:
        self.allowed = allowed
        self.buf = ""
        self.failed = False  # after the first unsourced number, nothing more from this pass is shown
        self.unsourced: list[str] = []
        self.cues: list[str] = []
        self.shown: list[str] = []

    def feed(self, delta: str) -> list[str]:
        self.buf += delta
        return self._drain(final=False)

    def end_block(self) -> list[str]:
        """The text block ended: whatever is left is a whole sentence or line."""
        out = self._drain(final=True)
        if self.shown and not self.failed and not self.shown[-1].endswith("\n"):
            self.shown.append("\n")
            out.append("\n")
        return out

    def _check(self, piece: str) -> list[str]:
        if not piece.strip():
            if self.failed or not self.shown:
                return []
            self.shown.append(piece)
            return [piece]
        bad = self.allowed.unsourced(piece)
        if bad:
            self.unsourced.extend(bad)
            self.failed = True
        if self.failed:
            return []
        self.shown.append(piece)
        return [piece]

    def _drain(self, final: bool) -> list[str]:
        out: list[str] = []
        while self.buf:
            nl = self.buf.find("\n")
            line = self.buf if nl < 0 else self.buf[:nl]
            line_done = nl >= 0
            if _CUE_LINE.match(line) or (not line_done and not final and _could_become_cue(line)):
                if not (line_done or final):
                    break  # wait for the rest of the cue line
                if _CUE_LINE.match(line):
                    self.cues.append(_cue_text(line))
                    self.buf = self.buf[nl + 1:] if line_done else ""
                    continue
            m = _SENTENCE_END.search(line)
            if m:
                piece, self.buf = self.buf[: m.end()], self.buf[m.end():]
            elif line_done:
                piece, self.buf = self.buf[: nl + 1], self.buf[nl + 1:]
            elif final:
                piece, self.buf = self.buf, ""
            else:
                break
            out.extend(self._check(piece))
        return out

    @property
    def cue(self) -> str | None:
        return self.cues[-1] if self.cues else None


# ---- the tools as Claude sees them -----------------------------------------------------


def build_tools(impl: CoachTools, reference: Any = None) -> list[Any]:
    """The nine tools, wrapped for the SDK's tool runner. Each returns its result as JSON text.

    A result's numbers join this turn's allowed numbers as soon as the tool returns, so a
    later caption, hypothesis or reply may quote them. Bad input comes back to Claude as a
    tool error it can correct. With reference (coach/reference_tools.ReferenceTools), the
    reference tools are added and find_smallest_fix's candidates carry toward_reference.
    """
    allowed = impl.ctx.allowed

    def run(call: Callable[[], dict[str, Any]], tag_runs: bool = False) -> str:
        try:
            result = call()
        except ToolInputError as exc:
            raise ToolError(str(exc)) from None
        except Exception as exc:
            if not impl.ctx.blind:
                raise
            # A blind trial hands Claude no unexpected error text: it could hold anything.
            raise ToolError(f"the tool failed ({type(exc).__name__}). Tell the player the trial needs "
                            "checking.") from None
        # A run_analysis result's numbers carry the run's hash, so a quote can show which script made it. The run's
        # own time is left out: it is not a measurement (analysis.quotable).
        if tag_runs and result.get("hash"):
            allowed.add_result(quotable(result), source=f"run {result['hash']}")
        else:
            allowed.add_result(result)
        return json.dumps(result, ensure_ascii=False)

    @beta_tool(eager_input_streaming=True)
    def get_session() -> str:
        """Who is playing, where, and which measurements to trust today.

        Returns hand, stroke, court lines, the phone spot, the hitting spot and the target on the front
        wall, the blocks of hits so far with their first and last hit ids, and how many contact times,
        wall times and wall points were found automatically, by hand or not at all, with the median
        speed and watch-sync uncertainty.
        """
        return run(impl.get_session)

    @beta_tool(eager_input_streaming=True)
    def get_swing(hit_id: str) -> str:
        """One hit's measured row, every number with a unit and a label.

        Timing; the ball (launch speed with its uncertainty, speed at the wall, where it struck the
        front wall, miss distance from the target, launch angles); the body at contact (elbow, shoulder
        turn held at contact, stance, hand position, hand speed, contact height); the watch at contact;
        quality flags; and a list of what could not be measured.

        Args:
            hit_id: A hit id from get_session or get_history, for example mock-2026-12-05-009.
        """
        return run(lambda: impl.get_swing(hit_id))

    @beta_tool(eager_input_streaming=True)
    def get_history(n: int = 8) -> str:
        """The player's last n hits, simple trends over them, and their notebook.

        Each hit has its id, block, speed, wall point, miss, shoulder turn and launch direction. Trends
        give the mean, the spread and the first half against the second half. The notebook holds the
        lines saved with remember in earlier sessions. In a trial session only that trial's hits are
        shown and the notebook is off.

        Args:
            n: How many of the most recent hits to return, 1 to 200.
        """
        return run(lambda: impl.get_history(n))

    @beta_tool(eager_input_streaming=True)
    def find_smallest_fix(hit_ids: list[str]) -> str:
        """Single changes to the swing, the backed ones first.

        Each change stays inside the player's own range (10th to 90th percentile of what they did on the
        training days). The gain is how many cm closer to the target the ball lands, with a low and a high
        end. A change is backed when the low end beats what the retest balls can tell from noise
        (retest.detectable) and the changed swing is near ones the player has played (near_swings).
        Among backed changes, one that moves a column back to the player's usual swing
        (change_from_usual) comes first. Returns the recommended change (the first backed one) with its
        retest range, or a decline when none is backed, and the fault rules it could not check, with the
        reason. Its basis says which fix finder answered: "RULES, not learned", or the model learned from the
        player's own drives once it beats predict-the-average on held-out data.

        Args:
            hit_ids: The hits to fix, usually the last block (up to 30 hit ids).
        """
        if reference is not None:  # toward_reference beside each candidate, added after the pick is made
            return run(lambda: reference.annotate_fixes(impl.find_smallest_fix(hit_ids)))
        return run(lambda: impl.find_smallest_fix(hit_ids))

    @beta_tool(eager_input_streaming=True)
    def simulate(hit_id: str, change: str, size: float) -> str:
        """The PREDICTED ball for one change on one hit.

        Returns the changed column before and after (and whether the after value is inside the player's
        own range), the wall point and the miss now and after, and the gain in cm with its low and high
        ends.

        Args:
            hit_id: The hit to change.
            change: The fix: turn_shoulders_more, turn_shoulders_less, bend_elbow, straighten_elbow,
                close_stance, contact_forward (meet the ball further in front), contact_back (let it come
                further back), close_face (face tilted down), open_face (face tilted up) or firm_wrist.
            size: How big a change, in the column's unit, above zero: metres for contact_forward and
                contact_back, degrees for the others.
        """
        return run(lambda: impl.simulate(hit_id, change, size))

    @beta_tool(eager_input_streaming=True)
    def show(view: Literal["ghost", "wall", "both"], hit_id: str, caption: str, fix: str | None = None,
             size: float | None = None) -> str:
        """Put the ghost and/or the front-wall panel on screen for one hit, with a caption.

        With fix and size, the ghost makes that change and the wall panel adds the PREDICTED landing
        point next to the measured ones and the target.

        Args:
            view: "ghost" for the 3D ghost, "wall" for the front-wall panel, "both" for both.
            hit_id: The hit to show.
            caption: One short line, at most 160 characters. Any number in it must come from a tool
                result in this turn.
            fix: Optional fix to show, as in simulate.
            size: The fix's size, required with fix.
        """
        if reference is not None:  # the reference's measured wall points beside the player's
            return run(lambda: reference.annotate_show(impl.show(view, hit_id, caption, fix, size)))
        return run(lambda: impl.show(view, hit_id, caption, fix, size))

    @beta_tool(eager_input_streaming=True)
    def log_prediction(hit_ids: list[str], fix: str, size: float, hypothesis: str) -> str:
        """Write the prediction down before the retest, so it cannot be changed later.

        The code recomputes the PREDICTED gain for these hits itself and appends it to the trial log
        with a time stamp and a hash chained to the line before, with the retest range it will be scored
        against. One prediction per turn, and only for a backed change (as in find_smallest_fix). Returns
        the prediction_id that compare_retest needs.

        Args:
            hit_ids: The hits the prediction is about (the ones given to find_smallest_fix).
            fix: The fix, as in simulate.
            size: Its size, as in simulate.
            hypothesis: One line, at most 200 characters: what you expect and why. Any number in it
                must come from a tool result in this turn.
        """
        return run(lambda: impl.log_prediction(hit_ids, fix, size, hypothesis))

    @beta_tool(eager_input_streaming=True)
    def compare_retest(prediction_id: str, hit_ids: list[str] | None = None) -> str:
        """Score a logged prediction against the retest hits, which the code picks itself.

        The retest is the next drives with a measured wall point after the prediction (the ones played
        after it was logged); any other set is refused. Returns the MEASURED gain with an 80% range, the
        miss before and after, how much of the asked-for change the player actually made, whether the
        predicted direction was right and whether the result fell inside the predicted range. The score
        is added to the trial log.

        Args:
            prediction_id: The id log_prediction returned.
            hit_ids: Leave it out. If given, it must be exactly the hits the code picks.
        """
        return run(lambda: impl.compare_retest(prediction_id, hit_ids))

    def run_with_picture(hit_id: str) -> list[dict[str, Any]]:
        """check_tracking: the JSON result as text, then the picture as an image block."""
        text = run(lambda: impl.check_tracking(hit_id))
        data = impl.ctx.vision_images.pop(str(json.loads(text).get("hit_id", hit_id)), None)
        blocks: list[dict[str, Any]] = [{"type": "text", "text": text}]
        if data is not None:
            blocks.append(vision_check.image_block(data))
        return blocks

    @beta_tool(eager_input_streaming=True)
    def check_tracking(hit_id: str) -> Any:
        """Look at one hit's automatic tracking: a picture of the contact frame and the wall frame side by side.

        Drawn on it: the tracked skeleton (orange), the racket line (white), the ball mark (yellow circle) and
        where the code put the ball on the front wall (magenta cross). Look only, never measure from it. Then
        answer with record_tracking_check.

        Args:
            hit_id: The hit to look at.
        """
        return run_with_picture(hit_id)

    @beta_tool(eager_input_streaming=True)
    def record_tracking_check(hit_id: str, skeleton_on_body: bool, hitting_arm_tracked: bool,
                              ball_mark_on_ball: bool) -> str:
        """Your three yes-or-no answers about a hit's tracking picture (from check_tracking).

        A "no" (false) to any of them marks the hit unclean: once the check has been scored and shown to catch
        bad tracking, the hit is left out of this turn; until then it stays in and the result says so. Answer
        false when you can't tell.

        Args:
            hit_id: The hit you looked at with check_tracking.
            skeleton_on_body: Is the orange skeleton on the player's body in both frames?
            hitting_arm_tracked: Are the hitting shoulder, elbow, wrist and the racket line on the real arm and
                racket in the contact frame?
            ball_mark_on_ball: Is the yellow ball mark on the ball in both frames, with the magenta cross where
                the ball meets the front wall?
        """
        return run(lambda: impl.record_tracking_check(hit_id, skeleton_on_body, hitting_arm_tracked,
                                                      ball_mark_on_ball))

    @beta_tool(eager_input_streaming=True)
    def run_analysis(code: str, purpose: str, include_held_out: bool = False) -> str:
        """Run your own Python statistics on the player's hits and get back what it computed, with its hash.

        The hits are a pandas DataFrame named `hits` (the hit table columns: block, session, the ball columns
        such as speed_launch_mps, wall_y_m, wall_x_m, miss_m, the body and watch columns at contact, clean).
        np, pd, scipy and sklearn are available. The code must set `result` to a dict of numbers, strings,
        lists and dicts; name each number's key with its unit (wall_y_m, speed_mps, share_pct, n_hits). It
        runs in a fresh process with a 60 second limit, no network and no file writes. Returns result, stdout
        and the SHA-256 of the code; every number you quote from it carries that hash. The held-out day is
        left out unless include_held_out is true, which is refused until its test has been run.

        Args:
            code: The Python to run. Use clean rows (hits[hits.clean]) unless the question is about the others.
            purpose: One line: what question this answers.
            include_held_out: Put the held-out day's rows in (refused until its test has been run).
        """
        return run(lambda: impl.run_analysis(code, purpose, include_held_out), tag_runs=True)

    @beta_tool(eager_input_streaming=True)
    def remember(note: str) -> str:
        """Save one line to the player's notebook for next session. Off in a trial session.

        Args:
            note: The line to keep, at most 200 characters. Any number in it must come from a tool
                result in this turn.
        """
        return run(lambda: impl.remember(note))

    tools = [get_session, get_swing, get_history, find_smallest_fix, simulate, show, log_prediction,
             compare_retest, remember]
    if impl.ctx.vision:  # only when the session has tracking overlays (coach/vision_check.py)
        tools += [check_tracking, record_tracking_check]
    if impl.ctx.analysis:  # only when analysis is on, never in a blind trial (coach/analysis.py)
        tools += [run_analysis]
    if reference is not None:  # the reference player and PRO SHAPE (coach/reference_tools.py)
        from coach.reference_tools import build_reference_tools

        tools += build_reference_tools(reference, run)
    return tools


def reference_tools(ctx: ToolContext, impl: CoachTools, asked: bool = False) -> Any:
    """The reference tools for this session when they are on, else None (coach/reference_tools.py decides;
    asked: a mode that needs them asked). Imported here, only when called: no module on the right-hand
    measuring path imports the reference package (reference/tests/test_mirror.py)."""
    from coach.reference_tools import reference_tools_for

    return reference_tools_for(ctx, impl, asked=asked)


RULES_SENTENCE = ('The fix finder today is "RULES, not learned": its gains come from simple aim and height physics, '
                  'so present them as predictions with their range, never as promises.')
LEARNED_SENTENCE = ("The fix finder today is the model learned from the player's own drives ({basis}): its gains are "
                    "predictions with a range, never promises.")


def finder_basis(ctx: ToolContext) -> str:
    """The fix finder's mark, decided at run time from the stored model's held-out result (model/agent.py)."""
    return fix_finder_basis(ctx.table, blind=bool(ctx.blind))


def system_prompt(ctx: ToolContext) -> str:
    """The system prompt for this session: each add-on's paragraph only when it is on."""
    base = SYSTEM_PROMPT
    basis = finder_basis(ctx)
    if basis != RULES_BASIS:
        base = base.replace(RULES_SENTENCE, LEARNED_SENTENCE.format(basis=basis))
    return (base + (VISION_PROMPT if ctx.vision else "") + (ANALYSIS_PROMPT if ctx.analysis else "")
            + (OWN_SWING_PROMPT if ctx.own_swing else ""))


# ---- the session -----------------------------------------------------------------------


def _redact(x: Any) -> Any:
    if isinstance(x, str):
        for pattern, repl in _REDACT:
            x = pattern.sub(repl, x)
        return x
    if isinstance(x, dict):
        return {k: _redact(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_redact(v) for v in x]
    return x


def _usage_add(total: dict[str, int], usage: Any) -> None:
    for key in ("input_tokens", "output_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"):
        v = getattr(usage, key, None) if usage is not None else None
        if isinstance(v, int):
            total[key] = total.get(key, 0) + v


def _content_json(content: Any) -> Any:
    """A tool result's content back as JSON when it is JSON, else as text."""
    if isinstance(content, list):
        content = "".join(b.get("text", "") for b in content if isinstance(b, dict))
    if isinstance(content, str):
        try:
            return json.loads(content)
        except json.JSONDecodeError:
            return content
    return content


def sheet_event(sheet: dict[str, Any]) -> Event:
    """The "sheet" event for a get_contact_sheet result: where the page fetches the picture, and what is on it."""
    sid = str(sheet["sheet_id"])
    return {"type": "sheet", "sheet_id": sid, "url": f"/agent/reference/sheets/{sid}", "label": sheet.get("label"),
            "you": sheet.get("you"), "reference": sheet.get("reference"), "phases": sheet.get("phases")}


class AgentError(RuntimeError):
    """The turn cannot go on (no key, API trouble, a refusal)."""


class SessionAgent:
    """One coaching session: the conversation, the tools' shared state, and the recording."""

    MODE = "coach"  # what kind of run the recording is (coach/watch_both.py records "watch_both")

    def __init__(self, ctx: ToolContext | None = None, client: Any = None, record: bool = True,
                 runs_dir: Path = RUNS_DIR, clock: Callable[[], float] = time.monotonic,
                 reference: Any = "auto") -> None:
        self.ctx = ctx if ctx is not None else ToolContext.from_files()
        self.impl = CoachTools(self.ctx)
        # The reference tools: "auto" asks coach/reference_tools.py whether they are on; None turns them off.
        self.reference = self._make_reference() if reference == "auto" else reference
        self.tools = self._build_tools()
        self.messages: list[dict[str, Any]] = []
        self.client = client
        # True when this agent builds its own client, so every turn goes to the real API. An
        # injected client (the tests' stub) is marked in the recording, and the C5 score skips it.
        self.live_api = client is None
        self.record = record
        self.runs_dir = runs_dir
        self.clock = clock
        now = datetime.now(timezone.utc)
        self.run_id = f"{now:%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:6]}"
        self.started_at = now.isoformat(timespec="seconds")
        self.turns: list[dict[str, Any]] = []

    # ---- public --------------------------------------------------------------------------

    def session_event(self) -> Event:
        t = self.ctx.table
        event: Event = {"type": "session", "run_id": self.run_id, "session": t.session, "mock": t.mock,
                        "hit_table": source_label(t), "player": t.player, "model": MODEL,
                        "fix_finder": finder_basis(self.ctx), "mode": self.MODE}
        if self.reference is not None:
            event["reference"] = self.reference.summary()
        return event

    def run_turn(self, user_text: str) -> Iterator[Event]:
        """One turn: yields events while Claude works, ending with a "done" event."""
        start = self.clock()
        turn_no = len(self.turns) + 1
        recorded: list[Event] = []

        def emit(event: Event) -> Event:
            recorded.append({**event, "t": round(self.clock() - start, 2)})
            return event

        if turn_no == 1:
            yield emit(self.session_event())
        yield emit({"type": "turn", "turn": turn_no, "user": _redact(user_text)})
        refused = self._start_turn(user_text)
        if refused is not None:
            yield emit({"type": "error", "kind": refused[0], "message": refused[1]})
            yield emit({"type": "done", "turn": turn_no, "ok": False, "seconds": round(self.clock() - start, 2),
                        "usage": {}, "tool_calls": 0, "retried": False, "caught_unsourced": [],
                        "first_draft_unsourced": [], "cue": None,
                        "prediction_ids": [], "declined": None, "decline_id": None, "served_models": []})
            self.turns.append({"turn": turn_no, "user": _redact(user_text), "events": recorded})
            if self.record:
                self.save()
            return

        self.ctx.new_turn()
        if self.reference is not None:
            self.reference.new_turn()
        for event in self._turn_start():
            yield emit(event)
        history_at_start = len(self.messages)
        last_before = dict(self.messages[-1]) if self.messages else None  # may be merged into below
        self._add_user_text(user_text)
        stats: dict[str, Any] = {"usage": {}, "tool_calls": 0, "served_models": []}
        caught: list[str] = []
        first_draft: list[str] = []  # what the number check stopped in Claude's first draft (C5)
        ok, retried, cue, problems = False, False, None, []
        finished = False
        try:
            for attempt in (1, 2):
                gate = TextGate(self.ctx.allowed)
                for event in self._pass(gate, stats):
                    yield emit(event)
                problems = self._problems(gate)
                caught.extend(gate.unsourced)
                if attempt == 1:
                    first_draft = list(dict.fromkeys(gate.unsourced))
                if not problems:
                    ok, cue = True, gate.cue
                    break
                if attempt == 1:
                    retried = True
                    yield emit({"type": "retract", "scope": "turn",
                                "reason": "The reply failed the number check, so Claude is writing it again."})
                    self._add_user_text(self._retry_message(problems))
            if ok and cue:
                yield emit({"type": "cue", "cue": cue})
            elif not ok:
                yield emit({"type": "error", "kind": "checks_failed",
                            "message": "The coach's reply failed the checks twice, so it is not shown.",
                            "problems": problems})
            finished = True
        except AgentError as exc:
            self._rollback(history_at_start, last_before)  # leave no half turn in the history
            yield emit({"type": "error", "kind": "api", "message": str(exc)})
            finished = True
        finally:
            if not finished:  # the browser went away mid-turn: forget the half turn
                self._rollback(history_at_start, last_before)

        searched = self.ctx.fix_search_this_turn is not None
        declined = (ok and searched and not self.ctx.logged_this_turn) if searched else None
        decline_id = None
        if declined:  # a blind trial's decline goes into the trial log, where C1 counts it (audit C2)
            try:
                line = self.impl.log_decline()
            except trial_log.TrialLogError as exc:
                yield emit({"type": "error", "kind": "trial_log",
                            "message": f"The decline was not written to the trial log: {exc}"})
            else:
                decline_id = None if line is None else line["id"]
        done = {
            "type": "done", "turn": turn_no, "ok": ok, "seconds": round(self.clock() - start, 2),
            "usage": stats["usage"], "tool_calls": stats["tool_calls"], "retried": retried,
            "caught_unsourced": list(dict.fromkeys(caught)), "first_draft_unsourced": first_draft,
            "cue": cue if ok else None,
            "prediction_ids": list(self.ctx.logged_this_turn),
            "declined": declined, "decline_id": decline_id,
            "served_models": stats["served_models"],
        }
        yield emit(done)
        self.turns.append({"turn": turn_no, "user": _redact(user_text), "events": recorded})
        if self.record:
            self.save()

    def _start_turn(self, user_text: str) -> tuple[str, str] | None:
        """Before Claude sees a message: read the hit table again (the retest balls), and in a blind trial
        refuse a message that could name the condition and fix the conversation's trial. Returns
        (error kind, message for the player) when the turn must not go on."""
        try:
            self.ctx.refresh()
        except HitTableError as exc:
            return "hit_table", f"The hit table can't be used for this trial: {exc}"
        if not self.ctx.blind:
            return None
        if CONDITION_WORDS.search(user_text):
            return ("blind_trial", "Blind trial: this message holds a word that could tell the coach the "
                                   "condition (late, early, open, closed or normal), so it was not sent. Send it "
                                   "again without it.")
        if self.ctx.trial_block is None:
            named = {m.upper() for m in re.findall(r"\bT\d{2}\b", user_text, re.IGNORECASE)}
            if len(named) == 1:
                self.ctx.pin_trial(named.pop())
        return None

    def _rollback(self, length: int, last_before: dict[str, Any] | None) -> None:
        del self.messages[length:]
        if last_before is not None and length > 0:
            self.messages[length - 1] = last_before

    def save(self) -> Path:
        """Write the run to public/agent-runs/<run_id>.json and list it in index.json."""
        t = self.ctx.table
        run = _redact({
            "label": "RECORDED", "run_id": self.run_id, "recorded_at": self.started_at, "model": MODEL,
            "live_api": self.live_api, "mode": self.MODE,
            "session": t.session, "mock": t.mock, "hit_table": source_label(t), "player": t.player,
            "fix_finder": finder_basis(self.ctx), "turns": self.turns,
        })
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        path = self.runs_dir / f"{self.run_id}.json"
        path.write_text(json.dumps(run, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        index_path = self.runs_dir / "index.json"
        try:
            index = json.loads(index_path.read_text(encoding="utf-8"))
            runs = [r for r in index.get("runs", []) if isinstance(r, dict) and r.get("run_id") != self.run_id]
        except (FileNotFoundError, json.JSONDecodeError):
            runs = []
        runs.insert(0, {"run_id": self.run_id, "file": path.name, "recorded_at": self.started_at,
                        "session": t.session, "mock": t.mock, "live_api": self.live_api, "turns": len(self.turns),
                        "mode": self.MODE})
        index_path.write_text(json.dumps({"runs": runs}, indent=1) + "\n", encoding="utf-8")
        return path

    # ---- one pass of the tool runner -----------------------------------------------------

    def _client(self) -> Any:
        if self.client is None:
            # The service loads .env.local at start (coach/env.py). Check here so a missing key is a
            # clear message, not an SDK error halfway through a turn. The key itself is never read here.
            if not os.environ.get("ANTHROPIC_API_KEY", "").strip():
                raise AgentError("ANTHROPIC_API_KEY is not set. Add it to .env.local at the repo root and "
                                 "restart the service.")
            self.client = anthropic.Anthropic()
        return self.client

    def _make_reference(self) -> Any:
        return reference_tools(self.ctx, self.impl)

    def _build_tools(self) -> list[Any]:
        return build_tools(self.impl, self.reference)

    def _system_prompt(self) -> str:
        """system_prompt(ctx), plus the reference tools' paragraphs when they are on."""
        if self.reference is None:
            return system_prompt(self.ctx)
        from coach.reference_tools import prompt_for

        return system_prompt(self.ctx) + prompt_for(self.reference)

    def _turn_start(self) -> list[Event]:
        """Events to show once the turn's state is reset and before Claude starts (coach/watch_both.py)."""
        return []

    def _runner(self) -> Any:
        return self._client().beta.messages.tool_runner(
            model=MODEL,
            max_tokens=MAX_TOKENS,
            system=self._system_prompt(),
            messages=list(self.messages),
            tools=self.tools,
            stream=True,
            thread=False,  # send the whole (short) history each time: one code path, easy to replay
            betas=BETAS,
            fallbacks=FALLBACKS,
            output_config={"effort": EFFORT},
            cache_control={"type": "ephemeral"},
            max_iterations=MAX_ITERATIONS,
        )

    def _pass(self, gate: TextGate, stats: dict[str, Any]) -> Iterator[Event]:
        """Run the tool runner until Claude stops calling tools, yielding events as they happen."""
        restarts = 0
        msg_no = 0
        while True:
            try:
                runner = self._runner()
                for stream in runner:
                    msg_no += 1
                    for ev in stream:
                        if ev.type == "text":
                            for piece in gate.feed(ev.text):
                                yield self._text_event(piece, msg_no)
                        elif ev.type == "content_block_start" and ev.content_block.type == "tool_use":
                            yield {"type": "tool_call", "id": ev.content_block.id, "name": ev.content_block.name}
                        elif ev.type == "content_block_stop" and ev.content_block.type == "text":
                            for piece in gate.end_block():
                                yield self._text_event(piece, msg_no)
                    message = stream.get_final_message()
                    for piece in gate.end_block():
                        yield self._text_event(piece, msg_no)
                    _usage_add(stats["usage"], getattr(message, "usage", None))
                    served = getattr(message, "model", None)
                    if served and served not in stats["served_models"]:
                        stats["served_models"].append(served)
                    if message.stop_reason == "refusal":
                        raise AgentError("Claude declined to answer this turn.")
                    if message.stop_reason in ("max_tokens", "model_context_window_exceeded"):
                        raise AgentError("Claude's reply was cut off before it finished; try a shorter turn.")
                    self.messages.append({"role": "assistant", "content": message.content})
                    if message.stop_reason != "tool_use":
                        return
                    response = runner.generate_tool_call_response()  # runs the tools; the runner reuses it
                    if response is None:
                        return
                    self.messages.append(response)
                    yield from self._tool_events(message, response, stats)
                return  # the runner stopped by itself (for example at max_iterations)
            except ValueError:
                # The SDK could not parse a streamed tool input (eager input streaming). The
                # history holds every finished reply, so ask for the broken one again.
                if restarts >= MAX_JSON_RESTARTS:
                    raise AgentError("Claude's tool call arrived broken twice; try the turn again.") from None
                restarts += 1
                gate.buf = ""
                yield {"type": "retract", "scope": "message", "msg": msg_no,
                       "reason": "A tool call arrived broken, so Claude is asking for it again."}
            except anthropic.AuthenticationError as exc:
                raise AgentError("The API key was rejected. Check ANTHROPIC_API_KEY in .env.local.") from exc
            except anthropic.RateLimitError as exc:
                raise AgentError("The API is rate limiting us. Wait a minute and try again.") from exc
            except anthropic.APIConnectionError as exc:
                raise AgentError("Could not reach the Claude API. Check the internet connection.") from exc
            except anthropic.APIStatusError as exc:
                raise AgentError(f"The Claude API returned an error ({exc.status_code}).") from exc

    def _text_event(self, piece: str, msg_no: int) -> Event:
        """A checked sentence for the screen. With run_analysis on, it also lists the run hashes behind its
        numbers ("runs"), so each number can be shown with the hash of the script that computed it."""
        event: Event = {"type": "text", "text": piece, "msg": msg_no}
        if self.ctx.analysis:
            runs = sorted({src.removeprefix("run ") for _, srcs in self.ctx.allowed.run_sources(piece) for src in srcs})
            if runs:
                event["runs"] = runs
        return event

    def _add_user_text(self, text: str) -> None:
        """Add text from the player (or a retry request) without two user messages in a row."""
        if self.messages and self.messages[-1]["role"] == "user":
            last = self.messages[-1]
            content = last["content"]
            blocks = [{"type": "text", "text": content}] if isinstance(content, str) else list(content)
            last["content"] = [*blocks, {"type": "text", "text": text}]
        else:
            self.messages.append({"role": "user", "content": text})

    def _tool_events(self, message: Any, response: dict[str, Any], stats: dict[str, Any]) -> Iterator[Event]:
        calls = {b.id: b for b in message.content if getattr(b, "type", None) == "tool_use"}
        for block in response.get("content", []):
            if not isinstance(block, dict) or block.get("type") != "tool_result":
                continue
            call = calls.get(block.get("tool_use_id"))
            name = getattr(call, "name", "?")
            tool_input = dict(getattr(call, "input", {}) or {})
            stats["tool_calls"] += 1
            content = _content_json(block.get("content"))
            if block.get("is_error"):
                yield {"type": "tool_error", "id": block.get("tool_use_id"), "name": name, "input": tool_input,
                       "error": content if isinstance(content, str) else json.dumps(content)}
                continue
            yield {"type": "tool_result", "id": block.get("tool_use_id"), "name": name, "input": tool_input,
                   "result": content}
            if name == "show" and isinstance(content, dict) and content.get("display"):
                yield {"type": "show", "display": content["display"]}
            elif name == "get_contact_sheet" and isinstance(content, dict) and content.get("sheet_id"):
                yield sheet_event(content)
            elif name == "check_difference" and isinstance(content, dict) and content.get("verdict"):
                yield {"type": "difference", "difference": content}

    # ---- checks at the end of a pass -----------------------------------------------------

    def _problems(self, gate: TextGate) -> list[str]:
        problems = []
        if gate.unsourced:
            problems.append("these numbers match no number from this turn's tool results, with the same unit and "
                            "direction: " + "; ".join(dict.fromkeys(gate.unsourced)))
        if len(gate.cues) > 1:
            problems.append("there is more than one cue line; give exactly one")
        cue = gate.cue
        if cue is not None:
            problems.extend(cue_problems(cue))
            if not self.ctx.logged_this_turn:
                problems.append("there is a cue but no prediction was logged this turn: log the prediction "
                                "first, or decline and give no cue")
        elif self.ctx.logged_this_turn:
            problems.append("a prediction was logged, so the reply must end with one line starting 'Cue: '")
        return problems

    def _retry_message(self, problems: list[str]) -> str:
        logged = self.ctx.logged_this_turn
        lines = ["Your reply was not shown to the player, because:"]
        lines += [f"- {p}" for p in problems]
        lines.append("Write your whole reply for this turn again. Quote only numbers from this turn's tool "
                     "results, in the tool's unit and with its direction word when it has one, or use no numbers. "
                     "Don't work out differences or convert units yourself.")
        if logged:
            lines.append(f"Do not call log_prediction again: prediction {logged[-1]} is already logged.")
        return "\n".join(lines)


__all__ = ["AgentError", "BETAS", "EFFORT", "MODEL", "SYSTEM_PROMPT", "SessionAgent", "TextGate", "build_tools",
           "reference_tools", "sheet_event", "system_prompt"]
