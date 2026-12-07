"""The live discovery run: Claude with the four tools, on the repo's own client, model and key. Owner: aryan.

Thin on purpose. The model name, effort, token limit, betas and fallbacks are coach.session_agent's. The key
is checked with coach.env.require_env and read by the SDK itself, as everywhere else in the repo. The loop is
the session agent's tool-runner loop without the screen events. Claude's final words are checked with the
repo's number checker (coach.numbers): a number no tool returned in this run is listed in the run log and
Claude is asked once to write the summary again without it.

Never called in a test with a real client: tests pass a stub that plays back scripted tool calls.
"""

from __future__ import annotations

import json
from typing import Any, Callable

import anthropic
from anthropic import beta_tool
from anthropic.lib.tools import ToolError

from coach.numbers import AllowedNumbers
from coach.session_agent import BETAS, EFFORT, FALLBACKS, MAX_TOKENS, MODEL, _usage_add
from discovery.errors import DiscoveryError, ToolInputError
from discovery.tools import DiscoveryTools

ITERATIONS_PER_PROPOSAL = 6     # tries, the proposal itself and a look at the summary
SYSTEM = """You are helping build Ghost, a squash swing coach. Code measures; you explain and decide.

Your job in this run: propose new instruments for the forehand straight drive. An instrument is a small pure \
function of ONE swing's arrays (skeleton, watch, and the sound of the hit) that returns one number, written \
with numpy and math only. A gate that was fixed before this run, not you, decides whether an instrument \
carries information about the ball beyond the nine existing features.

How to work:
1. Call describe_data first. It shows the array layouts, the nine existing features and an example.
2. Use try_instrument as often as you like. It runs your code and returns only descriptive statistics of its \
values and their correlations with the nine existing features. Nothing from the ball is in it.
3. Call propose_instrument only for an idea you can defend physically. Every proposal is logged before it is \
evaluated, can never be withdrawn, and uses up one of a fixed budget. An instrument that repeats an existing \
feature or an earlier proposal is refused.
4. The gate answers with one word: screened_in, screened_out, refused_duplicate or failed. It never shows a \
p value. screened_in is a screen on one day, not a discovery: only a second day that this run never sees can \
confirm it. Do not tune a proposal to a verdict.

Rules for what you write:
- Quote only numbers a tool returned in this run. Never estimate an angle, a speed or any other number.
- Everything here is report only. Say the label the tools give (MOCK or PREDICTED) when you quote a number. \
Nothing in this run is MEASURED.
- When the budget is used up, or you have no further idea worth a proposal, stop and write a short plain \
summary: what you proposed and why, what the gate said, and that confirmation is still to come.
"""
KICKOFF = "Start the discovery run. You have a budget of {budget} proposals on session {session}."
REWRITE = ("Your summary quoted numbers that no tool returned in this run: {found}. Write the summary again "
           "without them. Quote only numbers the tools returned.")


DECIDED_BY = ("Claude only proposed these instruments. Every verdict was decided by the gate's statistics, fixed "
              "in the registry's first record before the first proposal; screened_in is a screen, and only the "
              "confirmation day can admit an instrument.")


class LiveError(DiscoveryError):
    """The live run could not start or finish. The message says what to do."""


def make_client() -> Any:
    """The repo's way to a client: check the key with coach.env (which loads .env.local itself and never
    prints it), then let the SDK read it."""
    from coach.env import require_env

    try:
        require_env("ANTHROPIC_API_KEY")
    except RuntimeError as exc:
        raise LiveError(str(exc)) from None
    return anthropic.Anthropic()


# Fields Claude wrote, or that can repeat what Claude wrote (a refusal reason names earlier proposals and
# quotes the sandbox's error text; the example is code). They are dropped from a result before the number
# check learns its numbers, so a number Claude typed into a name or a description never comes back as sourced.
CLAUDE_FIELDS = frozenset({"name", "description", "hypothesis", "code", "first_error", "reason", "example"})
WITHHELD_LABEL = ("WITHHELD: Claude's summary quoted numbers no tool computed, so it is not shown as the summary. "
                  "It is kept here only so the run can be audited.")


def quotable(result: Any) -> Any:
    """The part of a tool result whose numbers Claude may quote: the result without any field in CLAUDE_FIELDS,
    at every depth (registry_summary's rows included)."""
    if isinstance(result, dict):
        return {k: quotable(v) for k, v in result.items() if k not in CLAUDE_FIELDS}
    if isinstance(result, (list, tuple)):
        return [quotable(v) for v in result]
    return result


def build_tools(impl: DiscoveryTools, allowed: AllowedNumbers, calls: list[dict[str, Any]]) -> list[Any]:
    """The four tools wrapped for the SDK's tool runner. Each returns JSON text; the numbers of its quotable
    part (see quotable) join the numbers Claude may quote; bad input comes back to Claude as a tool error it can
    correct."""
    def run(name: str, call: Callable[[], dict[str, Any]], given: dict[str, Any]) -> str:
        try:
            result = call()
        except ToolInputError as exc:
            calls.append({"tool": name, "input": given, "error": str(exc)})
            raise ToolError(str(exc)) from None
        allowed.add_result(quotable(result))
        calls.append({"tool": name, "input": given, "result": result})
        return json.dumps(result, ensure_ascii=False)

    @beta_tool(eager_input_streaming=True)
    def describe_data() -> str:
        """The data an instrument reads: the swing, watch and sound array layouts, the nine existing
        features with their mean and spread, the blocks and counts, the rules and an example instrument.
        Call this first. It contains nothing about the ball.
        """
        return run("describe_data", impl.describe_data, {})

    @beta_tool(eager_input_streaming=True)
    def try_instrument(code: str) -> str:
        """Run instrument code on the discovery day and describe its values. Free and not logged.

        Returns only: how many hits, how many gave no value, mean, sd, min, max, and its correlation with
        each of the nine existing features. Nothing computed from the ball. Use it to debug the code and to
        check the instrument is not a copy of an existing feature.

        Args:
            code: Python source that defines `def instrument(swing, watch, sound=None)` and returns one number.
        """
        return run("try_instrument", lambda: impl.try_instrument(code), {"code": code})

    @beta_tool(eager_input_streaming=True)
    def propose_instrument(name: str, description: str, hypothesis: str, outcome: str, code: str) -> str:
        """Log one instrument and let the gate judge it. Uses one proposal of the budget, whatever the verdict.

        Returns one word (screened_in, screened_out, refused_duplicate, failed), the reason for a refusal or
        failure, and how many proposals are left. It never returns a p value.

        Args:
            name: A short name for the instrument.
            description: One line saying what it computes.
            hypothesis: In plain words, why it should change the ball.
            outcome: The ball column it is about: speed_launch_mps, wall_y_m or wall_x_m.
            code: Python source that defines `def instrument(swing, watch, sound=None)`.
        """
        given = {"name": name, "description": description, "hypothesis": hypothesis, "outcome": outcome,
                 "code": code}
        return run("propose_instrument",
                   lambda: impl.propose_instrument(name, description, hypothesis, outcome, code), given)

    @beta_tool(eager_input_streaming=True)
    def registry_summary() -> str:
        """Every proposal logged so far with the gate's one-word verdict, and how many proposals are left."""
        return run("registry_summary", impl.registry_summary, {})

    return [describe_data, try_instrument, propose_instrument, registry_summary]


def _text_of(message: Any) -> str:
    return "".join(getattr(b, "text", "") for b in getattr(message, "content", []) if getattr(b, "type", "") == "text")


def _one_pass(client: Any, tools: list[Any], messages: list[dict[str, Any]], stats: dict[str, Any],
              max_iterations: int) -> str:
    """Run the tool runner until Claude stops calling tools. Returns Claude's last text."""
    last = ""
    runner = client.beta.messages.tool_runner(
        model=MODEL, max_tokens=MAX_TOKENS, system=SYSTEM, messages=list(messages), tools=tools, stream=True,
        thread=False, betas=BETAS, fallbacks=FALLBACKS, output_config={"effort": EFFORT},
        cache_control={"type": "ephemeral"}, max_iterations=max_iterations)
    for stream in runner:
        for _ in stream:
            pass
        message = stream.get_final_message()
        _usage_add(stats["usage"], getattr(message, "usage", None))
        served = getattr(message, "model", None)
        if served and served not in stats["served_models"]:
            stats["served_models"].append(served)
        if message.stop_reason == "refusal":
            raise LiveError("Claude declined to answer. Nothing more was proposed; the registry is intact.")
        if message.stop_reason in ("max_tokens", "model_context_window_exceeded"):
            raise LiveError("Claude's reply was cut off. The registry is intact: run the command again to go on.")
        messages.append({"role": "assistant", "content": message.content})
        last = _text_of(message) or last
        if message.stop_reason != "tool_use":
            break
        response = runner.generate_tool_call_response()
        if response is None:
            break
        messages.append(response)
    return last


def run_live(impl: DiscoveryTools, client: Any | None = None) -> dict[str, Any]:
    """One live discovery run. Returns the run log (tool calls, token usage, Claude's summary, the number
    check). The registry is written by the tools as the run goes; this function only talks."""
    client = make_client() if client is None else client
    allowed = AllowedNumbers()
    calls: list[dict[str, Any]] = []
    tools = build_tools(impl, allowed, calls)
    stats: dict[str, Any] = {"usage": {}, "served_models": []}
    messages: list[dict[str, Any]] = [
        {"role": "user", "content": KICKOFF.format(budget=impl.left, session=impl.day.session)}]
    limit = 8 + ITERATIONS_PER_PROPOSAL * max(impl.left, 1)
    try:
        summary = _one_pass(client, tools, messages, stats, limit)
        unsourced = allowed.unsourced(summary)
        retried = False
        if unsourced:
            retried = True
            messages.append({"role": "user", "content": REWRITE.format(found="; ".join(unsourced))})
            summary = _one_pass(client, tools, messages, stats, 4)
            unsourced = allowed.unsourced(summary)
    except anthropic.AuthenticationError as exc:
        raise LiveError("The API key was rejected. Check ANTHROPIC_API_KEY in .env.local.") from exc
    except anthropic.RateLimitError as exc:
        raise LiveError("The API is rate limiting us. Wait a minute and run the command again.") from exc
    except anthropic.APIConnectionError as exc:
        raise LiveError("Could not reach the Claude API. Check the internet connection.") from exc
    except anthropic.APIStatusError as exc:
        raise LiveError(f"The Claude API returned an error ({exc.status_code}).") from exc
    return {"label": impl.day.label, "report_only": True, "session": impl.day.session, "model": MODEL,
            "decided_by": DECIDED_BY,
            "served_models": stats["served_models"], "usage": stats["usage"], "tool_calls": calls,
            "proposals_made": impl.used, "proposals_left": impl.left, "summary": "" if unsourced else summary,
            "summary_withheld": bool(unsourced), "withheld_summary": (
                {"label": WITHHELD_LABEL, "text": summary} if unsourced else None),
            "unsourced_numbers": unsourced, "retried": retried}
