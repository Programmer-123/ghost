"""The one function that asks Claude for proposals, and the opt-in live client behind it. Owner: aryan.

ask() sends the strip's PNG frames and the prompt in one message and returns Claude's text. It takes the client
as an argument: tests and --synthetic pass stub.StubClient, which has the same `messages.create` and never touches
the network. The live client is made only by make_live_client(), only when a command is given --live, and the
builder never runs it.

The model name is not written here: it is read at call time from coach.vision_check, the repo's module that
already shows frames to Claude (coach/agent.py, the deterministic coach, sets no client and no model). The key is
read the repo's way: coach.env.require_env checks that ANTHROPIC_API_KEY is set (it loads .env.local itself and
never prints it) and the SDK reads the key from the environment. This package never opens .env.local.
"""

from __future__ import annotations

import base64
from typing import Any

from visionprops.errors import LiveError, ReplyError
from visionprops.frames import Strip
from visionprops.prompt import SCHEMA, prompt_text

MAX_TOKENS = 8000


def model_name() -> str:
    """The model the repo's vision check uses, read at call time."""
    from coach.vision_check import MODEL

    return str(MODEL)


def image_blocks(strip: Strip) -> list[dict[str, Any]]:
    """The strip's frames as API image blocks (PNG, base64), in time order."""
    return [{"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                         "data": base64.b64encode(png).decode("ascii")}} for png in strip.frames]


def ask(client: Any, strip: Strip) -> str:
    """One request: the strip and the prompt in, Claude's text out (JSON in the prompt's schema)."""
    import anthropic

    content = image_blocks(strip) + [{"type": "text", "text": prompt_text()}]
    try:
        response = client.messages.create(
            model=model_name(), max_tokens=MAX_TOKENS, messages=[{"role": "user", "content": content}],
            output_config={"effort": "medium", "format": {"type": "json_schema", "schema": SCHEMA}})
    except anthropic.AuthenticationError as exc:                 # mapped as discovery/live.py maps them
        raise LiveError("The API key was rejected. Check ANTHROPIC_API_KEY in .env.local.") from exc
    except anthropic.RateLimitError as exc:
        raise LiveError("The API is rate limiting us. Wait a minute and run the command again.") from exc
    except anthropic.APIConnectionError as exc:
        raise LiveError("Could not reach the Claude API. Check the internet connection.") from exc
    except anthropic.APIStatusError as exc:
        raise LiveError(f"The Claude API returned an error ({exc.status_code}).") from exc
    stop = getattr(response, "stop_reason", None)
    if stop == "refusal":
        raise ReplyError("Claude declined to propose for this strip. Nothing was logged.")
    if stop == "max_tokens":
        raise ReplyError("Claude's reply was cut off at the token limit (stop_reason max_tokens): a failed "
                         "proposal. Nothing was logged.")
    text = "".join(getattr(b, "text", "") for b in getattr(response, "content", [])
                   if getattr(b, "type", "") == "text")
    if not text.strip():
        raise ReplyError("Claude's reply had no text. Nothing was logged.")
    return text


def make_live_client() -> Any:
    """The live client, for --live only: the key is checked with coach.env.require_env, then the SDK reads it."""
    from coach.env import require_env

    try:
        require_env("ANTHROPIC_API_KEY")
    except RuntimeError as exc:
        raise LiveError(str(exc)) from None
    import anthropic

    return anthropic.Anthropic()


__all__ = ["MAX_TOKENS", "ask", "image_blocks", "make_live_client", "model_name"]
