"""Ask Claude through the signed-in Claude Code plan (`claude -p`), never through API credit.

Why not the plain CLI call: `claude -p "..."` loads every plugin, skill, connector and CLAUDE.md on the machine
(about $0.32 of list-price tokens for a one-word answer on aryan's Mac). Here everything optional is off, stills
go in as image blocks instead of one Read-tool turn each, and the answer is checked against a JSON schema by the
CLI. The same question then costs about 2,000 tokens of overhead.

ANTHROPIC_API_KEY and ANTHROPIC_AUTH_TOKEN are removed from the child's environment, so a key in .env.local or
the shell cannot be billed by accident.
"""

from __future__ import annotations

import base64
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel

OPUS = "claude-opus-5-6"
KEYS = ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN")
T = TypeVar("T", bound=BaseModel)


class PlanLimit(RuntimeError):
    """The plan's usage limit is reached or the login has lapsed: stop, and resume later."""


def text_block(text: str) -> dict:
    return {"type": "text", "text": text}


def image_block(path: Path) -> dict:
    return {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                        "data": base64.b64encode(Path(path).read_bytes()).decode()}}


def command(schema: dict, system: str, model: str, effort: str) -> list[str]:
    return ["claude", "-p", "--input-format", "stream-json", "--output-format", "stream-json", "--verbose",
            "--model", model, "--effort", effort, "--safe-mode", "--strict-mcp-config", "--tools", "",
            "--no-session-persistence", "--system-prompt", system, "--json-schema", json.dumps(schema)]


def child_env() -> dict[str, str]:
    return {k: v for k, v in os.environ.items() if k not in KEYS}


def parse_result(stdout: str, stderr: str, out: type[T]) -> tuple[T, dict]:
    """The checked answer and its token use, from the CLI's stream. Raises PlanLimit when retrying is pointless."""
    result = None
    for line in stdout.splitlines():
        try:
            d = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(d, dict) and d.get("type") == "result":
            result = d
    if result is None:
        raise RuntimeError(f"claude -p gave no result: {stderr[-300:]}")
    text = str(result.get("result") or "")
    if result.get("is_error"):
        if (result.get("api_error_status") in (401, 403, 429)
                or re.search(r"\b(your|usage|session|weekly|hourly)\b.{0,20}\blimit\b|/login", text + stderr, re.I)):
            raise PlanLimit(text[:200] or "plan limit or login")
        raise RuntimeError(f"claude -p failed: {text[:300] or stderr[-300:]}")
    if result.get("structured_output") is None:
        raise RuntimeError(f"claude -p gave no checked answer: {text[:300]}")
    u = result.get("usage") or {}
    use = {"in": sum(int(u.get(k) or 0) for k in ("input_tokens", "cache_creation_input_tokens",
                                                   "cache_read_input_tokens")),
           "out": int(u.get("output_tokens") or 0), "list_price_usd": float(result.get("total_cost_usd") or 0.0)}
    return out.model_validate(result["structured_output"]), use


def ask(content: list[dict] | str, out: type[T], system: str, model: str = OPUS, effort: str = "xhigh",
        timeout: int = 1800) -> tuple[T, dict]:
    blocks = [text_block(content)] if isinstance(content, str) else content
    msg = json.dumps({"type": "user", "message": {"role": "user", "content": blocks}}) + "\n"
    with tempfile.TemporaryDirectory() as empty:  # an empty folder: no project files or CLAUDE.md in reach
        res = subprocess.run(command(out.model_json_schema(), system, model, effort), input=msg,
                             capture_output=True, text=True, timeout=timeout, env=child_env(), cwd=empty)
    return parse_result(res.stdout, res.stderr, out)
