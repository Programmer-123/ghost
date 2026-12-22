"""Ask Claude, on the signed-in plan, to say each fault in measurements. The only file here that starts a program.
Owner: aryan.

    python -m coachyt measures --data <youtube_poc folder> --work <own folder>

Text only: no still, link, title or caption is sent, and no hint of what the clip shows. API keys are taken out of the
child's environment, so nothing can be billed by accident. It resumes: rows already in measured.jsonl are skipped.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
from pathlib import Path

from coachyt import measures

LIMIT = re.compile(r"\blimit\b|/login|authentication|signed in", re.I)


class Stop(RuntimeError):
    """The plan's limit is reached or the login has lapsed. Run the same command again later."""


def command(model: str, effort: str) -> list[str]:
    return ["claude", "-p", "--output-format", "json", "--model", model, "--effort", effort, "--safe-mode",
            "--strict-mcp-config", "--tools", "", "--no-session-persistence", "--system-prompt", measures.SYSTEM,
            "--json-schema", json.dumps(measures.SCHEMA)]


def child_env() -> dict[str, str]:
    return {k: v for k, v in os.environ.items() if k not in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN")}


def answer_of(stdout: str, stderr: str) -> dict:
    try:
        d = json.loads(stdout)
    except json.JSONDecodeError:
        raise RuntimeError(f"no answer: {stderr[-200:]}") from None
    d = next((x for x in reversed(d) if x.get("type") == "result"), {}) if isinstance(d, list) else d
    if d.get("is_error"):
        text = str(d.get("result") or "") + stderr
        if d.get("api_error_status") in (401, 403, 429) or LIMIT.search(text):
            raise Stop(text[:200])
        raise RuntimeError(text[:200])
    if not isinstance(d.get("structured_output"), dict):
        raise RuntimeError("the answer did not follow the form")
    return d["structured_output"]


def ask(rows: list[dict], model: str, effort: str) -> dict[str, list]:
    with tempfile.TemporaryDirectory() as empty:  # an empty folder: no project files in reach
        res = subprocess.run(command(model, effort), input=measures.question(rows), capture_output=True, text=True,
                             timeout=1800, env=child_env(), cwd=empty)
    return measures.read_answer(answer_of(res.stdout, res.stderr), rows)


def run(root: Path, work: Path, model: str, effort: str, batch: int = 40, limit: int = 0, log=print,
        one=ask) -> dict:
    """Ask about every row that still needs it. Returns counts only."""
    work.mkdir(parents=True, exist_ok=True)
    out = work / "measured.jsonl"
    todo = measures.wanted(root, out)
    todo, fails, stopped = todo[:limit] if limit else todo, 0, ""
    for i in range(0, len(todo), batch):
        rows = todo[i:i + batch]
        try:
            got = one(rows, model, effort)
        except Stop as exc:
            stopped = "the plan's limit or login"
            log(f"stopping: {exc}")
            break
        except (RuntimeError, subprocess.TimeoutExpired) as exc:
            fails += 1
            log(f"batch {i // batch} failed: {exc}")
            if fails >= 3:
                stopped = "three failed batches"
                break
            continue
        measures.save(out, got)
        log(f"{min(i + batch, len(todo))} of {len(todo)} asked")
    lines = measures.files.read_jsonl(out)
    return {"what": "faults said in measurements, counts only", **measures.files.PROVENANCE, "asked": len(lines),
            "with_a_measure": sum(bool(r["measures"]) for r in lines), "left": len(measures.wanted(root, out)),
            "stopped": stopped}
