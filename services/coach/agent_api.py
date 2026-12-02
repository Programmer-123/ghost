"""HTTP routes for the Claude coach agent (coach/session_agent.py), mounted by pipeline/server.py.

    GET  /agent/status   which hit table the agent will use, MOCK or not, and whether a key is set
    POST /agent/turn     {"message": "...", "session_id": "..."} -> a text/event-stream of the turn

The stream is Server-Sent Events: one "data: <json>" line per event, starting with
{"type": "session_id", ...} so the page can send the next turn to the same session. The
events themselves are documented in coach/session_agent.py. Sessions live in memory; a
restart of the service starts fresh. The API key stays in this process: it is loaded from
.env.local and never returned, logged or recorded.
"""

from __future__ import annotations

import json
import os
import threading
import uuid
from collections import OrderedDict
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

from coach.env import load_env
from coach.hits import HitTableError, load_table
from coach.session_agent import MODEL, SessionAgent
from coach.tools import ToolContext

MAX_SESSIONS = 20

router = APIRouter(prefix="/agent", tags=["agent"])


class TurnRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    message: str = Field(min_length=1, max_length=2000)
    session_id: str | None = Field(default=None, max_length=64)


@dataclass
class _Slot:
    agent: SessionAgent
    lock: threading.Lock = field(default_factory=threading.Lock)


_sessions: OrderedDict[str, _Slot] = OrderedDict()
_sessions_lock = threading.Lock()


def key_configured() -> bool:
    load_env()
    return bool(os.environ.get("ANTHROPIC_API_KEY", "").strip())


def _new_agent() -> SessionAgent:
    load_env()
    return SessionAgent(ctx=ToolContext.from_files())


def _slot(session_id: str | None) -> tuple[str, _Slot]:
    with _sessions_lock:
        if session_id and session_id in _sessions:
            _sessions.move_to_end(session_id)
            return session_id, _sessions[session_id]
        try:
            slot = _Slot(agent=_new_agent())
        except HitTableError as exc:
            raise HTTPException(503, f"The hit table cannot be read: {exc}") from None
        sid = uuid.uuid4().hex[:16]
        _sessions[sid] = slot
        while len(_sessions) > MAX_SESSIONS:
            _sessions.popitem(last=False)
        return sid, slot


@router.get("/status")
def status() -> dict[str, Any]:
    try:
        table = load_table()
    except HitTableError as exc:
        return {"available": False, "reason": str(exc), "model": MODEL}
    return {
        "available": key_configured(),
        "model": MODEL,
        "session": table.session,
        "mock": table.mock,
        "hit_table": table.source,
        "hits": len(table.rows),
        "blocks": list(dict.fromkeys(str(r.get("block")) for r in table.rows)),
        "fix_finder": "RULES, not learned",
    }


def _sse(event: dict[str, Any]) -> str:
    return "data: " + json.dumps(event, ensure_ascii=False, default=str) + "\n\n"


@router.post("/turn")
def turn(request: TurnRequest) -> StreamingResponse:
    sid, slot = _slot(request.session_id)
    if not slot.lock.acquire(blocking=False):
        raise HTTPException(409, "A turn is already running in this session")

    def stream() -> Iterator[str]:
        try:
            yield _sse({"type": "session_id", "session_id": sid})
            for event in slot.agent.run_turn(request.message):
                yield _sse(event)
        except Exception as exc:  # last resort: the page must hear about it, never hang
            yield _sse({"type": "error", "kind": "server", "message": f"The coach service failed: {type(exc).__name__}"})
            yield _sse({"type": "done", "ok": False})
        finally:
            slot.lock.release()

    return StreamingResponse(stream(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


__all__ = ["router"]
