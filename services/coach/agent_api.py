"""HTTP routes for the Claude coach agent (coach/session_agent.py), mounted by pipeline/server.py.

    GET  /agent/status   which hit table the agent will use, MOCK or not, and whether a key is set
    GET  /agent/hits     the player's hits for the page's pickers: id, block, clean (no measurements)
    POST /agent/turn     {"message": "...", "session_id": "...", "pro_group": "all"} -> a text/event-stream
                         of the turn (pro_group: the player's "compare me with" setting for PRO SHAPE)
    POST /agent/watch_both  {"hit_id": "...", "hit_ids": [...], "ref_hit_id": null, "pro_group": "all"} ->
                         a text/event-stream of one watch-both look (coach/watch_both.py)
    GET  /agent/reference/sheets/<sheet_id>   a contact sheet's PNG (made by get_contact_sheet or a look)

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
from typing import Any, Literal

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

from coach.env import load_env
from coach.hits import HitTableError, load_table
from coach.session_agent import MODEL, SessionAgent
from coach.tools import ToolContext, is_blind_table
from model.agent import fix_finder_basis

MAX_SESSIONS = 20

router = APIRouter(prefix="/agent", tags=["agent"])


ProGroup = Literal["all", "men", "women"]


class TurnRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    message: str = Field(min_length=1, max_length=2000)
    session_id: str | None = Field(default=None, max_length=64)
    pro_group: ProGroup | None = None


class WatchBothRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    hit_id: str = Field(min_length=1, max_length=96)
    hit_ids: list[str] | None = Field(default=None, min_length=1, max_length=30)
    ref_hit_id: str | None = Field(default=None, min_length=1, max_length=96)
    pro_group: ProGroup | None = None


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
        "fix_finder": fix_finder_basis(table, blind=is_blind_table(table)),
        "watch_both": _watch_both_available(table),
    }


@router.get("/hits")
def hits() -> dict[str, Any]:
    """The player's hits in table order, for the page's pickers (the watch-both panel): each hit's id, block and
    whether it is clean. The reference player's rows are never in it (load_table reads the player's only)."""
    try:
        table = load_table()
    except HitTableError as exc:
        raise HTTPException(503, f"The hit table cannot be read: {exc}") from None
    return {
        "session": table.session,
        "mock": table.mock,
        "hits": [{"hit_id": str(r.get("hit_id")), "block": str(r.get("block")), "clean": r.get("clean") is True}
                 for r in table.rows],
    }


def _watch_both_available(table: Any) -> bool:
    from coach.reference_tools import reference_available  # imported only when asked: test_mirror.py

    return reference_available(table, asked=True)


def _sse(event: dict[str, Any]) -> str:
    return "data: " + json.dumps(event, ensure_ascii=False, default=str) + "\n\n"


@router.post("/turn")
def turn(request: TurnRequest) -> StreamingResponse:
    sid, slot = _slot(request.session_id)
    if not slot.lock.acquire(blocking=False):
        raise HTTPException(409, "A turn is already running in this session")

    if request.pro_group is not None and slot.agent.reference is not None:
        slot.agent.reference.set_pro_group(request.pro_group)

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

    return _event_stream(stream())


def _event_stream(events: Iterator[str]) -> StreamingResponse:
    return StreamingResponse(events, media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


_looks_lock = threading.Lock()  # one look's Claude turn at a time (a second one is told so, not queued)


def _new_look_agent() -> Any:
    from coach.watch_both import WatchBothAgent  # imported only when asked: test_mirror.py

    load_env()
    return WatchBothAgent(ctx=ToolContext.from_files())


@router.post("/watch_both")
def watch_both(request: WatchBothRequest) -> StreamingResponse:
    from coach.watch_both import WatchBothError  # imported only when asked: test_mirror.py

    try:
        agent = _new_look_agent()
        if request.pro_group is not None:
            agent.reference.set_pro_group(request.pro_group)
        events = agent.look(request.hit_id, request.hit_ids, request.ref_hit_id)
    except HitTableError as exc:
        raise HTTPException(503, f"The hit table cannot be read: {exc}") from None
    except WatchBothError as exc:
        raise HTTPException(422, f"No look: {exc}") from None

    def stream() -> Iterator[str]:
        # The lock is taken inside the stream, so a response that is never read can't keep it.
        if not _looks_lock.acquire(blocking=False):
            yield _sse({"type": "error", "kind": "busy", "message": "A watch-both look is already running."})
            yield _sse({"type": "done", "ok": False})
            return
        try:
            yield _sse({"type": "session_id", "session_id": agent.run_id})
            for event in events:
                yield _sse(event)
        except Exception as exc:  # last resort, as in /turn
            yield _sse({"type": "error", "kind": "server", "message": f"The coach service failed: {type(exc).__name__}"})
            yield _sse({"type": "done", "ok": False})
        finally:
            _looks_lock.release()

    return _event_stream(stream())


@router.get("/reference/sheets/{sheet_id}")
def reference_sheet(sheet_id: str) -> FileResponse:
    from coach.reference_tools import find_sheet  # imported only when asked: test_mirror.py

    try:
        path = find_sheet(sheet_id)
    except ValueError:
        raise HTTPException(404, "No such contact sheet") from None
    if path is None:
        raise HTTPException(404, "No such contact sheet")
    return FileResponse(path, media_type="image/png", headers={"Cache-Control": "no-cache"})


__all__ = ["router"]
