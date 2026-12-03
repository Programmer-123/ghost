"""The click-to-fix page's routes (/ghost/fix), included by pipeline/server.py. Owner: aryan.

All the logic, and what each route returns, is in measure/fixes.py. Every route takes its session from
the sessions that have a hits.parquet and its hit from that table, never a path, and the browser reaches
them through the Next.js proxy (app/api/[...path]/route.ts) as /api/fix/...
"""

from __future__ import annotations

from typing import Annotated, Any, Callable

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, ConfigDict, Field
from starlette.responses import Response

from measure import fixes

router = APIRouter(prefix="/fix", tags=["fix"])

FrameNo = Annotated[int, Field(ge=0, le=10_000_000)]
Pixel = Annotated[float, Field(ge=0, le=100_000, allow_inf_nan=False)]
HitId = Annotated[str, Field(min_length=1, max_length=120)]


class SaveRequest(BaseModel):
    """One hit's whole hand state. contact_frame: the frame where the ball is on the strings, only when it was
    moved. wall_frame and ball_px (pixels in the clip's own frame, [x, y]) together, when the ball was clicked."""

    model_config = ConfigDict(extra="forbid")
    hit_id: HitId
    contact_frame: FrameNo | None = None
    wall_frame: FrameNo | None = None
    ball_px: tuple[Pixel, Pixel] | None = None


class UndoRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    hit_id: HitId


def _call(fn: Callable[[], Any]) -> Any:
    try:
        return fn()
    except fixes.FixError as exc:
        raise HTTPException(exc.status, str(exc)) from None


@router.get("/sessions")
def fix_sessions() -> dict:
    """The sessions the page can open: those with a hits.parquet."""
    return {"sessions": fixes.list_sessions()}


@router.get("/{session}/hits")
def fix_hits(session: str) -> dict:
    """The session's flagged hits, each with the frames to open on and the fix in force (measure/fixes.py)."""
    return _call(lambda: fixes.get_session(session).hits_view())


@router.get("/{session}/frame")
def fix_frame(session: str, hit: Annotated[str, Query(min_length=1, max_length=120)],
              frame: Annotated[int, Query(ge=0, le=10_000_000)]) -> Response:
    """One frame of the hit's own clip as a JPEG, at the clip's own size."""
    data = _call(lambda: fixes.get_session(session).frame(hit, frame))
    return Response(content=data, media_type="image/jpeg")


@router.post("/{session}/save")
def fix_save(session: str, request: SaveRequest) -> dict:
    """Append one fix to data/processed/sessions/<session>/fixes.jsonl; measure.build applies it on its next run."""
    return _call(lambda: fixes.get_session(session).save(request.hit_id, request.contact_frame, request.wall_frame,
                                                         request.ball_px))


@router.post("/{session}/undo")
def fix_undo(session: str, request: UndoRequest) -> dict:
    """Take back the hit's fix in force (appends an undo line)."""
    return _call(lambda: fixes.get_session(session).undo(request.hit_id))
