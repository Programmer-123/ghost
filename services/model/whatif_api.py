"""The what-if slider's routes for the ghost page, included by pipeline/server.py. Owner: aryan.

    GET  /whatif/options   the hits the slider works on and every fix with its room, or why it can't be explored
                           (?block=<name>, or ?hit_id=<id>&hit_id=<id>..., else the table's last block)
    POST /whatif           {"fix": "...", "share": 0.5} or {"fix": "...", "size": 4.0}, with "block" or
                           "hit_ids" as above -> the MEASURED wall point, the PREDICTED one with its range,
                           and the gain in cm

All the logic, and what each answer holds, is in model/whatif.py. Both routes only read: no prediction is
logged and the trial log is never written. The hit table is the one the coach uses (coach.hits.load_table),
and the browser reaches the routes through the Next.js proxy (app/api/[...path]/route.ts) as /api/whatif.

A refusal comes back as {"detail": {"refused": true, "kind": ..., "why": ...}}: 403 for a blind or trial
session (kind "blind"), 404 for hits that aren't in the table, 422 for a fix that can't be explored or a
size outside the player's own range (kind "range": nothing is extrapolated).
"""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, ConfigDict, Field

from coach.hits import HitTable, HitTableError, load_table
from model import whatif

router = APIRouter(prefix="/whatif", tags=["whatif"])

HitId = Annotated[str, Field(min_length=1, max_length=120)]
Block = Annotated[str, Field(min_length=1, max_length=60)]
STATUS = {"blind": 403, "hits": 404, "fix": 422, "range": 422, "data": 503}


class WhatIfRequest(BaseModel):
    """One fix at one size. share: a share of the room left in the player's own range, above 0 and at most 1.
    size: the column change instead, positive, in the column's unit. Give one of the two."""

    model_config = ConfigDict(extra="forbid")
    fix: str = Field(min_length=1, max_length=60)
    share: float | None = Field(default=None, allow_inf_nan=False)
    size: float | None = Field(default=None, allow_inf_nan=False)
    hit_ids: list[HitId] | None = Field(default=None, min_length=1, max_length=whatif.MAX_HITS_PER_CALL)
    block: Block | None = None


def _table() -> HitTable:
    try:
        return load_table()
    except HitTableError as exc:
        raise HTTPException(503, f"The hit table cannot be read: {exc}") from None


def _refuse(exc: whatif.WhatIfRefused) -> HTTPException:
    return HTTPException(STATUS.get(exc.kind, 422), {"refused": True, "kind": exc.kind, "why": exc.why})


@router.get("/options")
def whatif_options(block: Annotated[Block | None, Query()] = None,
                   hit_id: Annotated[list[HitId] | None, Query(max_length=whatif.MAX_HITS_PER_CALL)] = None,
                   ) -> dict[str, Any]:
    """The hits the slider would use and every fix's room (model/whatif.py options)."""
    try:
        return whatif.options(whatif.setup(_table(), hit_id, block))
    except whatif.WhatIfRefused as exc:
        raise _refuse(exc) from None


@router.post("")
def whatif_explore(request: WhatIfRequest) -> dict[str, Any]:
    """One fix at one size, PREDICTED (model/whatif.py explore). Nothing is logged or written."""
    try:
        s = whatif.setup(_table(), request.hit_ids, request.block)
        return whatif.explore(s, request.fix, share=request.share, size=request.size)
    except whatif.WhatIfRefused as exc:
        raise _refuse(exc) from None
