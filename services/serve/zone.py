"""Each serve in its block's zone, or not, judged from the serve table with the landing's own uncertainty.
Owner: aryan.

Read from a serve table row (table.py): the landing in box coordinates (landing_side_m, + wide, and
landing_depth_m, beyond the net) and its one-sigma uncertainty along court x and y (landing_sd_x_m,
landing_sd_y_m: the homography's jittered refits, the bounce click and the frame timing). Along each axis of the
zone the margin is the distance inside the zone's nearer edge (negative outside), and the verdict is shotq's rule
with CLOSE_K sigma: pass when margin >= CLOSE_K x SD, fail when margin <= -CLOSE_K x SD, else unsure. CLOSE_K is
the table's own close-call width (court.close_to_line, k = 2: "within 2 sigma of a line").

- IN: both axes pass.
- MISS: either fails, or the serve is called net (in_out net). Which way: long (deeper than the zone), short
  (nearer the net than it), net, wide (towards the sideline), inside (too far in, towards the centre line but on
  the right side of it) or wrong box (past the centre line into the other box). A miss long and wide counts in
  both.
- TOO CLOSE TO CALL: neither fails but one is unsure: it could be either within its own uncertainty, so it is never
  counted in the zone (and never as a miss).
- NO BOUNCE: no landing and not called net; nothing to judge.

The landing's uncertainty assumes a click where the ball meets the court. A click on the ball in the air puts the
landing LONG (docs/frontier/SERVE.md, L4), which no SD covers: a steady run of long misses is worth a damp-ball
check (python -m serve check) before it is read as the serve.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from serve import court as ct
from serve.targets import Zone

CLOSE_K = 2.0  # sigma, as the table's close_call (court.close_to_line's default k)
IN, MISS, UNSURE, NO_BOUNCE = "in", "miss", "unsure", "no_bounce"
DIRECTIONS = ("long", "short", "net", "wide", "inside", "wrong_box")
DIRECTION_WORDS = {"long": "long (deeper than the zone)", "short": "short (nearer the net than the zone)",
                   "net": "into the net", "wide": "too wide (towards the sideline)",
                   "inside": "too far in (towards the centre line)",
                   "wrong_box": "into the wrong box (past the centre line)"}


@dataclass
class Judged:
    serve_id: str
    zone: str  # in, miss, unsure, no_bounce
    side_m: float | None = None
    depth_m: float | None = None
    directions: list[str] = field(default_factory=list)
    in_box: bool | None = None  # the table's in_out: in the service box (lines in)
    type: str | None = None
    why: str = ""


def _f(x: Any) -> float | None:
    if isinstance(x, bool) or x is None:
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def verdict(margin: float, unc: float) -> str:
    """shotq's verdict rule, with unc = CLOSE_K x SD."""
    return "pass" if margin >= unc else "fail" if margin <= -unc else "unsure"


def margins(side_m: float, depth_m: float, z: Zone) -> tuple[float, float]:
    """(across, along): how far inside the zone's nearer edge the landing is on each axis (negative: outside)."""
    return min(side_m - z.side_lo, z.side_hi - side_m), min(depth_m - z.depth_lo, z.depth_hi - depth_m)


def judge(row: dict[str, Any], z: Zone, k: float = CLOSE_K) -> Judged:
    j = Judged(str(row.get("serve_id")), NO_BOUNCE, _f(row.get("landing_side_m")), _f(row.get("landing_depth_m")),
               type=row.get("type"))
    io_ = row.get("in_out")
    j.in_box = None if io_ not in ("in", "out", "net") else io_ == "in"
    if io_ == "net":
        j.zone, j.directions = MISS, ["net"]
        return j
    if j.side_m is None or j.depth_m is None:
        j.why = (row.get("missing") or {}).get("landing_x_m") or "no bounce marked"
        return j
    sd_x, sd_y = _f(row.get("landing_sd_x_m")) or 0.0, _f(row.get("landing_sd_y_m")) or 0.0
    m_side, m_depth = margins(j.side_m, j.depth_m, z)
    v_side, v_depth = verdict(m_side, k * sd_x), verdict(m_depth, k * sd_y)
    if v_side == v_depth == "pass":
        j.zone = IN
    elif "fail" in (v_side, v_depth):
        j.zone = MISS
        if v_depth == "fail":
            j.directions.append("long" if j.depth_m > z.depth_hi else "short")
        if v_side == "fail":
            if j.side_m > z.side_hi:
                j.directions.append("wide")
            else:
                j.directions.append("wrong_box" if j.side_m < -ct.CENTRE_LINE_HALF_M else "inside")
    else:
        j.zone = UNSURE
    return j


def judge_rows(rows: list[dict[str, Any]], z: Zone) -> list[Judged]:
    return [judge(r, z) for r in rows]


def tally(judged: list[Judged]) -> dict[str, Any]:
    """Counts by verdict, how many misses went each way (most first), and the misses still in the service box."""
    zones = Counter(j.zone for j in judged)
    ways = Counter(d for j in judged if j.zone == MISS for d in j.directions)
    return {"in": zones[IN], "miss": zones[MISS], "unsure": zones[UNSURE], "no_bounce": zones[NO_BOUNCE],
            "judged": zones[IN] + zones[MISS] + zones[UNSURE], "ways": dict(ways.most_common()),
            "miss_in_box": sum(1 for j in judged if j.zone == MISS and j.in_box)}


__all__ = ["CLOSE_K", "DIRECTIONS", "DIRECTION_WORDS", "IN", "Judged", "MISS", "NO_BOUNCE", "UNSURE", "judge",
           "judge_rows", "margins", "tally", "verdict"]
