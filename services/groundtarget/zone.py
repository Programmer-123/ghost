"""Each groundstroke in its block's zone, or not, judged with the landing's own uncertainty. Owner: aryan.

The rule is serve's (services/serve/zone.py), copied with credit because serve keeps importers out: `verdict` and
`margins` are serve's word for word, and so is CLOSE_K (tests/test_zone.py checks them against serve's text). Along
each axis of the zone the margin is the distance inside the zone's nearer edge (negative outside), with the landing
in the hitter's frame (court.py) and its one-SD uncertainty from rallytrack's row (landing_sd_x_m across,
landing_sd_y_m along; the frame only flips signs, so they carry over). A component passes when margin >= CLOSE_K x SD,
fails when margin <= -CLOSE_K x SD, and is unsure in between: rallytrack's own in / out / unsure rule at 2 SD.

- IN: both axes pass.
- MISS: either fails, or rallytrack calls the ball into the net. Which way: long (deeper than the zone), short
  (nearer the net), wide (beyond the zone's edge towards the nearer sideline), inside (towards the middle), or for a
  zone on the middle of the court to your left or right. A miss long and wide counts in both.
- TOO CLOSE TO CALL: neither fails but one is unsure: never counted in the zone, never a miss.
- NO BOUNCE: no landing and not into the net (left the frame, not seen): nothing to judge.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from groundtarget import court as ct
from groundtarget.targets import Zone

CLOSE_K = 2.0  # sigma, as the table's close_call (court.close_to_line's default k)
IN, MISS, UNSURE, NO_BOUNCE = "in", "miss", "unsure", "no_bounce"
DIRECTIONS = ("long", "short", "net", "wide", "inside", "left", "right")
DIRECTION_WORDS = {"long": "long (deeper than the zone)", "short": "short (nearer the net than the zone)",
                   "net": "into the net", "wide": "wide (towards the sideline)",
                   "inside": "inside (towards the middle)", "left": "to your left of the zone",
                   "right": "to your right of the zone"}
ZONE_WORDS = {IN: "in the zone", MISS: "a miss", UNSURE: "too close to call", NO_BOUNCE: "no bounce"}


@dataclass
class Judged:
    shot_id: str
    zone: str  # in, miss, unsure, no_bounce
    side_m: float | None = None
    depth_m: float | None = None
    directions: list[str] = field(default_factory=list)
    out: bool = False  # rallytrack called the ball out of the singles court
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


def _side_way(side_m: float, z: Zone) -> str:
    mid = z.middle[0]
    if abs(mid) < 0.25:
        return "right" if side_m > z.side_hi else "left"
    outward = side_m > z.side_hi if mid > 0 else side_m < z.side_lo
    return "wide" if outward else "inside"


def judge(row: dict[str, Any], z: Zone, k: float = CLOSE_K) -> Judged:
    """One rallytrack row against its block's zone (module doc)."""
    j = Judged(str(row.get("shot_id")), NO_BOUNCE)
    if row.get("in_out") == "net":
        j.zone, j.directions = MISS, ["net"]
        return j
    x, y, end = _f(row.get("landing_x_m")), _f(row.get("landing_y_m")), row.get("hit_end")
    if x is None or y is None:
        j.why = (row.get("missing") or {}).get("landing_x_m") or "no first bounce"
        return j
    if end not in ct.ENDS:
        j.why = "rallytrack does not say which end the shot was hit from"
        return j
    j.side_m, j.depth_m = ct.to_frame(x, y, end)
    j.out = row.get("in_out") == "out"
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
            j.directions.append(_side_way(j.side_m, z))
    else:
        j.zone = UNSURE
    return j


def tally(judged: list[Judged]) -> dict[str, Any]:
    """Counts by verdict, how many misses went each way (in DIRECTIONS order), and the misses rallytrack called out."""
    zones = Counter(j.zone for j in judged)
    ways = Counter(d for j in judged if j.zone == MISS for d in j.directions)
    return {"in": zones[IN], "miss": zones[MISS], "unsure": zones[UNSURE], "no_bounce": zones[NO_BOUNCE],
            "judged": zones[IN] + zones[MISS] + zones[UNSURE], "ways": {w: ways[w] for w in DIRECTIONS if ways[w]},
            "out": sum(1 for j in judged if j.zone == MISS and j.out)}


__all__ = ["CLOSE_K", "DIRECTIONS", "DIRECTION_WORDS", "IN", "Judged", "MISS", "NO_BOUNCE", "UNSURE", "ZONE_WORDS",
           "judge", "margins", "tally", "verdict"]
