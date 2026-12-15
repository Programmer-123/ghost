"""Each delivery in its block's zone, or not: in, a miss (and which way), too close to call, no pitching point.
Owner: aryan.

The rule is shotq's verdict rule (services/shotq/rule.py, read, not imported) on two components, as targetmode.zone
uses it on the squash front wall:

- length: margin = the smaller of (length - length_from_m) and (length_to_m - length), positive inside the band;
- line:   margin = the smaller of (off - line_from_m) and (line_to_m - off), with off to that block's batter's off
          side.

Each has an uncertainty u = UNC_K_SD times the pitching point's SD along that axis (deliveries.py). A component
PASSES when margin >= u, FAILS when margin <= -u, and is UNSURE in between. A delivery is IN when both pass, a MISS
when either fails, TOO CLOSE TO CALL when neither fails but one is unsure (it could flip within its own
uncertainty): never counted as a hit. A delivery with no pitching point (a full toss, not seen, or no calibration)
is NO PITCH POINT, never judged.

Which way a miss went: too full (pitched nearer the batter than the band), too short; to the off side of the zone it
is "wide of off" when it pitched outside the off stump, else "off side of the zone"; to the leg side it is "down
leg" when it pitched outside the leg stump, else "leg side of the zone" (a ball on the stumps that missed a zone
outside off is not down leg). A miss both short and wide counts in both.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from bowltarget import pitch as pt
from bowltarget.targets import BlockTarget

UNC_K_SD = 2.0  # ASSUMED, set before any session: a component is called only beyond two SDs of its edge
IN, MISS, UNSURE, NO_PITCH = "in", "miss", "unsure", "no_pitch"
DIRECTION_WORDS = {"full": "too full", "short": "too short", "wide_off": "wide of off",
                   "off_side": "to the off side of the zone", "down_leg": "down leg",
                   "leg_side": "to the leg side of the zone"}
ZONE_WORDS = {IN: "in the zone", MISS: "a miss", UNSURE: "too close to call", NO_PITCH: "no pitching point"}


@dataclass
class Judged:
    delivery_id: str
    zone: str
    length_m: float | None = None
    off_m: float | None = None
    x_m: float | None = None
    directions: list[str] = field(default_factory=list)
    margins: dict[str, float] = field(default_factory=dict)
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
    """shotq's verdict rule."""
    return "pass" if margin >= unc else "fail" if margin <= -unc else "unsure"


def judge(row: dict[str, Any], t: BlockTarget, k_sd: float = UNC_K_SD) -> Judged:
    y, off, x = _f(row.get("length_m")), _f(row.get("off_m")), _f(row.get("pitch_x_m"))
    sy, sx = _f(row.get("sd_y_m")), _f(row.get("sd_x_m"))
    j = Judged(str(row.get("delivery_id")), NO_PITCH, y, off, x)
    if None in (y, off, sy, sx):
        miss = row.get("missing") or {}
        j.why = miss.get("length_m") or "no pitching point"
        return j
    if str(row.get("batter")) != t.batter:
        raise ValueError(f"delivery {j.delivery_id}: its off side is a {row.get('batter')}-hand batter's but block "
                         f"{t.block} is bowled to a {t.batter}-hand batter")
    m_len = min(y - t.length_from_m, t.length_to_m - y)
    m_line = min(off - t.line_from_m, t.line_to_m - off)
    v_len, v_line = verdict(m_len, k_sd * sy), verdict(m_line, k_sd * sx)
    j.margins = {"length_m": m_len, "line_m": m_line, "unc_length_m": k_sd * sy, "unc_line_m": k_sd * sx}
    if v_len == v_line == "pass":
        j.zone = IN
    elif "fail" in (v_len, v_line):
        j.zone = MISS
        if v_len == "fail":
            j.directions.append("full" if y < t.length_from_m else "short")
        if v_line == "fail":
            if off > t.line_to_m:
                j.directions.append("wide_off" if off > pt.WICKET_HALF_M else "off_side")
            else:
                j.directions.append("down_leg" if off < -pt.WICKET_HALF_M else "leg_side")
    else:
        j.zone = UNSURE
    return j


def judge_block(rows: list[dict[str, Any]], t: BlockTarget) -> list[Judged]:
    """Every delivery of the block (rows of the delivery table) judged against its zone."""
    return [judge(r, t) for r in rows if r.get("block") == t.block]


def tally(judged: list[Judged]) -> dict[str, Any]:
    """Counts by zone, and how many misses went each way."""
    zones = Counter(j.zone for j in judged)
    ways = Counter(d for j in judged if j.zone == MISS for d in j.directions)
    order = [w for w in DIRECTION_WORDS if w in ways]
    return {"in": zones[IN], "miss": zones[MISS], "unsure": zones[UNSURE], "no_pitch": zones[NO_PITCH],
            "judged": zones[IN] + zones[MISS] + zones[UNSURE], "ways": {w: ways[w] for w in order}}


__all__ = ["DIRECTION_WORDS", "IN", "Judged", "MISS", "NO_PITCH", "UNC_K_SD", "UNSURE", "ZONE_WORDS", "judge",
           "judge_block", "tally", "verdict"]
