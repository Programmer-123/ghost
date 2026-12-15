"""Each drive in its block's target zone, or not: shotq's zone rule, read from shotq's labels. Owner: aryan.

shotq labels each drive against one target (python -m shotq label, run per block with the block's target). Its
front-wall components are the zone: a drive is IN when height and aim both pass, a MISS when either fails, and
TOO CLOSE TO CALL when neither fails but one is unsure (it could flip within its own uncertainty). A drive with no
front-wall point is NO WALL POINT. Nothing here measures: shotq's labels.json is read as data, never imported.

For shotq's standard box the verdicts are shotq's, unchanged. For a box of another size (half_width_m or
half_height_m in targets:) the margins are worked out again by shotq's own arithmetic (shotq/rule.py components):
aim margin = half width - |wall_x - target_x|, height margin = min(half height - |wall_y - target_y|,
wall_y - (tin top + tin clearance)), with the tin numbers from labels.json's rule and shotq's own uncertainty for
each component, and the same verdict rule (pass when margin >= unc, fail when margin <= -unc, else unsure).
tests/test_zone.py checks that this arithmetic gives shotq's own margins on the standard box.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from targetmode.targets import BlockTarget

IN, MISS, UNSURE, NO_WALL = "in", "miss", "unsure", "no_wall"
# Which way a miss went, in a player's words (shotq's fault words: x is from the forehand side wall).
DIRECTIONS = {("height", "high"): "high", ("height", "low"): "low", ("aim", "out from the target"): "wide",
              ("aim", "in from the target"): "tight"}
DIRECTION_WORDS = {"high": "too high", "low": "too low", "wide": "wide, out towards the middle",
                   "tight": "too close to the side wall"}
SAME_TARGET_M = 1e-6


class ZoneError(ValueError):
    """shotq's labels were made against another target than the block's."""


@dataclass
class Judged:
    hit_id: str
    zone: str  # in, miss, unsure, no_wall
    wall_x_m: float | None = None
    wall_y_m: float | None = None
    wall_label: str | None = None
    directions: list[str] = field(default_factory=list)  # for a miss: high, low, wide, tight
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


def check_target(labels: dict[str, Any], target: BlockTarget) -> None:
    """labels.json must have been made against this block's target."""
    tg = labels.get("target") or {}
    x, y = _f(tg.get("from_forehand_wall_m")), _f(tg.get("height_m"))
    if x is None or y is None or abs(x - target.x_m) > SAME_TARGET_M or abs(y - target.y_m) > SAME_TARGET_M:
        raise ZoneError(f"shotq's labels are for the target {tg}, not block {target.block}'s "
                        f"({target.x_m}, {target.y_m})")


def components(shot: dict[str, Any], target: BlockTarget, rule: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """height and aim for one shot against the block's box: shotq's, or worked out again for another box."""
    parts = {str(c.get("name")): c for c in shot.get("components") or [] if isinstance(c, dict)}
    if not all(k in parts for k in ("height", "aim")):
        return {}
    tol_ok = (math.isclose(_f(rule.get("wall_x_tol_m")) or -1, target.half_width_m)
              and math.isclose(_f(rule.get("height_tol_m")) or -1, target.half_height_m))
    if target.standard_box and tol_ok:
        return {k: {"margin_m": parts[k].get("margin_m"), "unc_m": parts[k].get("unc_m"),
                    "verdict": parts[k].get("verdict"), "fault": parts[k].get("fault") or ""}
                for k in ("height", "aim")}
    return recompute(shot, target, rule, parts)


def recompute(shot: dict[str, Any], target: BlockTarget, rule: dict[str, Any],
              parts: dict[str, Any] | None = None) -> dict[str, dict[str, Any]]:
    """height and aim worked out again for the block's box by shotq's arithmetic (module doc)."""
    if parts is None:
        parts = {str(c.get("name")): c for c in shot.get("components") or [] if isinstance(c, dict)}
    if not all(k in parts for k in ("height", "aim")):
        return {}
    o = shot.get("outcome") or {}
    wx, wy = _f(o.get("wall_x_m")), _f(o.get("wall_y_m"))
    tin, clear = _f(rule.get("tin_top_m")), _f(rule.get("tin_clear_m"))
    uh, ua = _f(parts["height"].get("unc_m")), _f(parts["aim"].get("unc_m"))
    if None in (wx, wy, tin, clear, uh, ua):
        return {}
    dx, dy = wx - target.x_m, wy - target.y_m
    m_a = target.half_width_m - abs(dx)
    m_h = min(target.half_height_m - abs(dy), wy - (tin + clear))
    v_a, v_h = verdict(m_a, ua), verdict(m_h, uh)
    return {"height": {"margin_m": m_h, "unc_m": uh, "verdict": v_h, "fault": ("high" if dy > 0 else "low")
                       if v_h != "pass" else ""},
            "aim": {"margin_m": m_a, "unc_m": ua, "verdict": v_a,
                    "fault": ("out from the target" if dx > 0 else "in from the target") if v_a != "pass" else ""}}


def judge(shot: dict[str, Any], target: BlockTarget, rule: dict[str, Any]) -> Judged:
    o = shot.get("outcome") or {}
    j = Judged(str(shot.get("hit_id")), NO_WALL, _f(o.get("wall_x_m")), _f(o.get("wall_y_m")),
               o.get("wall_label") or shot.get("data_label"))
    comps = components(shot, target, rule)
    if not comps:
        j.why = o.get("wall_why") or shot.get("why") or "no front-wall point"
        return j
    vs = [comps[k]["verdict"] for k in ("height", "aim")]
    if all(v == "pass" for v in vs):
        j.zone = IN
    elif "fail" in vs:
        j.zone = MISS
        j.directions = [DIRECTIONS.get((k, str(comps[k]["fault"])), k) for k in ("height", "aim")
                        if comps[k]["verdict"] == "fail"]
    else:
        j.zone = UNSURE
    return j


def judge_block(labels: dict[str, Any], target: BlockTarget, hit_ids: list[str] | None = None) -> list[Judged]:
    """Every shot in shotq's labels (those in hit_ids, when given) judged against the block's box."""
    check_target(labels, target)
    keep = None if hit_ids is None else set(hit_ids)
    rule = labels.get("rule") or {}
    return [judge(s, target, rule) for s in labels.get("shots") or []
            if isinstance(s, dict) and (keep is None or str(s.get("hit_id")) in keep)]


def tally(judged: list[Judged]) -> dict[str, Any]:
    """Counts by zone, and how many misses went each way (a miss both high and wide counts in both)."""
    zones = Counter(j.zone for j in judged)
    ways = Counter(d for j in judged if j.zone == MISS for d in j.directions)
    return {"in": zones[IN], "miss": zones[MISS], "unsure": zones[UNSURE], "no_wall": zones[NO_WALL],
            "with_wall": zones[IN] + zones[MISS] + zones[UNSURE], "ways": dict(ways.most_common())}


__all__ = ["DIRECTION_WORDS", "IN", "Judged", "MISS", "NO_WALL", "UNSURE", "ZoneError", "check_target",
           "components", "judge", "recompute", "judge_block", "tally", "verdict"]
