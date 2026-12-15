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

Shot types (added 15 Dec 2026): judge_shot judges one shot against its block's ShotTarget, part by part. The
front-wall box is judged as above. The floor zone is judged from the first bounce shotq read from bounces.json
(the bounce package's, read as data by shotq and written into labels.json's outcome: bounce_x_m from the forehand
side wall, bounce_y_m from the front wall, unc_x_m and unc_y_m at 2.5 sd per axis, bounce's own convention, used
as they are, as shotq does). Each axis's margin is the distance inside the zone's nearer edge (an edge that lies on
a wall sets no limit, because the ball cannot land beyond the wall; a bounce measured just outside a wall counts as
on it), and each axis passes, fails or is unsure by shotq's verdict rule. A part is IN when both its axes pass, a
MISS when either fails, TOO CLOSE TO CALL otherwise, and NOT MEASURED when its input is missing (no front-wall
point, no bounce found, no bounces.json).

How a shot counts when its target has both parts: IN needs both parts in. A shot with a part not measured is NOT
MEASURED and is never counted, whatever its other part did: counting it only when the other part missed would make
the zone look harder to hit than it is (the page says how many of them missed on the part that was measured).
Otherwise a miss on either part is a MISS, and a part too close to call with the other in makes the shot TOO CLOSE
TO CALL. A part the camera cannot see from the session's spot (coverage.py) is NOT SCORED for the whole block:
then the block is not judged as a whole, and its other part is tallied on its own, said to be that part alone.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from targetmode.targets import FLOOR, WALL, BlockTarget, FloorZone, ShotTarget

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


# ---- shot types (module doc) ------------------------------------------------------------------------------------

NOT_MEASURED, NOT_SCORED = "not_measured", "not_scored"
# Which way a shot missed a part, in a player's words. A wall miss across is said by the side wall it went towards
# (the straight drive's "wide" and "tight" would be wrong for a cross-court drive or a boast).
SHOT_WAYS = {"wall.high": "too high on the front wall", "wall.low": "too low on the front wall",
             "wall.forehand": "nearer your forehand side wall than the box",
             "wall.backhand": "nearer your backhand side wall than the box",
             "floor.short": "short of the floor zone (nearer the front wall)",
             "floor.long": "past the floor zone (deeper)",
             "floor.forehand": "nearer your forehand side wall than the floor zone",
             "floor.backhand": "nearer your backhand side wall than the floor zone"}
_WALL_WAYS = {("height", "high"): "high", ("height", "low"): "low", ("aim", "out from the target"): "backhand",
              ("aim", "in from the target"): "forehand"}
COURT_W_M, COURT_L_M = 6.40, 9.75


@dataclass
class PartJudged:
    """One part of one shot's target: its verdict, the ball's point on that plane, which way it missed."""
    part: str  # wall or floor
    verdict: str  # in, miss, unsure, not_measured, not_scored
    x_m: float | None = None  # across, from the forehand side wall
    y_m: float | None = None  # wall: height; floor: from the front wall
    label: str | None = None  # the input's label (MEASURED, PREDICTED or MOCK)
    ways: list[str] = field(default_factory=list)  # for a miss: "wall.low", "floor.short", ...
    why: str = ""  # for not measured or not scored
    score: float | None = None  # the worst axis's margin over its half size (1 is the centre, 0 the edge)


@dataclass
class ShotJudged:
    hit_id: str
    zone: str  # in, miss, unsure, not_measured, not_scored
    parts: dict[str, PartJudged] = field(default_factory=dict)
    ways: list[str] = field(default_factory=list)
    why: str = ""

    @property
    def label(self) -> str | None:
        """The worst label of the parts that were measured (MOCK, then PREDICTED, then MEASURED)."""
        seen = {str(p.label).upper() for p in self.parts.values() if p.label}
        for lab in ("MOCK", "PREDICTED", "MEASURED"):
            if lab in seen:
                return lab
        return None

    @property
    def score(self) -> float | None:
        s = [p.score for p in self.parts.values() if p.score is not None]
        return min(s) if s else None


def _part(verdicts: list[str]) -> str:
    return IN if all(v == "pass" for v in verdicts) else MISS if "fail" in verdicts else UNSURE


def judge_wall(shot: dict[str, Any], box: BlockTarget, rule: dict[str, Any]) -> PartJudged:
    """The front-wall part: shotq's height and aim against the box (components above)."""
    o = shot.get("outcome") or {}
    pj = PartJudged(WALL, NOT_MEASURED, _f(o.get("wall_x_m")), _f(o.get("wall_y_m")),
                    o.get("wall_label") or shot.get("data_label"))
    comps = components(shot, box, rule)
    if not comps:
        pj.why = str(o.get("wall_why") or "no front-wall point")
        return pj
    pj.verdict = _part([comps[k]["verdict"] for k in ("height", "aim")])
    if pj.verdict == MISS:
        pj.ways = [f"wall.{_WALL_WAYS.get((k, str(comps[k]['fault'])), k)}" for k in ("height", "aim")
                   if comps[k]["verdict"] == "fail"]
    m_h, m_a = _f(comps["height"].get("margin_m")), _f(comps["aim"].get("margin_m"))
    if m_h is not None and m_a is not None:
        pj.score = min(m_h / box.half_height_m, m_a / box.half_width_m)
    return pj


def floor_margins(x: float, z: float, zone: FloorZone) -> tuple[float, float]:
    """(across, along) margins of a bounce inside the zone (module doc): positive inside, an edge on a wall sets
    no limit, a bounce just outside a wall counts as on it."""
    x, z = min(max(x, 0.0), COURT_W_M), min(max(z, 0.0), COURT_L_M)
    lo_x = x - zone.x_lo if zone.x_lo > 0.0 else math.inf
    hi_x = zone.x_hi - x if zone.x_hi < COURT_W_M else math.inf
    lo_z = z - zone.z_lo if zone.z_lo > 0.0 else math.inf
    hi_z = zone.z_hi - z if zone.z_hi < COURT_L_M else math.inf
    return min(lo_x, hi_x), min(lo_z, hi_z)


def judge_floor(shot: dict[str, Any], zone: FloorZone) -> PartJudged:
    """The floor part: the first bounce in shotq's outcome (from bounces.json) against the zone."""
    o = shot.get("outcome") or {}
    bx, by = _f(o.get("bounce_x_m")), _f(o.get("bounce_y_m"))
    ux, uy = _f(o.get("bounce_unc_x_m")), _f(o.get("bounce_unc_y_m"))
    pj = PartJudged(FLOOR, NOT_MEASURED, bx, by, o.get("bounce_label"))
    if bx is None or by is None:
        pj.why = str(o.get("bounce_why") or "no floor bounce found")
        return pj
    if ux is None or uy is None or ux <= 0 or uy <= 0:
        pj.why = "the bounce has no usable uncertainty"
        return pj
    m_x, m_z = floor_margins(bx, by, zone)
    v_x, v_z = verdict(m_x, ux), verdict(m_z, uy)
    pj.verdict = _part([v_x, v_z])
    if pj.verdict == MISS:
        if v_z == "fail":
            pj.ways.append("floor.short" if by < zone.z_lo else "floor.long")
        if v_x == "fail":
            pj.ways.append("floor.forehand" if bx < zone.x_lo else "floor.backhand")
    s = min(m_x / zone.half_width_m, m_z / zone.half_length_m)
    pj.score = s if math.isfinite(s) else None
    return pj


def judge_shot(shot: dict[str, Any], st: ShotTarget, rule: dict[str, Any],
               not_scored: dict[str, str] | None = None) -> ShotJudged:
    """One shot against its block's shot target (module doc). not_scored: part to why, for a part the camera
    cannot see from the session's spot."""
    not_scored = not_scored or {}
    sj = ShotJudged(str(shot.get("hit_id")), NOT_MEASURED)
    for part in st.parts:
        if part in not_scored:
            sj.parts[part] = PartJudged(part, NOT_SCORED, why=not_scored[part])
        elif part == WALL and st.wall is not None:
            sj.parts[part] = judge_wall(shot, st.wall, rule)
        elif part == FLOOR and st.floor is not None:
            sj.parts[part] = judge_floor(shot, st.floor)
    vs = [p.verdict for p in sj.parts.values()]
    if NOT_SCORED in vs:
        sj.zone = NOT_SCORED
        sj.why = "; ".join(p.why for p in sj.parts.values() if p.verdict == NOT_SCORED)
    elif NOT_MEASURED in vs:
        sj.zone = NOT_MEASURED
        sj.why = "; ".join(p.why for p in sj.parts.values() if p.verdict == NOT_MEASURED)
    elif MISS in vs:
        sj.zone = MISS
        sj.ways = [w for p in sj.parts.values() for w in p.ways]
    elif all(v == IN for v in vs):
        sj.zone = IN
    else:
        sj.zone = UNSURE
    return sj


def judge_shots(labels: dict[str, Any], st: ShotTarget, hit_ids: list[str] | None = None,
                not_scored: dict[str, str] | None = None) -> list[ShotJudged]:
    """Every shot in shotq's labels (those in hit_ids, when given) judged against the block's shot target. When the
    target has a front-wall box, the labels must have been made against its centre."""
    if st.wall is not None:
        check_target(labels, st.wall)
    keep = None if hit_ids is None else set(hit_ids)
    rule = labels.get("rule") or {}
    return [judge_shot(s, st, rule, not_scored) for s in labels.get("shots") or []
            if isinstance(s, dict) and (keep is None or str(s.get("hit_id")) in keep)]


def tally_shots(judged: list[ShotJudged]) -> dict[str, Any]:
    """Counts by combined verdict and by part, which ways the misses went (a shot missing two ways counts in both),
    why shots were not measured, and how many not-measured shots missed on the part that was measured."""
    zones = Counter(j.zone for j in judged)
    ways = Counter(w for j in judged if j.zone == MISS for w in j.ways)
    parts: dict[str, dict[str, Any]] = {}
    for part in (WALL, FLOOR):
        ps = [j.parts[part] for j in judged if part in j.parts]
        if not ps:
            continue
        c = Counter(p.verdict for p in ps)
        parts[part] = {"in": c[IN], "miss": c[MISS], "unsure": c[UNSURE], "not_measured": c[NOT_MEASURED],
                       "not_scored": c[NOT_SCORED], "with": c[IN] + c[MISS] + c[UNSURE],
                       "ways": dict(Counter(w for p in ps if p.verdict == MISS for w in p.ways).most_common()),
                       "why": dict(Counter(p.why for p in ps if p.verdict == NOT_MEASURED).most_common())}
    nm_missed = sum(1 for j in judged if j.zone == NOT_MEASURED and any(p.verdict == MISS for p in j.parts.values()))
    return {"in": zones[IN], "miss": zones[MISS], "unsure": zones[UNSURE], "not_measured": zones[NOT_MEASURED],
            "not_scored": zones[NOT_SCORED], "with_all": zones[IN] + zones[MISS] + zones[UNSURE],
            "ways": dict(ways.most_common()), "parts": parts, "nm_missed": nm_missed}


__all__ = ["DIRECTION_WORDS", "IN", "Judged", "MISS", "NOT_MEASURED", "NOT_SCORED", "NO_WALL", "PartJudged",
           "SHOT_WAYS", "ShotJudged", "UNSURE", "ZoneError", "check_target", "components", "floor_margins", "judge",
           "judge_block", "judge_floor", "judge_shot", "judge_shots", "judge_wall", "recompute", "tally",
           "tally_shots", "verdict"]
