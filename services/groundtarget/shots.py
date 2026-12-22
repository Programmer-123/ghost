"""The wearer's shots from rallytrack's rows, sorted into blocks and pools, with what rallytrack says about each.
Owner: aryan.

rallytrack's JSON (io.read_rallytrack) has one row per shot (rallytrack/table.py COLUMNS). Here:

- Only the wearer's shots count (hitter == "wearer": the Apple Watch felt the hit). Shots by the other player and
  shots rallytrack could not give to anyone ("unknown") are counted and left out.
- A shot's clip is the start of its shot_id ("<clip>:r<rally>:s<shot>"); a block holds the shots of its clips
  (targets.py: the clips: list, by default the block's own name). A wearer shot in a clip no block names is counted
  and left out.
- Pools. A row labelled MEASURED is in the measured pool; a row labelled PREDICTED (rallytrack placed the bounce by
  sound or the flight model, or the court map is not a person's, the reason in why_predicted) is in the predicted
  pool, judged and counted on its own and never added to the measured share. On MOCK data every row says MOCK, so the
  pool follows rallytrack's rule for the bounce itself: a bounce seen on both sides (bounce_method "cusp") goes in the
  measured pool, any other (or none) in the predicted one, shown as PREDICTED (MOCK).
- Measures, from rallytrack's fields only, for "what your in-zone shots did differently":
  flight_s (t_bounce_s - t_hit_s), gap_s (t_hit_s - the previous shot's t_hit_s in the rally), ball_time_s (t_hit_s -
  the previous shot's t_bounce_s: how long after the incoming ball bounced you hit it), incoming_depth_m and
  incoming_fh_m (where the incoming ball bounced in your half: how far inside your baseline, and how far to your
  forehand side). A measure that leans on the previous shot is left empty unless that shot is in the measured pool,
  was hit by someone else and bounced in your half.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from groundtarget import court as ct
from groundtarget.targets import Plan

MEASURED, PREDICTED = "measured", "predicted"
MEASURES = ("flight_s", "gap_s", "ball_time_s", "incoming_depth_m", "incoming_fh_m")
# Each measure in plain words and the unit it is shown in.
WORDS = {"flight_s": ("time from your hit to its bounce", "s"),
         "gap_s": ("time from the other player's hit to yours", "s"),
         "ball_time_s": ("time from the incoming ball's bounce to your hit", "s"),
         "incoming_depth_m": ("how far inside your baseline the incoming ball bounced", "m"),
         "incoming_fh_m": ("how far to your forehand side the incoming ball bounced", "m")}


def _f(x: Any) -> float | None:
    if isinstance(x, bool) or x is None:
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def clip_of(shot_id: Any) -> str:
    """The clip a shot came from: shot_id up to its last ':r' (rallytrack writes '<clip>:r<rally>:s<shot>')."""
    s = str(shot_id)
    i = s.rfind(":r")
    return s[:i] if i > 0 else s


def pool(row: dict[str, Any]) -> str:
    """measured or predicted (module doc)."""
    label = row.get("label")
    if label == "MEASURED":
        return MEASURED
    if label == "MOCK":
        return MEASURED if row.get("bounce_method") == "cusp" else PREDICTED
    return PREDICTED


@dataclass
class Shot:
    row: dict[str, Any]
    block: str
    pool: str
    clip: str
    measures: dict[str, float | None] = field(default_factory=dict)

    @property
    def shot_id(self) -> str:
        return str(self.row.get("shot_id"))


def _measures(row: dict[str, Any], prev: dict[str, Any] | None, hand: str) -> dict[str, float | None]:
    out: dict[str, float | None] = {m: None for m in MEASURES}
    th, tb = _f(row.get("t_hit_s")), _f(row.get("t_bounce_s"))
    if th is not None and tb is not None and _f(row.get("landing_x_m")) is not None:
        out["flight_s"] = tb - th
    end = row.get("hit_end")
    if prev is None or th is None or end not in ct.ENDS or prev.get("hitter") == "wearer" or pool(prev) != MEASURED:
        return out
    tph, tpb = _f(prev.get("t_hit_s")), _f(prev.get("t_bounce_s"))
    if tph is not None and th > tph:
        out["gap_s"] = th - tph
    px, py = _f(prev.get("landing_x_m")), _f(prev.get("landing_y_m"))
    if px is None or py is None or tpb is None:
        return out
    side, from_base = ct.own_half(px, py, end)
    if not 0.0 <= from_base <= ct.NET_Y_M or not th > tpb:
        return out
    out["ball_time_s"] = th - tpb
    out["incoming_depth_m"] = from_base
    out["incoming_fh_m"] = side if hand == "right" else -side
    return out


def select(data: dict[str, Any], plan: Plan) -> dict[str, Any]:
    """The wearer's shots per block (in each block's clip and rally order) and the counts of what was left out."""
    rows = data["rows"]
    by_key = {(clip_of(r["shot_id"]), r.get("rally_id"), r.get("shot_in_rally")): r for r in rows}
    of_clip = plan.block_of_clip()
    blocks: dict[str, list[Shot]] = {b: [] for b in plan.zones}
    counts = {"rows": len(rows), "wearer": 0, "other": 0, "unknown": 0, "no_block": 0}
    no_block_clips: dict[str, int] = {}
    for r in rows:
        who = r.get("hitter")
        if who != "wearer":
            counts["other" if who == "other" else "unknown"] += 1
            continue
        counts["wearer"] += 1
        clip = clip_of(r["shot_id"])
        b = of_clip.get(clip)
        if b is None:
            counts["no_block"] += 1
            no_block_clips[clip] = no_block_clips.get(clip, 0) + 1
            continue
        k = r.get("shot_in_rally")
        prev = by_key.get((clip, r.get("rally_id"), k - 1)) if isinstance(k, int) else None
        blocks[b].append(Shot(r, b, pool(r), clip, _measures(r, prev, plan.hand)))
    for b in blocks:
        order = {c: i for i, c in enumerate(plan.zones[b].clips)}
        blocks[b].sort(key=lambda s: (order.get(s.clip, 0), s.row.get("rally_id") or 0,
                                      s.row.get("shot_in_rally") or 0))
    return {"blocks": blocks, "counts": counts, "no_block_clips": no_block_clips}


__all__ = ["MEASURED", "MEASURES", "PREDICTED", "Shot", "WORDS", "clip_of", "pool", "select"]
