"""The smallest fix and its PREDICTED ball, before the learned model exists: RULES, not learned.

Until Prompt 10's model is trained on the player's own hits, the agent's fix finder is the
hackathon coach: the fault rules in coach/faults.py plus simple aim and height physics, with
ball.py carrying the ball to the front wall. Everything it returns is marked "RULES, not
learned", and every change is a single change to one hit-table column.

Candidates
- Fault rules (faults.py, forehand) whose measurement means the same as a hit-table column.
  Today that is straight_arm on elbow_deg (the elbow at contact). The others read numbers
  the hit table does not have, or the same name measured at a different moment; they are
  listed under not_checked with the reason, never passed.
- The aim rule (physics/compare.py's TARGET hold): the change that puts the median launch
  direction on the line to the target, met by a shoulder turn held at contact or by meeting
  the ball further in front or further back (contact_forward, contact_back).
- The height rule: the change that puts the median hit at the target's height on the front
  wall, met by the racket face (close_face, open_face: the forearm's roll at contact).

PREDICTED ball for a change
- A change of Delta in the column turns the launch direction by side * k * Delta degrees
  (side = +1 for a right-hander: + is towards the forehand wall), with k from the ASSUMED
  models in AIM_MODELS, or tilts the launch angle by k * Delta degrees (ELEV_MODELS).
- The ball is flown from the session's hitting spot (contact height from the hit) with the
  hit's MEASURED launch speed and angles, once as hit and once changed. The change in wall
  point is added to the MEASURED wall point, so the model's own bias cancels.
- The range: k is ASSUMED, so it is varied by AIM_K_SPREAD either way; over several hits the
  range is the 10th to 90th percentile of every (hit, k) gain. Gain = how much closer to
  the target, in cm. A change is offered only when the low end is above zero.
- Sizes stay inside the player's own range (10th to 90th percentile of the column over the
  session's clean hits) when there are enough hits to know it.
"""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass
from typing import Any

import numpy as np

from coach.faults import NOT_GYRO_PEAK, THRESHOLDS, severity
from coach.hits import HitTable, finite, percentile
from physics.ball import _rk4, launch_direction
from physics.ghost import EDITS, FIXES
from physics.wrist_face import FACE_PER_ROLL_DEG

RULES_BASIS = "RULES, not learned"
STROKE = "forehand"  # scope: forehand straight drive only

# forearm_roll_deg grows as the forearm rolls over (pronates) from the block's calibration pose.
# For a forehand drive that tilts the racket face down (closes it). The measuring step must
# sign the column this way; if it is ever signed the other way, flip this one constant.
ROLL_CLOSES = +1.0

# fix -> (hit-table column it changes, sign of the column change for a positive size)
FIX_COLUMNS: dict[str, tuple[str | None, float]] = {
    "turn_shoulders_more": ("shoulder_turn_deg", +1.0),
    "turn_shoulders_less": ("shoulder_turn_deg", -1.0),
    "bend_elbow": ("elbow_deg", -1.0),  # bending the elbow lowers its angle (180 = straight)
    "straighten_elbow": ("elbow_deg", +1.0),
    "close_stance": ("stance_deg", -1.0),
    "firm_wrist": ("forearm_roll_deg", -ROLL_CLOSES),  # the hackathon's name for less roll (as open_face)
    "hold_wrist_cock": (None, 0.0),  # the hit table has no wrist-cock column
    "contact_forward": ("hand_vs_front_foot_m", +1.0),  # meet the ball further in front: fixes late contact
    "contact_back": ("hand_vs_front_foot_m", -1.0),  # let it come further back: fixes early contact
    "close_face": ("forearm_roll_deg", +ROLL_CLOSES),  # face tilted down: fixes an open face
    "open_face": ("forearm_roll_deg", -ROLL_CLOSES),  # face tilted up: fixes a closed face
}
assert set(FIX_COLUMNS) == set(FIXES), "every ghost fix needs a hit-table column (or None)"

# ASSUMED, not measured: degrees the launch direction turns per metre the contact point moves
# along the floor towards the front wall. The racket turns round the body as it swings (the hand's
# arc has a radius of about 0.7 m), so meeting the ball 10 cm further in front turns the face about
# 8 degrees further round, and the ball leaves along about 70% of that.
CONTACT_AIM_DEG_PER_M = 60.0

# column -> (k: degrees of aim per unit of the column, towards the forehand wall; basis)
AIM_MODELS: dict[str, tuple[float, str]] = {
    "shoulder_turn_deg": (
        1.0,
        "ASSUMED: the racket line turns with the trunk, so each degree of shoulder turn held at "
        "contact turns the aim one degree towards the forehand wall (physics/compare.py)",
    ),
    "hand_vs_front_foot_m": (
        -CONTACT_AIM_DEG_PER_M,
        f"ASSUMED: the racket turns round the body as it swings, so meeting the ball 10 cm further in "
        f"front turns the launch {CONTACT_AIM_DEG_PER_M / 10:g} degrees cross-court (away from the forehand "
        f"wall), and 10 cm further back turns it towards the forehand wall",
    ),
}
# column -> (k: degrees of launch angle per unit of the column, + = higher; basis)
ELEV_MODELS: dict[str, tuple[float, str]] = {
    "forearm_roll_deg": (
        -ROLL_CLOSES * FACE_PER_ROLL_DEG,
        f"ASSUMED face model: each degree the forearm rolls over at contact tilts a forehand's face down "
        f"and lowers the launch {FACE_PER_ROLL_DEG} degrees (the hackathon's face ratio, put on height: the "
        f"plan's Open and Closed blocks are face tilt); only the change in roll is used",
    ),
}
AIM_K_SPREAD = 0.5  # k is varied by +-50% for the range (aim and height alike): an assumption, not a measurement
# The smallest column change a rule bothers to offer, by unit.
MIN_RULE_CHANGE = {"deg": 0.5, "m": 0.01}

# Fault rules whose measurement is a hit-table column with the same meaning.
RULE_COLUMNS = {"elbow_at_contact_deg": "elbow_deg"}
NOT_CHECKED_WHY = {
    "early_wrist_snap": "the hit table has no wrist-uncock column",
    "over_rotation": "the rule reads the hips' turn range, which the hit table does not have",
    "under_rotation": "the rule reads the backswing shoulder turn; the hit table has the turn at contact",
    "stance_too_open": "the rule reads the feet spacing, which the hit table does not have",
    "rolled_wrist": "the watch roll in the hit table is timed at the racket sound; " + NOT_GYRO_PEAK,
}


class FixError(ValueError):
    """A change that cannot be simulated or logged (unknown fix, bad size, missing data)."""


@dataclass(frozen=True)
class Change:
    fix: str
    column: str
    sign: float
    size: float  # positive, in the column's unit

    @property
    def delta(self) -> float:
        return self.sign * self.size


def change_for(fix: str, size: float) -> Change:
    if fix not in FIX_COLUMNS:
        raise FixError(f"unknown fix {fix!r}; known fixes: {sorted(FIX_COLUMNS)}")
    column, sign = FIX_COLUMNS[fix]
    if column is None:
        raise FixError(f"{fix} changes nothing the hit table measures, so it cannot be simulated")
    size = float(size)
    limit = EDITS[FIXES[fix][0]]["max_abs"]
    if not (math.isfinite(size) and 0 < size <= limit):
        raise FixError(f"size must be above 0 and at most {limit:g} for {fix}, got {size:g}")
    return Change(fix=fix, column=column, sign=sign, size=size)


def side_of(table: HitTable) -> float:
    """+1 when + azimuth (towards the right wall) is towards the forehand wall."""
    return 1.0 if table.geometry.hand == "right" else -1.0


def contact_point(table: HitTable, row: dict[str, Any]) -> np.ndarray:
    p = table.geometry.contact.astype(float).copy()
    h = finite(row.get("contact_height_m"))
    if h is not None and 0.1 <= h <= 2.5:
        p[1] = h
    return p


def fly_to_front_wall(p0: np.ndarray, speed: float, elev: float, az: float, dt: float = 0.0005) -> np.ndarray:
    """Where the ball reaches the front wall (court xyz), ball.py's gravity-and-drag flight."""
    p, v, t = p0.astype(float).copy(), speed * launch_direction(elev, az), 0.0
    while t < 2.0:
        p1, v1 = _rk4(p, v, dt)
        if p1[2] <= 0.0:
            f = p[2] / (p[2] - p1[2]) if p[2] != p1[2] else 1.0
            return p + f * (p1 - p)
        p, v, t = p1, v1, t + dt
    raise FixError("the ball never reached the front wall")


def measured_wall_point(table: HitTable, row: dict[str, Any]) -> np.ndarray | None:
    wx, wy = finite(row.get("wall_x_m")), finite(row.get("wall_y_m"))
    if wx is None or wy is None:
        return None
    return np.array([table.geometry.x_from_forehand(wx), wy, 0.0])


def miss_m(table: HitTable, wall: np.ndarray) -> float:
    t = table.geometry.target
    return float(math.hypot(wall[0] - t[0], wall[1] - t[1]))


def ball_model(column: str) -> tuple[float, float, str] | None:
    """(degrees of aim per unit, degrees of launch angle per unit, basis) for a column, or None."""
    if column in AIM_MODELS:
        k, basis = AIM_MODELS[column]
        return k, 0.0, basis
    if column in ELEV_MODELS:
        k, basis = ELEV_MODELS[column]
        return 0.0, k, basis
    return None


def hit_prediction(table: HitTable, row: dict[str, Any], change: Change) -> dict[str, Any]:
    """PREDICTED wall point and gain for one hit and one change, at the low, middle and high k.

    Returns {"available": False, "why": ...} when there is no ball model for this change or
    the hit lacks a measured launch or wall point.
    """
    model = ball_model(change.column)
    if model is None:
        return {"available": False,
                "why": f"no ball model for {change.column} under {RULES_BASIS}; the learned model adds one"}
    speed, elev, az = (finite(row.get(c)) for c in ("speed_launch_mps", "launch_elev_deg", "launch_dir_deg"))
    wall = measured_wall_point(table, row)
    if speed is None or elev is None or az is None or wall is None:
        return {"available": False, "why": "this hit has no measured launch speed, angles or wall point"}
    k_aim, k_elev, basis = model
    p0 = contact_point(table, row)
    base = fly_to_front_wall(p0, speed, elev, az)
    miss_now = miss_m(table, wall)
    out: dict[str, Any] = {"available": True, "basis": basis, "miss_now_m": miss_now, "wall_now": wall,
                           "launch_dir_now_deg": az, "launch_elev_now_deg": elev}
    for name, scale in (("low_k", 1 - AIM_K_SPREAD), ("mid_k", 1.0), ("high_k", 1 + AIM_K_SPREAD)):
        az_new = az + side_of(table) * k_aim * scale * change.delta
        elev_new = elev + k_elev * scale * change.delta
        moved = fly_to_front_wall(p0, speed, elev_new, az_new) - base
        after = wall + moved
        out[name] = {"k": (k_aim or k_elev) * scale, "launch_dir_deg": az_new, "launch_elev_deg": elev_new,
                     "wall": after, "miss_m": miss_m(table, after),
                     "gain_cm": 100.0 * (miss_now - miss_m(table, after))}
    return out


def gain_summary(preds: list[dict[str, Any]]) -> dict[str, float] | None:
    """Middle, low and high gain (cm) over hits: the median at the middle k, and the 10th/90th
    percentile over every (hit, k). With one hit the range is the k sweep itself."""
    ok = [p for p in preds if p.get("available")]
    if not ok:
        return None
    mids = [p["mid_k"]["gain_cm"] for p in ok]
    every = sorted(p[k]["gain_cm"] for p in ok for k in ("low_k", "mid_k", "high_k"))
    if len(ok) == 1:
        lo, hi = every[0], every[-1]
    else:
        lo, hi = percentile(every, 10.0), percentile(every, 90.0)
    return {"mid": statistics.median(mids), "low": lo, "high": hi, "hits": len(ok)}


def capped_size(table: HitTable, rows: list[dict[str, Any]], column: str, sign: float, size: float,
                fix: str) -> tuple[float, bool, tuple[float, float] | None]:
    """(size, capped, own range): the size shrunk so the changed column stays in the player's own range."""
    limit = EDITS[FIXES[fix][0]]["max_abs"]
    size = min(size, limit)
    own = table.own_range(column)
    vals = [v for v in (finite(r.get(column)) for r in rows) if v is not None]
    if own is None or not vals:
        return size, False, own
    now = statistics.median(vals)
    room = (own[1] - now) if sign > 0 else (now - own[0])
    room = max(0.0, room)
    if size > room:
        return room, True, own
    return size, False, own


def _rules_candidates(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, str]]:
    found: dict[str, dict[str, Any]] = {}
    not_checked: dict[str, str] = {}
    from coach.faults import FAULTS  # noqa: PLC0415 - the fault library's text, read lazily

    for fault_id, rule in THRESHOLDS[STROKE].items():
        column = RULE_COLUMNS.get(rule["measurement"])
        if column is None or rule.get("disabled"):
            not_checked[fault_id] = NOT_CHECKED_WHY.get(fault_id, "its measurement is not in the hit table")
            continue
        fix = FAULTS[fault_id]["fix"]
        firing = []
        for r in rows:
            v = finite(r.get(column))
            if v is None or severity(v, rule) <= 0:
                continue
            lowers = rule["severe_at"] > rule["threshold"]
            firing.append((r, v, max(0.0, (v - rule["target"]) if lowers else (rule["target"] - v))))
        if not firing:
            continue
        found[fault_id] = {
            "fix": fix, "column": column,
            "source": f"fault rule {fault_id} (coach/faults.py, {rule['source']})",
            "size": statistics.median(a for _, _, a in firing),
            "fires_on": f"{len(firing)} of {len(rows)} hits",
            "rule": {"threshold": rule["threshold"], "target": rule["target"], "unit": "deg"},
        }
    return list(found.values()), not_checked


def _aim_error_deg(table: HitTable, row: dict[str, Any]) -> float | None:
    """Measured launch direction minus the direction that would reach the target, degrees."""
    az = finite(row.get("launch_dir_deg"))
    if az is None:
        return None
    p0 = contact_point(table, row)
    t = table.geometry.target
    az_target = math.degrees(math.atan2(t[0] - p0[0], p0[2]))
    return az - az_target


def _fix_for(column: str, delta: float, choices: tuple[str, ...]) -> str | None:
    """The fix among `choices` that moves `column` in the direction of `delta`."""
    want = 1.0 if delta > 0 else -1.0
    return next((f for f in choices if FIX_COLUMNS[f] == (column, want)), None)


def _aim_candidates(table: HitTable, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    errors = [e for e in (_aim_error_deg(table, r) for r in rows) if e is not None]
    if not errors:
        return []
    err = statistics.median(errors)
    side = side_of(table)
    out = []
    for column, fixes in (("shoulder_turn_deg", ("turn_shoulders_more", "turn_shoulders_less")),
                          ("hand_vs_front_foot_m", ("contact_forward", "contact_back"))):
        k0, _ = AIM_MODELS[column]
        delta = -err / (side * k0)  # the column change that cancels the median aim error
        fix = _fix_for(column, delta, fixes)
        if fix is None or abs(delta) < MIN_RULE_CHANGE[EDITS[FIXES[fix][0]]["unit"]]:
            continue
        out.append({
            "fix": fix, "column": column,
            "source": "aim rule: the change that puts the median launch direction on the line to the target",
            "size": abs(delta),
            "fires_on": f"{len(errors)} of {len(rows)} hits have a measured launch direction",
            "aim_error_deg": err,
        })
    return out


def _height_error_deg(table: HitTable, row: dict[str, Any]) -> float | None:
    """How many degrees too high this hit was launched to reach the target's height on the front
    wall (negative = too low): one Newton step on ball.py's flight from the measured launch."""
    speed, elev, az = (finite(row.get(c)) for c in ("speed_launch_mps", "launch_elev_deg", "launch_dir_deg"))
    wall = measured_wall_point(table, row)
    if speed is None or elev is None or az is None or wall is None:
        return None
    p0 = contact_point(table, row)
    try:
        slope = fly_to_front_wall(p0, speed, elev + 1.0, az)[1] - fly_to_front_wall(p0, speed, elev, az)[1]
    except FixError:
        return None
    if abs(slope) < 1e-6:
        return None
    return float((wall[1] - table.geometry.target[1]) / slope)


def _height_candidates(table: HitTable, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    errors = [e for e in (_height_error_deg(table, r) for r in rows) if e is not None]
    if not errors:
        return []
    err = statistics.median(errors)
    out = []
    for column, fixes in (("forearm_roll_deg", ("close_face", "open_face")),):
        k0, _ = ELEV_MODELS[column]
        delta = -err / k0  # the column change that cancels the median height error
        fix = _fix_for(column, delta, fixes)
        if fix is None or abs(delta) < MIN_RULE_CHANGE[EDITS[FIXES[fix][0]]["unit"]]:
            continue
        out.append({
            "fix": fix, "column": column,
            "source": "height rule: the racket-face change that puts the median hit at the target's height",
            "size": abs(delta),
            "fires_on": f"{len(errors)} of {len(rows)} hits have a measured launch and wall point",
            "height_error_deg": err,
        })
    return out


def smallest_fix(table: HitTable, rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Every single change the rules suggest for these hits, ranked by the low end of the gain."""
    rule_cands, not_checked = _rules_candidates(rows)
    cands = rule_cands + _aim_candidates(table, rows) + _height_candidates(table, rows)
    ranked = []
    for c in cands:
        column, sign = FIX_COLUMNS[c["fix"]]
        size, capped, own = capped_size(table, rows, column, sign, c["size"], c["fix"])
        c.update(size=size, capped_by_own_range=capped, own_range=own)
        if size <= 0:
            c["gain"] = None
            c["why_no_gain"] = "no room: the change would leave the player's own range"
        else:
            ch = Change(fix=c["fix"], column=column, sign=sign, size=size)
            preds = [hit_prediction(table, r, ch) for r in rows]
            c["gain"] = gain_summary(preds)
            if c["gain"] is None:
                c["why_no_gain"] = next((p["why"] for p in preds if not p.get("available")), "no prediction")
            else:
                c["basis"] = next(p["basis"] for p in preds if p.get("available"))
        c["clears_zero"] = bool(c["gain"] and c["gain"]["low"] > 0)
        ranked.append(c)
    ranked.sort(key=lambda c: (c["gain"] is None, -(c["gain"]["low"] if c["gain"] else 0.0)))
    best = next((c for c in ranked if c["clears_zero"]), None)
    return {"candidates": ranked, "recommended": best, "not_checked": not_checked}


def predict_change(table: HitTable, rows: list[dict[str, Any]], change: Change) -> dict[str, Any]:
    """The multi-hit PREDICTED gain for one change (what log_prediction writes down)."""
    preds = [hit_prediction(table, r, change) for r in rows]
    summary = gain_summary(preds)
    if summary is None:
        why = next((p["why"] for p in preds if not p.get("available")), "no prediction")
        raise FixError(f"no PREDICTED ball for {change.fix} on these hits: {why}")
    afters = [p["mid_k"] for p in preds if p.get("available")]
    return {
        "gain": summary,
        "basis": next(p["basis"] for p in preds if p.get("available")),
        "miss_now_m": statistics.mean(p["miss_now_m"] for p in preds if p.get("available")),
        "miss_after_m": statistics.mean(a["miss_m"] for a in afters),
        "column_now": statistics.median(v for v in (finite(r.get(change.column)) for r in rows) if v is not None)
        if any(finite(r.get(change.column)) is not None for r in rows) else None,
    }


__all__ = [
    "AIM_MODELS", "Change", "ELEV_MODELS", "FIX_COLUMNS", "FixError", "ROLL_CLOSES", "RULES_BASIS", "ball_model",
    "change_for", "hit_prediction", "predict_change", "smallest_fix",
]
