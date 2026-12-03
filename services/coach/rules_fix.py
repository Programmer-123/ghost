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
- The change-from-Normal rule (with a baseline, coach/baseline.py): a body column whose median
  over these hits is DEVIATION_Z or more of the player's Normal spreads from their Normal median
  has changed, and the change that moves it back to the Normal median is offered. The blind
  trial asks the coach to name what changed, so a backed change from Normal ranks first.

PREDICTED ball for a change
- A change of Delta in the column turns the launch direction by side * k * Delta degrees
  (side = +1 for a right-hander: + is towards the forehand wall), with k from the ASSUMED
  models in AIM_MODELS, or tilts the launch angle by k * Delta degrees (ELEV_MODELS).
- The ball is flown from the hit's own contact point (contact_x_m, contact_z_m and
  contact_height_m; the session's hitting spot for any that is missing) with the hit's
  MEASURED launch speed and angles, once as hit and once changed. The change in wall point is
  added to the MEASURED wall point, so the model's own bias cancels.
- The range: k is ASSUMED, so it is varied by AIM_K_SPREAD either way. Over several hits the
  middle is the median gain at the middle k, the high end is the 90th percentile of every
  (hit, k) gain, and the low end is the lowest of the three mean gains: the mean over the hits
  at the low k, at the middle k and at the high k (GAIN_LOW_END, changed on 3 Dec 2026 before
  any counted data; the H5 point below says why). Gain = how much closer to
  the target, in cm.
- The height model's k is never FITTED: the slope scripts/physics_check.py fits on the data days
  is reported only (docs/showcase/CLAIMS.md C2). The functions below still take a `height` lock
  (coach/height_lock.py), left in place until after the showcase. It changes nothing: since
  3 Dec 2026 height_lock.fitted() answers None for every lock, so k stays the ASSUMED one with
  its AIM_K_SPREAD range, whatever a lock or a lock file says.
- What a retest can see (audit H5): two 5-ball means differ from noise alone by the standard
  error sqrt(1/n_before + 1/5) times one ball's miss spread (the baseline's, else ASSUMED). A
  change is backed only when the low end of its gain beats twice that, and its range for the
  retest (measured_range) widens the model's range by the noise of the balls, in quadrature.
  The retest compares two means, so the low end is the low end of the mean gain. Until 3 Dec it
  was the 10th percentile of single-hit gains. One hit's gain strays with that ball's own
  scatter, so that low end already held the scatter of the balls, and setting it against the
  standard error of the means counted the scatter twice.
- Two backed changes with the same low end (to the 0.1 cm the trial log keeps) can't be told
  apart by the ball. The aim rule's two always tie when neither is capped: the shoulder turn and
  the contact point are each sized to cancel the same aim error. The body tells them apart: the
  change whose own column sits further from the player's Normal, on the side the change moves it
  back from, goes first (TIES_BY_USUAL_SWING, added on 3 Dec 2026 before any counted data). The
  order in which the rules list their changes never picks between them when there is a Normal.
- A change is also refused when fewer than NEAR_K of the player's training drives lie near the
  changed swing (audit M7, coach/baseline.py).
- Sizes stay inside the player's own range: the baseline's frozen one (audit M8), else the
  10th to 90th percentile of the column over today's clean hits when there are enough of them.
"""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass
from typing import Any

import numpy as np

from coach.baseline import DETECT_SE, DEVIATION_Z, NEAR_K, Z80, Baseline, Noise, deviations, median_swing, noise_for
from coach.faults import NOT_GYRO_PEAK, THRESHOLDS, severity
from coach.height_lock import COLUMN as HEIGHT_COLUMN
from coach.height_lock import HeightLock
from coach.height_lock import fitted as fitted_height
from coach.hits import HitTable, finite, percentile
from coach.trial_design import RETEST_BALLS
from physics.ball import COURT_LENGTH_M, COURT_WIDTH_M, _rk4, launch_direction
from physics.ghost import EDITS, FIXES
from physics.wrist_face import FACE_PER_ROLL_DEG

RULES_BASIS = "RULES, not learned"
STROKE = "forehand"  # scope: forehand straight drive only

# +1: forearm_roll_deg grows as the face closes, the sign the SHOWCASE contract gives it
# (docs/showcase/SHOWCASE.md). If the contract's sign ever changes, flip this one constant.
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
        f"and lowers the launch {FACE_PER_ROLL_DEG} degrees (the hackathon's face ratio, put on height); only "
        f"the change in roll is used",
    ),
}
AIM_K_SPREAD = 0.5  # k is varied by +-50% for the range (aim and height alike): an assumption, not a measurement
K_NAMES = ("low_k", "mid_k", "high_k")  # the three k every change is flown at (hit_prediction's keys)

# Two rules changed on 3 Dec 2026, before any counted data (docs/showcase/DECISIONS.md). Each is one switch.
#
# The low end of a change's PREDICTED gain over several hits (audit H5):
#   "k_mean"     the lowest of the three mean gains over the hits, at the low, the middle and the high k.
#   "hit_k_p10"  the rule as coded until 3 Dec: the 10th percentile over every single (hit, k) gain.
# judge() sets the low end against the noise of two 5-ball MEANS. A single hit's gain strays with that
# ball's own scatter, so "hit_k_p10" counted the scatter of the balls twice (see low_end_of_gain).
GAIN_LOW_END = "k_mean"
# Backed changes whose low ends agree to TIE_DECIMALS (the 0.1 cm the trial log keeps) predict the same gain.
# True: the one whose own column sits further from the player's Normal goes first (see _rank).
# False: the rule as coded until 3 Dec, where the order the rules list them in decided.
TIES_BY_USUAL_SWING = True
TIE_DECIMALS = 1
assert HEIGHT_COLUMN in ELEV_MODELS, "the height-slope lock replaces a slope the ASSUMED height model has"
# The smallest column change a rule bothers to offer, by unit.
MIN_RULE_CHANGE = {"deg": 0.5, "m": 0.01}

# The change-from-Normal rule: column -> the fixes that move it (one each way where both exist).
DEVIATION_FIXES: dict[str, tuple[str, ...]] = {
    "hand_vs_front_foot_m": ("contact_forward", "contact_back"),
    "forearm_roll_deg": ("close_face", "open_face"),
    "shoulder_turn_deg": ("turn_shoulders_more", "turn_shoulders_less"),
    "elbow_deg": ("straighten_elbow", "bend_elbow"),
    "stance_deg": ("close_stance",),
}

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
    """Where this hit was struck (court xyz): its own contact_x_m, contact_z_m and contact_height_m,
    each falling back to the session's hitting spot when missing or off the court."""
    p = table.geometry.contact.astype(float).copy()
    cx, cz = finite(row.get("contact_x_m")), finite(row.get("contact_z_m"))
    if cx is not None and cz is not None and 0.0 <= cx <= COURT_WIDTH_M and 0.5 <= cz <= COURT_LENGTH_M:
        p[0], p[2] = table.geometry.x_from_forehand(cx), cz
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


def ball_model(column: str, height: HeightLock | None = None) -> tuple[float, float, str] | None:
    """(degrees of aim per unit, degrees of launch angle per unit, basis) for a column, or None.

    height: a height-slope lock, or None. It changes nothing: fitted_height() answers None for every lock
    (coach/height_lock.py), so forearm_roll_deg keeps the ASSUMED slope and its basis."""
    if column in AIM_MODELS:
        k, basis = AIM_MODELS[column]
        return k, 0.0, basis
    lock = fitted_height(height, column)
    if lock is not None:
        return 0.0, lock.slope, lock.basis()
    if column in ELEV_MODELS:
        k, basis = ELEV_MODELS[column]
        return 0.0, k, basis
    return None


def hit_prediction(table: HitTable, row: dict[str, Any], change: Change, *,
                   height: HeightLock | None = None) -> dict[str, Any]:
    """PREDICTED wall point and gain for one hit and one change, at the low, middle and high k.

    Returns {"available": False, "why": ...} when there is no ball model for this change or
    the hit lacks a measured launch or wall point. A height lock changes nothing: fitted_height() answers
    None for every lock, so a change in forearm roll is flown at the ASSUMED slope and its AIM_K_SPREAD range.
    """
    model = ball_model(change.column, height)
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
    lock = fitted_height(height, change.column)
    sweep = None if lock is None else dict(zip(("low_k", "mid_k", "high_k"), lock.sweep()))
    for name, scale in (("low_k", 1 - AIM_K_SPREAD), ("mid_k", 1.0), ("high_k", 1 + AIM_K_SPREAD)):
        # ASSUMED: k varied by AIM_K_SPREAD. `sweep` is always None: no lock passes fitted_height() any more.
        k_e = k_elev * scale if sweep is None else sweep[name]
        az_new = az + side_of(table) * k_aim * scale * change.delta
        elev_new = elev + k_e * change.delta
        moved = fly_to_front_wall(p0, speed, elev_new, az_new) - base
        after = wall + moved
        out[name] = {"k": k_aim * scale if k_aim else k_e, "launch_dir_deg": az_new, "launch_elev_deg": elev_new,
                     "wall": after, "miss_m": miss_m(table, after),
                     "gain_cm": 100.0 * (miss_now - miss_m(table, after))}
    return out


def low_end_of_gain(ok: list[dict[str, Any]], mid: float) -> float:
    """The low end of the PREDICTED gain (cm) over these hits' predictions (GAIN_LOW_END).

    "k_mean": the lowest of the three mean gains, the mean over the hits at the low, the middle and the
    high k. It is the worst the MEAN gain gets anywhere in the k range, which is what a retest of two
    5-ball means measures, and it holds none of the balls' scatter, which judge() adds once as the standard
    error. It is never above `mid` (the median at the middle k), so one stray ball can't lift it past the
    middle. With one hit it is the lowest of that hit's three gains.

    "hit_k_p10": the 10th percentile over every single (hit, k) gain (with one hit, the lowest of the
    three), as coded until 3 Dec 2026."""
    if GAIN_LOW_END == "k_mean":
        return min(mid, *(statistics.fmean(p[k]["gain_cm"] for p in ok) for k in K_NAMES))
    if GAIN_LOW_END == "hit_k_p10":
        every = sorted(p[k]["gain_cm"] for p in ok for k in K_NAMES)
        return every[0] if len(ok) == 1 else percentile(every, 10.0)
    raise ValueError(f"GAIN_LOW_END must be 'k_mean' or 'hit_k_p10', not {GAIN_LOW_END!r}")


def gain_summary(preds: list[dict[str, Any]]) -> dict[str, float] | None:
    """Middle, low and high gain (cm) over hits: the median at the middle k, the low end of the mean
    gain (low_end_of_gain), and the 90th percentile over every (hit, k). With one hit the range is the
    k sweep itself."""
    ok = [p for p in preds if p.get("available")]
    if not ok:
        return None
    mid = statistics.median(p["mid_k"]["gain_cm"] for p in ok)
    every = sorted(p[k]["gain_cm"] for p in ok for k in K_NAMES)
    hi = every[-1] if len(ok) == 1 else percentile(every, 90.0)
    return {"mid": mid, "low": low_end_of_gain(ok, mid), "high": hi, "hits": len(ok)}


def own_range(table: HitTable, column: str, baseline: Baseline | None = None) -> tuple[float, float] | None:
    """The player's own range for a column: the baseline's frozen one, else today's session's."""
    return baseline.own_range(column) if baseline is not None else table.own_range(column)


def capped_size(table: HitTable, rows: list[dict[str, Any]], column: str, sign: float, size: float,
                fix: str, baseline: Baseline | None = None) -> tuple[float, bool, tuple[float, float] | None]:
    """(size, capped, own range): the size shrunk so the changed column stays in the player's own range."""
    limit = EDITS[FIXES[fix][0]]["max_abs"]
    size = min(size, limit)
    own = own_range(table, column, baseline)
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


def _height_candidates(table: HitTable, rows: list[dict[str, Any]],
                       height: HeightLock | None = None) -> list[dict[str, Any]]:
    errors = [e for e in (_height_error_deg(table, r) for r in rows) if e is not None]
    if not errors:
        return []
    err = statistics.median(errors)
    out = []
    for column, fixes in (("forearm_roll_deg", ("close_face", "open_face")),):
        k0 = ball_model(column, height)[1]  # ELEV_MODELS' ASSUMED slope: no lock changes it (height_lock.fitted)
        if k0 == 0:  # a slope of exactly nothing would mean no change in roll moves the height
            continue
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


def _deviation_candidates(baseline: Baseline | None, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for d in deviations(baseline, rows, DEVIATION_FIXES):
        delta = d["normal"] - d["now"]  # the change that moves the median back to Normal
        fix = _fix_for(d["column"], delta, DEVIATION_FIXES[d["column"]])
        if abs(d["z"]) < DEVIATION_Z or fix is None:
            continue
        out.append({
            "fix": fix, "column": d["column"],
            "source": "change from the usual swing: these hits' median is far from the player's usual swing on "
                      "the training days, and this moves it back to the usual median",
            "size": abs(delta),
            "fires_on": f"the median of {d['hits']} of {len(rows)} hits",
            "deviation": d,
        })
    return out


def judge(table: HitTable, rows: list[dict[str, Any]], change: Change, *, baseline: Baseline | None = None,
          noise: Noise | None = None, balls_after: int = RETEST_BALLS,
          height: HeightLock | None = None) -> dict[str, Any]:
    """Whether a change is backed: its PREDICTED gain, what a retest of balls_after balls could see
    (H5), and whether the changed swing is near the player's training drives (M7)."""
    preds = [hit_prediction(table, r, change, height=height) for r in rows]
    gain = gain_summary(preds)
    out: dict[str, Any] = {"preds": preds, "gain": gain, "near_hits": None, "off_manifold": False}
    if baseline is not None and change.column in baseline.near_columns:
        swing = median_swing(rows, baseline.near_columns)
        if swing[change.column] is not None:
            swing[change.column] += change.delta
            out["near_hits"] = baseline.near_count(swing)
    out["off_manifold"] = out["near_hits"] is not None and out["near_hits"] < NEAR_K
    if gain is None:
        out.update(why_no_gain=next((p["why"] for p in preds if not p.get("available")), "no prediction"),
                   beats_noise=False, backed=False)
        return out
    noise = noise or noise_for(baseline)
    se = noise.se_cm(gain["hits"], balls_after)
    half = Z80 * se
    out.update(
        basis=next(p["basis"] for p in preds if p.get("available")),
        noise=noise, se_cm=se, detectable_cm=DETECT_SE * se, balls_before=gain["hits"], balls_after=balls_after,
        measured_range=(gain["mid"] - math.hypot(gain["mid"] - gain["low"], half),
                        gain["mid"] + math.hypot(gain["high"] - gain["mid"], half)),
    )
    out["beats_noise"] = gain["low"] > out["detectable_cm"]
    out["backed"] = out["beats_noise"] and not out["off_manifold"]
    return out


def _back_to_usual(baseline: Baseline | None, rows: list[dict[str, Any]], cands: list[dict[str, Any]]) -> None:
    """Mark each candidate with how far its own column sits from the player's Normal median on the side
    its fix moves it back from, in Normal spreads (back_to_usual_z). Below zero: the fix would move the
    column further from Normal. Zero: there is no Normal to compare with. It only orders changes whose
    predicted gains tie (_rank)."""
    usual = {d["column"]: d for d in deviations(baseline, rows, {c["column"] for c in cands})}
    for c in cands:
        d = usual.get(c["column"])
        c["back_to_usual_z"] = 0.0 if d is None else -FIX_COLUMNS[c["fix"]][1] * d["z"]


def _rank(c: dict[str, Any]) -> tuple:
    """Backed changes first; among them a change from Normal first (the largest first), then the
    highest low end of the gain. Low ends that agree to TIE_DECIMALS are a tie on predicted gain, and
    then the change whose own column sits further from Normal, on the side it moves back from, goes
    first (TIES_BY_USUAL_SWING): the ball can't tell such changes apart, so the body does, and the order
    the rules list them in does not."""
    g, dev = c["gain"], c.get("deviation")
    low = g["low"] if g else 0.0
    head = (not c["backed"], g is None, dev is None, -abs(dev["z"]) if dev else 0.0)
    if not TIES_BY_USUAL_SWING:
        return (*head, -low)
    return (*head, -round(low, TIE_DECIMALS), -c.get("back_to_usual_z", 0.0))


def smallest_fix(table: HitTable, rows: list[dict[str, Any]], baseline: Baseline | None = None,
                 noise: Noise | None = None, balls_after: int = RETEST_BALLS,
                 height: HeightLock | None = None) -> dict[str, Any]:
    """Every single change the rules suggest for these hits, the backed ones first (see _rank).

    height: a height-slope lock (coach/height_lock.py), or None. Either way the ASSUMED model: no lock changes it."""
    noise = noise or noise_for(baseline)
    rule_cands, not_checked = _rules_candidates(rows)
    cands = (_deviation_candidates(baseline, rows) + rule_cands + _aim_candidates(table, rows)
             + _height_candidates(table, rows, height))
    _back_to_usual(baseline, rows, cands)
    ranked = []
    for c in cands:
        column, sign = FIX_COLUMNS[c["fix"]]
        size, capped, own = capped_size(table, rows, column, sign, c["size"], c["fix"], baseline)
        c.update(size=size, capped_by_own_range=capped, own_range=own)
        if size <= 0:
            c.update(gain=None, why_no_gain="no room: the change would leave the player's own range",
                     beats_noise=False, backed=False, near_hits=None, off_manifold=False)
        else:
            j = judge(table, rows, Change(fix=c["fix"], column=column, sign=sign, size=size),
                      baseline=baseline, noise=noise, balls_after=balls_after, height=height)
            c.update({k: v for k, v in j.items() if k != "preds"})
        c["clears_zero"] = bool(c["gain"] and c["gain"]["low"] > 0)
        ranked.append(c)
    ranked.sort(key=_rank)
    best = next((c for c in ranked if c["backed"]), None)
    return {"candidates": ranked, "recommended": best, "not_checked": not_checked, "noise": noise}


def predict_change(table: HitTable, rows: list[dict[str, Any]], change: Change, *, baseline: Baseline | None = None,
                   noise: Noise | None = None, balls_after: int = RETEST_BALLS,
                   height: HeightLock | None = None) -> dict[str, Any]:
    """The multi-hit PREDICTED gain for one change and whether it is backed (what log_prediction writes down)."""
    j = judge(table, rows, change, baseline=baseline, noise=noise, balls_after=balls_after, height=height)
    if j["gain"] is None:
        raise FixError(f"no PREDICTED ball for {change.fix} on these hits: {j['why_no_gain']}")
    ok = [p for p in j["preds"] if p.get("available")]
    vals = [v for v in (finite(r.get(change.column)) for r in rows) if v is not None]
    return {
        **{k: v for k, v in j.items() if k != "preds"},
        "miss_now_m": statistics.mean(p["miss_now_m"] for p in ok),
        "miss_after_m": statistics.mean(p["mid_k"]["miss_m"] for p in ok),
        "column_now": statistics.median(vals) if vals else None,
    }


__all__ = [
    "AIM_MODELS", "Change", "DEVIATION_FIXES", "ELEV_MODELS", "FIX_COLUMNS", "FixError", "ROLL_CLOSES", "RULES_BASIS",
    "ball_model", "change_for", "hit_prediction", "judge", "own_range", "predict_change", "smallest_fix",
]
