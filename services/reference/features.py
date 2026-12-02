"""The fixed list of numbers the reference layer compares, each with its source and unit (Prompt 14, item 2).

Every number comes from measuring code that already exists. Nothing here measures a second way:

| feature | source | unit | from |
|---|---|---|---|
| forearm_roll_at_contact_deg | watch | deg | the hit table's forearm_roll_deg |
| forearm_roll_range_150ms_deg | watch | deg | the watch's gyro about its x axis, integrated by wrist.metrics._axial_deg |
| peak_rot_dps | watch | deg/s | the hit table's peak_rot_dps |
| wrist_ext_at_contact_deg | video | deg | physics.metrics.wrist_angle at contact |
| hand_vs_front_foot_m | video | m | the hit table's hand_vs_front_foot_m |
| hand_vs_front_foot_per_leg | video | leg lengths | the same, over proshape.joints.leg_length |
| shoulder_turn_top_deg | video | deg | physics.metrics.shoulder_yaw at the top of the backswing |
| elbow_at_contact_deg | video | deg | the hit table's elbow_deg |
| elbow_top_deg | video | deg | physics.metrics.elbow_angle at the top of the backswing |
| speed_launch_mps | sound | m/s | the hit table's speed_launch_mps |
| wall_x_m, wall_y_m | video | m | the hit table's wall_x_m and wall_y_m |

Skeleton features are read from a NormalSwing (reference.normalise): right-hand space, the court's axes, the
phase marks of proshape.phases. Left-handers' hit rows are put into right-hand space first
(reference.mirror.right_hand_row); none of the columns above changes sign when mirrored.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from coach.hits import finite
from physics.metrics import elbow_angle, shoulder_yaw, wrist_angle
from proshape.joints import leg_length
from reference.normalise import NormalSwing
from reference.watch import pronation_sign
from sync.clocks import ClockFit
from wrist.load import Recording
from wrist.metrics import _axial_deg

UP = np.array([0.0, 1.0, 0.0])
ROLL_WINDOW_MS = 150.0
ROLL_STEP_MS = 5.0
WATCH_X = np.array([1.0, 0.0, 0.0])


@dataclass(frozen=True)
class Feature:
    name: str
    source: str  # "watch", "video" or "sound"
    unit: str
    phase: str | None  # the phase mark it is read at ("top", "contact"); None for the ball
    column: str | None  # the hit-table column it is, when it is one
    means: str  # plain words, with the sign
    arm: bool = False  # a video measurement of the hitting arm: not trusted when the virtual watch check fails

    def info(self) -> dict[str, Any]:
        return asdict(self)


FEATURES: tuple[Feature, ...] = (
    Feature("forearm_roll_at_contact_deg", "watch", "deg", "contact", "forearm_roll_deg",
            "the forearm's roll at contact from the block's calibration pose; + = pronation, which closes a "
            "forehand's face"),
    Feature("forearm_roll_range_150ms_deg", "watch", "deg", "contact", None,
            "how far the forearm rolled in the 150 ms up to contact: the range of the watch's roll over that time"),
    Feature("peak_rot_dps", "watch", "deg/s", "contact", "peak_rot_dps",
            "the forearm's fastest turn rate; a lower bound, since 100 samples a second can miss a short peak"),
    Feature("wrist_ext_at_contact_deg", "video", "deg", "contact", None,
            "the inside angle at the hitting wrist (elbow, wrist, index knuckle) at contact; 180 = straight, "
            "smaller = bent further", arm=True),
    Feature("hand_vs_front_foot_m", "video", "m", "contact", "hand_vs_front_foot_m",
            "the hitting wrist minus the front ankle along the floor towards the front wall; + = in front", arm=True),
    Feature("hand_vs_front_foot_per_leg", "video", "leg lengths", "contact", None,
            "hand_vs_front_foot_m over the player's leg length (hip to knee to ankle), so players of different "
            "heights compare", arm=True),
    Feature("shoulder_turn_top_deg", "video", "deg", "top", None,
            "how far the shoulder line is turned from square to the front wall at the top of the backswing; "
            "+ = turned away, the hitting shoulder back"),
    Feature("elbow_at_contact_deg", "video", "deg", "contact", "elbow_deg",
            "the inside angle of the hitting elbow at contact; 180 = straight", arm=True),
    Feature("elbow_top_deg", "video", "deg", "top", None,
            "the inside angle of the hitting elbow at the top of the backswing; 180 = straight", arm=True),
    Feature("speed_launch_mps", "sound", "m/s", None, "speed_launch_mps", "the ball's speed off the racket"),
    Feature("wall_x_m", "video", "m", None, "wall_x_m",
            "where the ball struck the front wall, from the side wall on the player's forehand side"),
    Feature("wall_y_m", "video", "m", None, "wall_y_m", "where the ball struck the front wall, above the floor"),
)
BY_NAME: dict[str, Feature] = {f.name: f for f in FEATURES}
FEATURE_NAMES: tuple[str, ...] = tuple(BY_NAME)
SKELETON_FEATURES = ("wrist_ext_at_contact_deg", "hand_vs_front_foot_per_leg", "shoulder_turn_top_deg",
                     "elbow_top_deg")
ARM_FEATURES: tuple[str, ...] = tuple(f.name for f in FEATURES if f.arm)
# The hit-table column each fix changes (coach/rules_fix.py FIX_COLUMNS) -> the feature that is that same number.
COLUMN_FEATURE: dict[str, str] = {f.column: f.name for f in FEATURES if f.column}


def feature(name: str) -> Feature:
    try:
        return BY_NAME[name]
    except KeyError:
        raise ValueError(f"unknown feature {name!r}; the fixed list is {list(FEATURE_NAMES)}") from None


def _at(series: np.ndarray, i: int) -> float | None:
    v = float(series[i]) if 0 <= i < len(series) else float("nan")
    return v if np.isfinite(v) else None


def skeleton_features(norm: NormalSwing, row: dict[str, Any] | None = None) -> dict[str, float | None]:
    """The four features read from the skeleton, at the swing's own phase marks (right-hand space)."""
    P = norm.P
    top, contact = norm.marks["top"], norm.marks["contact"]
    # physics.metrics.shoulder_yaw on the court's axes: 0 = the shoulder line along the front wall (square),
    # negative = the hitting (right) shoulder turned back, away from the front wall. Coiled is reported +.
    yaw = shoulder_yaw(P, UP)
    turn = _at(yaw, top)
    if turn is not None:
        turn = -float((turn + 180.0) % 360.0 - 180.0)
    out: dict[str, float | None] = {
        "wrist_ext_at_contact_deg": _at(wrist_angle(P, "R"), contact),
        "shoulder_turn_top_deg": turn,
        "elbow_top_deg": _at(elbow_angle(P, "R"), top),
        "hand_vs_front_foot_per_leg": None,
    }
    hvf = finite((row or {}).get("hand_vs_front_foot_m"))
    legs = leg_length(P[:, :33])
    if hvf is not None and np.isfinite(legs) and legs > 0:
        out["hand_vs_front_foot_per_leg"] = hvf / float(legs)
    return out


def hit_features(row: dict[str, Any], norm: NormalSwing | None = None,
                 roll_range_deg: float | None = None) -> dict[str, float | None]:
    """Every feature for one hit: the row's columns, the skeleton's four (None without a NormalSwing), and the
    watch's roll range when it was worked out (forearm_roll_range_deg). Row in right-hand space."""
    out: dict[str, float | None] = {name: None for name in FEATURE_NAMES}
    for f in FEATURES:
        if f.column:
            out[f.name] = finite(row.get(f.column))
    if norm is not None:
        out.update(skeleton_features(norm, row))
    out["forearm_roll_range_150ms_deg"] = finite(roll_range_deg)
    return out


def forearm_roll_range_deg(rec: Recording, fit: ClockFit, t_contact_s: float, wrist: str, crown: str = "right",
                           gyro_bias: np.ndarray | None = None, window_ms: float = ROLL_WINDOW_MS) -> float | None:
    """The range of the forearm's roll (deg) over the window_ms up to contact, from the watch, or None when the
    window runs off the recording.

    The roll is the watch's turn about its own x axis (along the forearm), integrated by the measuring code
    (wrist.metrics._axial_deg, less the gyro bias when one is given), with pronation as + on either wrist
    (reference.watch.pronation_sign). t_contact_s is on the phone's clock; fit maps it onto the watch's.
    """
    sign = pronation_sign(wrist, crown)
    end = float(fit.to_watch(float(t_contact_s)))
    start = end - window_ms / 1000.0
    if start < rec.t[0] or end > rec.t[-1]:
        return None
    steps = np.linspace(start, end, int(round(window_ms / ROLL_STEP_MS)) + 1)
    roll = [0.0] + [sign * _axial_deg(rec, WATCH_X, start, float(b), gyro_bias) for b in steps[1:]]
    return float(max(roll) - min(roll))


__all__ = ["ARM_FEATURES", "BY_NAME", "COLUMN_FEATURE", "FEATURES", "FEATURE_NAMES", "Feature", "SKELETON_FEATURES",
           "feature", "forearm_roll_range_deg", "hit_features", "skeleton_features"]
