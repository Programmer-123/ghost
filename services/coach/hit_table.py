"""The hit table contract in code. Owner: aryan.

`hits.parquet` has one row per hit. The measuring code writes these columns, and the
model, the coach agent and the web page read them. The human-readable version is the
"Hit table contract" in docs/showcase/SHOWCASE.md, and a test checks the two agree.

A column that cannot be measured stays in the table, empty (None / NaN), with its
quality flag saying why. Changing a column means changing SHOWCASE.md in the same
pull request.
"""

from __future__ import annotations

IDENTITY = ("hit_id", "session", "block", "hit_no", "clip", "contact_frame")
TIMING = ("t_contact_s", "t_wall_s", "flight_time_s")
BALL = (
    "speed_launch_mps",
    "speed_launch_unc_mps",
    "speed_wall_mps",
    "wall_x_m",  # from the side wall on the player's forehand side
    "wall_y_m",  # above the floor
    "wall_unc_m",
    "miss_m",
    "launch_elev_deg",
    "launch_dir_deg",
)
BODY = (
    "elbow_deg",
    "shoulder_turn_deg",
    "stance_deg",
    "hand_vs_front_foot_m",
    "hand_speed_mps",
    "contact_height_m",
)
WATCH = ("forearm_roll_deg", "roll_rate_dps", "heading_deg", "peak_rot_dps", "sync_unc_ms")
QUALITY = ("src_contact", "src_wall_time", "src_wall_point", "clean")

GROUPS: dict[str, tuple[str, ...]] = {
    "identity": IDENTITY,
    "timing": TIMING,
    "ball": BALL,
    "body at contact": BODY,
    "watch at contact": WATCH,
    "quality": QUALITY,
}

HIT_TABLE_COLUMNS: tuple[str, ...] = tuple(c for cols in GROUPS.values() for c in cols)

# Allowed values of the three src_* flags.
SOURCE_VALUES = ("auto", "hand", "failed")

# Columns whose numbers describe the ball and therefore carry a MEASURED label when the
# measurement code produced them for that hit.
BALL_COLUMNS = TIMING + BALL

# Feature columns the model reads (Prompt 10): about ten numbers at contact.
FEATURE_COLUMNS: tuple[str, ...] = (
    "forearm_roll_deg",
    "roll_rate_dps",
    "heading_deg",
    "elbow_deg",
    "shoulder_turn_deg",
    "stance_deg",
    "hand_vs_front_foot_m",
    "hand_speed_mps",
    "contact_height_m",
)

# Outcomes the model predicts.
OUTCOME_COLUMNS: tuple[str, ...] = ("speed_launch_mps", "wall_y_m", "wall_x_m")


def unit_of(column: str) -> str | None:
    """The unit a column name ends in, or None for ids, labels and flags."""
    for suffix, unit in (
        ("_mps", "m/s"),
        ("_dps", "deg/s"),
        ("_deg", "deg"),
        ("_ms", "ms"),
        ("_m", "m"),
        ("_s", "s"),
    ):
        if column.endswith(suffix):
            return unit
    return None
