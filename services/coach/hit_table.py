"""The hit table contract in code. Owner: aryan.

`hits.parquet` has one row per hit. The measuring code writes these columns, and the
model, the coach agent and the web page read them. The human-readable version is the
"Hit table contract" in docs/showcase/SHOWCASE.md, and a test checks the two agree.

A column that cannot be measured stays in the table, empty (None / NaN), with its
quality flag saying why. Changing a column means changing SHOWCASE.md in the same
pull request.
"""

from __future__ import annotations

IDENTITY = ("hit_id", "session", "player_id", "block", "hit_no", "event", "clip", "contact_frame")
RECORDING = ("fps_real", "cam_spot", "feed", "scale_source", "minutes_since_warmup")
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
    "contact_x_m",  # where contact happened: from the side wall on the player's forehand side
    "contact_z_m",  # and from the front wall
)
# heading_change_deg, not a heading: a Series 4 has no compass, so its heading starts from an
# arbitrary zero in every recording and drifts. The change from the top of the backswing to
# contact (about half a second) barely drifts. forearm_roll_deg is zeroed on the block's
# calibration pose and grows with pronation (closing a forehand face) on either wrist;
# coach/rules_fix.py relies on that sign. peak_rot_dps is a lower bound: 100 samples a
# second can miss a short peak.
WATCH = ("forearm_roll_deg", "roll_rate_dps", "heading_change_deg", "peak_rot_dps", "sync_unc_ms")
# side_wall_first: True when the ball reached the side wall before the front wall (two impact
# sounds close together after contact, or a track that bends). Such a hit keeps its front-wall
# point as the outcome but is left out of speed and launch-angle solving.
QUALITY = ("src_contact", "src_wall_time", "src_wall_point", "side_wall_first", "clean")

GROUPS: dict[str, tuple[str, ...]] = {
    "identity": IDENTITY,
    "recording": RECORDING,
    "timing": TIMING,
    "ball": BALL,
    "body at contact": BODY,
    "watch at contact": WATCH,
    "quality": QUALITY,
}

HIT_TABLE_COLUMNS: tuple[str, ...] = tuple(c for cols in GROUPS.values() for c in cols)

# Written by the measuring step beside the contract's columns; the loaders don't require them.
# flags: why a row isn't clean, as short reasons separated by "; ", the same words every time
# so a session's summary can count them ("no wall sound", "possible feed", ...).
# row_source: who wrote the row, one of ROW_SOURCE_VALUES: "build" (python -m measure.build, the
# whole session in time order) or "live" (PUT /capture, one clip as it arrived: measure/live_rows.py).
# ready_utc: when a live row's clip was measured and its rows were ready, ISO 8601 UTC; empty for
# build rows.
EXTRA_COLUMNS: tuple[str, ...] = ("flags", "row_source", "ready_utc")
ROW_SOURCE_VALUES = ("build", "live")

# Allowed values of the three src_* flags.
SOURCE_VALUES = ("auto", "hand", "failed")

# The player a row belongs to: a short id, never a name (it ends up in recordings and logs).
# Every loader keeps one player's rows, so a reference player's swings never enter yours.
DEFAULT_PLAYER_ID = "player1"

# event: what made the row. Only racket hits on a real ball become "drive" rows; the tap-ups
# and bounces of a feed never get a row. "shadow" is a swing with no ball, timed by the
# watch or the video (home rehearsals).
EVENT_VALUES = ("drive", "shadow")

# feed: how the ball reached the player for this hit, from session.yaml (one per block).
FEED_VALUES = ("tap", "drop", "none")

# scale_source: what set the skeleton's size. "height" = the player's tape-measured standing
# height in session.yaml, "court" = court markings in the frame, "assumed" = the old guessed
# 0.5 m torso.
SCALE_SOURCE_VALUES = ("height", "court", "assumed")

# Values each labelled column may take (None is always allowed: not measured).
ALLOWED_VALUES: dict[str, tuple[str, ...]] = {
    "src_contact": SOURCE_VALUES,
    "src_wall_time": SOURCE_VALUES,
    "src_wall_point": SOURCE_VALUES,
    "event": EVENT_VALUES,
    "feed": FEED_VALUES,
    "scale_source": SCALE_SOURCE_VALUES,
}

# Columns whose numbers describe the ball and therefore carry a MEASURED label when the
# measurement code produced them for that hit.
BALL_COLUMNS = TIMING + BALL

# Feature columns the model reads (Prompt 10): about ten numbers at contact.
FEATURE_COLUMNS: tuple[str, ...] = (
    "forearm_roll_deg",
    "roll_rate_dps",
    "heading_change_deg",
    "elbow_deg",
    "shoulder_turn_deg",
    "stance_deg",
    "hand_vs_front_foot_m",
    "hand_speed_mps",
    "contact_height_m",
)

# Outcomes the model predicts.
OUTCOME_COLUMNS: tuple[str, ...] = ("speed_launch_mps", "wall_y_m", "wall_x_m")

# Features a session leaves out on purpose at its frame rate, with the reason measure.build puts in every such row's
# flags. Below about 81 fps (a 4K60 session) measure/body.py does not measure hand_speed_mps: on aryan's own 240 fps
# swings cut to 60 fps (python -m measure.check_speed60, MEASURED) the 60 fps number was typically 22% off, with no
# steady bias to correct. Such a row can still be clean (measure/build.py is_clean), and the watch's turn rate at
# contact (roll_rate_dps, still required) is the swing-speed number. Whatever reads clean rows leaves a left-out
# feature out of that session's feature set and says so (coach/hits.py left_out); it never fills it in. The reason
# holds no digit: services/report shows flags on its page, and refuses a page with a number report.json doesn't hold.
LEFT_OUT: dict[str, str] = {"hand_speed_mps": "hand speed not measured at this frame rate (too coarse for it)"}


# Columns whose unit is not in a name suffix.
NAMED_UNITS = {"fps_real": "fps", "minutes_since_warmup": "min"}


def unit_of(column: str) -> str | None:
    """The unit a column name ends in, or None for ids, labels and flags."""
    if column in NAMED_UNITS:
        return NAMED_UNITS[column]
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
