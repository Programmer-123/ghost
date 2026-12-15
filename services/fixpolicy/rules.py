"""Shared rules versus style: one explicit table of every measure Ghost has, with a reason for each. Owner: aryan.

A shared rule is physics every good player obeys, so Ghost may prescribe it, but only when the rule is clearly
broken AND the player's own misses track it. Style is how this player chooses to swing: Ghost never prescribes it
against the player's own data and never towards a population or pro norm. There is no norm table for style in
this package at all, on purpose: a style change can only point at the player's own best drives.

Each entry names the hit-table column it reads (coach/hit_table.py) and how a drive's value is formed:

- "level": the column's value (contact further in front is better).
- "spread": the drive's distance from the session's median of the column (a repeatable contact height is
  better, so a smaller distance is better).

Every threshold here is ASSUMED: set by hand before any data, not measured. Measures with no hit-table column yet
are in NO_COLUMN with the reason, so the report can say what Ghost cannot judge.
"""

from __future__ import annotations

from dataclasses import dataclass

SHARED, STYLE = "shared rule", "style"
LEVEL, SPREAD = "level", "spread"


@dataclass(frozen=True)
class Measure:
    key: str  # this package's name for the measure
    kind: str  # SHARED or STYLE
    column: str  # the hit-table column it reads
    form: str  # LEVEL or SPREAD
    reason: str  # one line: why it is a shared rule or style
    words_up: str  # the change in plain words when a higher value is the change
    words_down: str  # and when a lower value is
    rule_better: str = ""  # shared rules only: "higher" or "lower" is better, by the rule's physics
    broken_stat: str = ""  # shared rules only: "median" or "sd" of the raw column decides "clearly broken"
    broken_if: str = ""  # "below" or "above" the threshold
    threshold: float | None = None  # ASSUMED
    unit: str = ""


TABLE: tuple[Measure, ...] = (
    # ---- shared rules ---------------------------------------------------------------------------------------
    Measure("contact_in_front", SHARED, "hand_vs_front_foot_m", LEVEL,
            "the ball must be met in front of the body to drive it straight with the body's weight behind it",
            "meet the ball further in front of your front foot", "let the ball come back a little further",
            rule_better="higher", broken_stat="median", broken_if="below", threshold=0.0, unit="m"),
    Measure("contact_height_repeatable", SHARED, "contact_height_m", SPREAD,
            "a contact height that wanders changes the launch angle shot to shot, for every player",
            "", "meet the ball at the same height every time",
            rule_better="lower", broken_stat="sd", broken_if="above", threshold=0.10, unit="m"),
    Measure("timing_consistent", SHARED, "hand_vs_front_foot_m", SPREAD,
            "early one drive and late the next sends the ball wide then in: timing consistency is physics",
            "", "meet the ball at the same point every time, not early one drive and late the next",
            rule_better="lower", broken_stat="sd", broken_if="above", threshold=0.10, unit="m"),
    Measure("face_repeatable", SHARED, "forearm_roll_deg", SPREAD,
            "the racket face at contact sets where the ball goes; the watch's roll is zeroed per block, so only "
            "its repeatability can be judged, not its level",
            "", "hold the racket face the same way at contact every time",
            rule_better="lower", broken_stat="sd", broken_if="above", threshold=15.0, unit="deg"),
    # ---- style ----------------------------------------------------------------------------------------------
    Measure("shoulder_turn", STYLE, "shoulder_turn_deg", LEVEL,
            "good players turn very different amounts; the right amount is the one this player's best drives use",
            "turn your shoulders a little further", "turn your shoulders a little less", unit="deg"),
    Measure("stance_angle", STYLE, "stance_deg", LEVEL,
            "open and closed stances both drive well at every level", "open your stance a little",
            "close your stance a little", unit="deg"),
    Measure("arm_shape", STYLE, "elbow_deg", LEVEL,
            "a straighter or a more bent arm at contact are both played by good players",
            "reach the ball with a slightly straighter arm", "keep a little more bend in your elbow", unit="deg"),
    Measure("swing_speed", STYLE, "hand_speed_mps", LEVEL,
            "how hard to swing is a choice that trades pace against control", "swing a little faster",
            "swing a little slower and smoother", unit="m/s"),
    Measure("backswing_arc", STYLE, "heading_change_deg", LEVEL,
            "backswing size and shape differ widely among good players (the watch's turn from the top of the "
            "backswing to contact)", "take a slightly bigger backswing", "take a slightly shorter backswing",
            unit="deg"),
    Measure("wrist_release", STYLE, "roll_rate_dps", LEVEL,
            "how fast the forearm rolls through the ball is personal: whippy and firm wrists both work",
            "let the forearm roll through a little faster", "keep the forearm a little firmer through the ball",
            unit="deg/s"),
    Measure("contact_height_level", STYLE, "contact_height_m", LEVEL,
            "taking the ball higher or lower is a choice; only its repeatability is a shared rule",
            "take the ball a little higher", "let the ball drop a little lower before you hit it", unit="m"),
)

BY_KEY = {m.key: m for m in TABLE}

# Measures with no hit-table column yet: (measure, shared rule or style, why it has no column).
NO_COLUMN: tuple[tuple[str, str, str], ...] = (
    ("kinetic chain order (hips, trunk, arm, wrist)", SHARED,
     "the mechanics package times the chain from skeleton files, but the hit table has no column for it"),
    ("balance at contact: a still head", SHARED, "no head-movement column in the hit table"),
    ("balance at contact: the base under the body", SHARED, "no column for the feet against the body's centre"),
    ("grip", STYLE, "nothing measures the grip"),
    ("stance width", STYLE, "stance_deg is the stance's angle; no column holds its width"),
    ("follow-through", STYLE, "the hit table stops at contact"),
    ("backswing shape (beyond its size)", STYLE, "only the watch's turn to contact (heading_change_deg) is held"),
)

# Hit-table measures left out of the policy on purpose, with why (so every column is accounted for).
LEFT_OUT: tuple[tuple[str, str], ...] = (
    ("peak_rot_dps", "a lower bound at 100 samples a second; wrist_release reads roll_rate_dps instead"),
    ("contact_x_m", "where on the court contact happened, not part of the swing"),
    ("contact_z_m", "where on the court contact happened, not part of the swing"),
    ("sync_unc_ms", "the watch's timing uncertainty, a quality number, not part of the swing"),
)


def shared() -> list[Measure]:
    return [m for m in TABLE if m.kind == SHARED]


def style() -> list[Measure]:
    return [m for m in TABLE if m.kind == STYLE]


def words(m: Measure, up: bool) -> str:
    return m.words_up if up else m.words_down


__all__ = ["BY_KEY", "LEFT_OUT", "LEVEL", "Measure", "NO_COLUMN", "SHARED", "SPREAD", "STYLE", "TABLE", "shared",
           "style", "words"]
