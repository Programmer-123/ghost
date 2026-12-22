"""The cricket pitch in metres: bowltarget's frame, sizes and named crease points, typed again. Owner: aryan.

Typed again from services/bowltarget/pitch.py, which is not imported (a test reads that file as text and checks every
size and point here against it):

- y along the pitch, from the batter's stumps (the line of the stumps at the striker's end) towards the bowler, in
  metres. A delivery's length is the y of its pitching point.
- x across the pitch, from the line joining the two middle stumps, + to the RIGHT as you stand at the bowler's end
  looking at the batter's stumps. z up. This frame is left-handed (camera.py builds its rotations for it).

The off side depends on the batter: a right-hand batter's off side is on the bowler's left (x < 0), a left-hand
batter's on the bowler's right (x > 0). Sizes are the MCC Laws' (Laws 6 to 8), as bowltarget quotes them. The good
length zone 6.00 to 8.00 m is bowltarget's preset (ASSUMED, a coaching word, not fitted to anyone). The release spot is
bowltarget's ASSUMED one (strike's RELEASE_TO_STUMPS_M).
"""

from __future__ import annotations

import numpy as np

PITCH_LENGTH_M = 20.12  # stumps to stumps
PITCH_HALF_WIDTH_M = 1.525
POPPING_M = 1.22  # popping crease in front of the bowling crease
RETURN_HALF_M = 1.32  # return creases either side of the middle-stump line
CREASE_MARK_HALF_M = 1.83  # the popping crease marking reaches at least this far either side (drawing only)
WICKET_HALF_M = 0.1143  # half of the wicket's 22.86 cm
STUMP_X_M = 0.0968  # the centre of an outer stump from the middle stump (drawing only)
BALL_RADIUS_M = 0.036
BOWLER_POPPING_Y_M = PITCH_LENGTH_M - POPPING_M  # 18.90: the bowler's popping crease
RELEASE_Y_M = 18.9  # ASSUMED: the release point from the batter's stumps (strike's RELEASE_TO_STUMPS_M)

ARMS = ("right", "left")
SIDES = ("over", "round")
BATTERS = ("right", "left")
# ASSUMED release spot across the pitch (x, metres), bowltarget's table.
RELEASE_X_M = {("right", "over"): -0.40, ("right", "round"): 0.90, ("left", "over"): 0.40, ("left", "round"): -0.90}

POINTS: dict[str, tuple[float, float]] = {
    "bat_crease_left": (-RETURN_HALF_M, 0.0), "bat_middle_stump": (0.0, 0.0), "bat_crease_right": (RETURN_HALF_M, 0.0),
    "bat_pop_left": (-RETURN_HALF_M, POPPING_M), "bat_pop_right": (RETURN_HALF_M, POPPING_M),
    "bowl_pop_left": (-RETURN_HALF_M, BOWLER_POPPING_Y_M), "bowl_pop_right": (RETURN_HALF_M, BOWLER_POPPING_Y_M),
    "bowl_crease_left": (-RETURN_HALF_M, PITCH_LENGTH_M), "bowl_middle_stump": (0.0, PITCH_LENGTH_M),
    "bowl_crease_right": (RETURN_HALF_M, PITCH_LENGTH_M),
}
MARKS_M = (4.0, 6.0, 8.0, 10.0)  # optional tape marks laid on the pitch, in line with the return creases
for _d in MARKS_M:
    POINTS[f"mark_{_d:.0f}m_left"] = (-RETURN_HALF_M, _d)
    POINTS[f"mark_{_d:.0f}m_right"] = (RETURN_HALF_M, _d)
POINT_ORDER = tuple(POINTS)
CREASE_POINTS = tuple(n for n in POINT_ORDER if not n.startswith("mark_"))
MARK_POINTS = tuple(n for n in POINT_ORDER if n.startswith("mark_"))

# The good length zone (ASSUMED, bowltarget's preset) and the REPORT length bands (BARS.md 3).
GOOD_FROM_M, GOOD_TO_M = 6.00, 8.00
LENGTH_BANDS = (("yorker", -99.0, 2.0), ("full", 2.0, 6.0), ("good", 6.0, 8.0), ("short", 8.0, 99.0))


def check(value: str, allowed: tuple[str, ...], what: str) -> str:
    if value not in allowed:
        raise ValueError(f"{what} must be {' or '.join(allowed)}, not {value!r}")
    return value


def off_sign(batter: str) -> float:
    """+1 when the off side is +x (a left-hand batter), -1 when it is -x (a right-hand batter)."""
    return -1.0 if check(batter, BATTERS, "batter") == "right" else 1.0


def off_m(x: float | np.ndarray, batter: str) -> float | np.ndarray:
    """Metres to the batter's off side of the middle-stump line (+ off, - leg) from pitch x."""
    return off_sign(batter) * x


def x_from_off(off: float | np.ndarray, batter: str) -> float | np.ndarray:
    return off_sign(batter) * off


def release_xy(arm: str, side: str) -> tuple[float, float]:
    """The ASSUMED release spot (x, y) for this bowler (bowltarget's)."""
    return RELEASE_X_M[(check(arm, ARMS, "bowler_arm"), check(side, SIDES, "bowling_side"))], RELEASE_Y_M


def on_pitch(x: float, y: float) -> bool:
    """BARS.md 1: on the pitch when |x| <= 1.525 m and 0 <= y <= 20.12 m."""
    return abs(x) <= PITCH_HALF_WIDTH_M and 0.0 <= y <= PITCH_LENGTH_M


def band(length_m: float) -> str:
    for name, lo, hi in LENGTH_BANDS:
        if lo <= length_m < hi:
            return name
    return "short"


def length_margin(length_m: float, lo: float = GOOD_FROM_M, hi: float = GOOD_TO_M) -> float:
    """Signed distance to the nearer length edge of the zone, + inside."""
    return min(length_m - lo, hi - length_m)


__all__ = ["ARMS", "BATTERS", "BALL_RADIUS_M", "BOWLER_POPPING_Y_M", "CREASE_POINTS", "GOOD_FROM_M", "GOOD_TO_M",
           "LENGTH_BANDS", "MARKS_M", "MARK_POINTS", "PITCH_HALF_WIDTH_M", "PITCH_LENGTH_M", "POINTS", "POINT_ORDER",
           "POPPING_M", "RELEASE_X_M", "RELEASE_Y_M", "RETURN_HALF_M", "SIDES", "WICKET_HALF_M", "band", "check",
           "length_margin", "off_m", "off_sign", "on_pitch", "release_xy", "x_from_off"]
