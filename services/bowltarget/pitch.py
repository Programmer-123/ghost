"""The cricket pitch in metres: the named crease corners to click, which side is off, and the bowler. Owner: aryan.

Pitch coordinates, seen from above:

- y along the pitch, from the batter's stumps (the line of the stumps at the striker's end, which is the batter's
  bowling crease) towards the bowler, in metres. A delivery's length is the y of its pitching point.
- x across the pitch, from the line joining the two middle stumps, + to the RIGHT as you stand at the bowler's end
  looking at the batter's stumps.

The off side depends on the batter: a right-hand batter's off side is on the bowler's left (x < 0), a left-hand
batter's on the bowler's right (x > 0). `off_m(x, batter)` turns x into "metres to the off side" (+ off, - leg).

Standard sizes (MCC Laws of Cricket, Laws 6 to 8): 20.12 m between the two sets of stumps; the pitch 3.05 m wide,
1.525 m either side of the middle-stump line; the popping crease 1.22 m in front of the bowling crease; the return
creases 1.32 m either side of the middle-stump line; the wicket 22.86 cm wide (outer edges of the outer stumps).
Law 7 says where the line is within each painted crease marking: the bowling and popping creases are the BACK edge
of their markings (the edge nearer the stumps at that end), the return creases the INSIDE edge (nearer the middle).
So each named point below is the inner back corner of a painted intersection: where the inside edge of the return
crease meets the back edge of the popping or bowling crease. The middle stump points are the middle stump's foot.
Optional tape marks (MARKS_M) laid on the pitch at a measured distance from the batter's stumps, in line with each
return crease, give the fit points in the middle of the pitch, where lengths are judged; they come last in the
click order, so a session without them just skips them.

The bowler (right or left arm, over or round the wicket) changes nothing in the judging. It sets the words on the
page and an ASSUMED release spot used only to draw the line of delivery and to point the frame-timing term of a
pitching point's uncertainty along the ball's path (RELEASE_X_M, RELEASE_Y_M).
"""

from __future__ import annotations

from itertools import combinations

import numpy as np

PITCH_LENGTH_M = 20.12  # stumps to stumps (strike/packs/cricket_bowling_world.py says the same; a test checks it)
PITCH_HALF_WIDTH_M = 1.525
POPPING_M = 1.22  # popping crease in front of the bowling crease
RETURN_HALF_M = 1.32  # return creases either side of the middle-stump line
CREASE_MARK_HALF_M = 1.83  # the popping crease marking reaches at least this far either side (drawing only)
WICKET_HALF_M = 0.1143  # half of the wicket's 22.86 cm: the outer edge of off and leg stump from the middle
STUMP_X_M = 0.0968  # the centre of an outer stump from the middle stump (drawing only)
BALL_RADIUS_M = 0.036
BOWLER_POPPING_Y_M = PITCH_LENGTH_M - POPPING_M  # 18.90: the bowler's popping crease
RELEASE_Y_M = 18.9  # ASSUMED: the release point from the batter's stumps (strike's RELEASE_TO_STUMPS_M)

ARMS = ("right", "left")
SIDES = ("over", "round")
BATTERS = ("right", "left")
# ASSUMED release spot across the pitch (x, metres), drawing and the timing term only: over the wicket the bowling
# arm passes close to the stumps, round the wicket further from them.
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
_L, _R = "left as seen from the bowler's end", "right as seen from the bowler's end"
POINT_HELP = {
    "bat_crease_left": f"batter's end: bowling crease (line of the stumps) x return crease on the {_L}, inner back "
                       "corner",
    "bat_middle_stump": "batter's end: the foot of the middle stump",
    "bat_crease_right": f"batter's end: bowling crease x return crease on the {_R}, inner back corner",
    "bat_pop_left": f"batter's end: popping crease x return crease on the {_L}, inner back corner",
    "bat_pop_right": f"batter's end: popping crease x return crease on the {_R}, inner back corner",
    "bowl_pop_left": f"bowler's end: popping crease x return crease on the {_L}, inner back corner",
    "bowl_pop_right": f"bowler's end: popping crease x return crease on the {_R}, inner back corner",
    "bowl_crease_left": f"bowler's end: bowling crease x return crease on the {_L}, inner back corner",
    "bowl_middle_stump": "bowler's end: the foot of the middle stump",
    "bowl_crease_right": f"bowler's end: bowling crease x return crease on the {_R}, inner back corner",
}
for _d in MARKS_M:
    for _side, _w in (("left", _L), ("right", _R)):
        POINT_HELP[f"mark_{_d:.0f}m_{_side}"] = (f"optional tape mark {_d:.0f} m from the batter's stumps, in line "
                                               f"with the return crease on the {_w} (x = can't see it or none laid)")
POINT_ORDER = tuple(POINTS)

# The pitch's painted lines as (x0, y0, x1, y1), for drawing a MOCK frame and the diagrams only.
LINES = (
    (-PITCH_HALF_WIDTH_M, 0.0, -PITCH_HALF_WIDTH_M, PITCH_LENGTH_M),
    (PITCH_HALF_WIDTH_M, 0.0, PITCH_HALF_WIDTH_M, PITCH_LENGTH_M),
    (-RETURN_HALF_M, 0.0, RETURN_HALF_M, 0.0), (-CREASE_MARK_HALF_M, POPPING_M, CREASE_MARK_HALF_M, POPPING_M),
    (-RETURN_HALF_M, -POPPING_M, -RETURN_HALF_M, POPPING_M), (RETURN_HALF_M, -POPPING_M, RETURN_HALF_M, POPPING_M),
    (-RETURN_HALF_M, PITCH_LENGTH_M, RETURN_HALF_M, PITCH_LENGTH_M),
    (-CREASE_MARK_HALF_M, BOWLER_POPPING_Y_M, CREASE_MARK_HALF_M, BOWLER_POPPING_Y_M),
    (-RETURN_HALF_M, BOWLER_POPPING_Y_M, -RETURN_HALF_M, PITCH_LENGTH_M + POPPING_M),
    (RETURN_HALF_M, BOWLER_POPPING_Y_M, RETURN_HALF_M, PITCH_LENGTH_M + POPPING_M),
)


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
    """The ASSUMED release spot (x, y) for this bowler."""
    return RELEASE_X_M[(check(arm, ARMS, "bowler_arm"), check(side, SIDES, "bowling_side"))], RELEASE_Y_M


def bowler_words(arm: str, side: str, batter: str) -> str:
    """'Right-arm over the wicket to a right-hand batter: the off side is on your left as you run in.'"""
    check(arm, ARMS, "bowler_arm")
    check(side, SIDES, "bowling_side")
    hand = "left" if off_sign(batter) < 0 else "right"
    return (f"{arm.capitalize()}-arm {side} the wicket to a {batter}-hand batter: the off side is on your {hand} as "
            "you run in")


def spread_ok(names: list[str]) -> bool:
    """True when some four of the named points have no three on one line, so a homography is fixed by them."""
    pts = [np.array(POINTS[n], float) for n in names]

    def area(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
        return float((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))
    for quad in combinations(pts, 4):
        if all(abs(area(a, b, c)) > 1e-6 for a, b, c in combinations(quad, 3)):
            return True
    return False


__all__ = ["ARMS", "BATTERS", "BOWLER_POPPING_Y_M", "LINES", "PITCH_HALF_WIDTH_M", "PITCH_LENGTH_M", "POINTS",
           "POINT_HELP", "POINT_ORDER", "POPPING_M", "RETURN_HALF_M", "SIDES", "WICKET_HALF_M", "bowler_words",
           "off_m", "off_sign", "release_xy", "spread_ok", "x_from_off"]
