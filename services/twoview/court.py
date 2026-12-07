"""The squash court as numbers: sizes, named landmarks and tape-measure conversions. Owner: aryan.

Court coordinates are the repo's (physics/ball.py): x runs across the court from the left side
wall (0) to the right side wall (6.40) as you face the front wall, y is up from the floor, z
runs from the front wall (0) to the back wall (9.75). Metres. A right-hander's forehand side
wall is the right wall.

Sizes that physics/ball.py does not hold come from the World Squash "Specifications for squash
courts" (singles court). They are typed here from that document; check the court you play on
with a tape before trusting a calibration to the centimetre.
"""

from __future__ import annotations

import numpy as np

from physics.ball import BACK_OUT_M, COURT_LENGTH_M, COURT_WIDTH_M, FRONT_OUT_M, SHORT_LINE_M, TIN_M

from twoview.errors import InputError

LINE_WIDTH_M = 0.050  # World Squash spec: every court line is 50 mm wide
SERVICE_LINE_M = 1.78  # World Squash spec: lower edge of the front wall's service line above the floor
SHORT_LINE_BACK_EDGE_M = SHORT_LINE_M + LINE_WIDTH_M  # the edge nearest the back wall, 4.26 m from it
SERVICE_BOX_M = 1.60  # World Squash spec: inside size of each square service box
HALF_COURT_X_M = COURT_WIDTH_M / 2.0  # the half court line's centre
BOX_BACK_Z_M = SHORT_LINE_BACK_EDGE_M + SERVICE_BOX_M  # inside edge of the service boxes' back lines
SOUND_MS_PER_M = 1000.0 / 343.0  # 2.9 ms of sound travel per metre at 20 C

W, L = COURT_WIDTH_M, COURT_LENGTH_M

# Named points a person can click in a frame. Each is the corner or crossing of painted edges. "inner" and
# "outer" are the two edges of a 50 mm line: inner is the edge on the inside of the service box.
LANDMARKS: dict[str, tuple[float, float, float]] = {
    "floor_front_left": (0.0, 0.0, 0.0),
    "floor_front_right": (W, 0.0, 0.0),
    "floor_back_left": (0.0, 0.0, L),
    "floor_back_right": (W, 0.0, L),
    "short_line_front_left": (0.0, 0.0, SHORT_LINE_M),
    "short_line_front_right": (W, 0.0, SHORT_LINE_M),
    "short_line_back_left": (0.0, 0.0, SHORT_LINE_BACK_EDGE_M),
    "short_line_back_right": (W, 0.0, SHORT_LINE_BACK_EDGE_M),
    "t_left": (HALF_COURT_X_M - LINE_WIDTH_M / 2, 0.0, SHORT_LINE_BACK_EDGE_M),
    "t_right": (HALF_COURT_X_M + LINE_WIDTH_M / 2, 0.0, SHORT_LINE_BACK_EDGE_M),
    "half_court_back_left": (HALF_COURT_X_M - LINE_WIDTH_M / 2, 0.0, L),
    "half_court_back_right": (HALF_COURT_X_M + LINE_WIDTH_M / 2, 0.0, L),
    "left_box_front_inner": (SERVICE_BOX_M, 0.0, SHORT_LINE_BACK_EDGE_M),
    "left_box_front_outer": (SERVICE_BOX_M + LINE_WIDTH_M, 0.0, SHORT_LINE_BACK_EDGE_M),
    "left_box_back_inner": (SERVICE_BOX_M, 0.0, BOX_BACK_Z_M),
    "left_box_back_outer": (SERVICE_BOX_M + LINE_WIDTH_M, 0.0, BOX_BACK_Z_M + LINE_WIDTH_M),
    "left_box_wall_inner": (0.0, 0.0, BOX_BACK_Z_M),
    "left_box_wall_outer": (0.0, 0.0, BOX_BACK_Z_M + LINE_WIDTH_M),
    "right_box_front_inner": (W - SERVICE_BOX_M, 0.0, SHORT_LINE_BACK_EDGE_M),
    "right_box_front_outer": (W - SERVICE_BOX_M - LINE_WIDTH_M, 0.0, SHORT_LINE_BACK_EDGE_M),
    "right_box_back_inner": (W - SERVICE_BOX_M, 0.0, BOX_BACK_Z_M),
    "right_box_back_outer": (W - SERVICE_BOX_M - LINE_WIDTH_M, 0.0, BOX_BACK_Z_M + LINE_WIDTH_M),
    "right_box_wall_inner": (W, 0.0, BOX_BACK_Z_M),
    "right_box_wall_outer": (W, 0.0, BOX_BACK_Z_M + LINE_WIDTH_M),
    "tin_top_left": (0.0, TIN_M, 0.0),
    "tin_top_right": (W, TIN_M, 0.0),
    "service_line_left": (0.0, SERVICE_LINE_M, 0.0),
    "service_line_right": (W, SERVICE_LINE_M, 0.0),
    "front_out_left": (0.0, FRONT_OUT_M, 0.0),
    "front_out_right": (W, FRONT_OUT_M, 0.0),
    "back_out_left": (0.0, BACK_OUT_M, L),
    "back_out_right": (W, BACK_OUT_M, L),
}


# Landmarks that are corners of the building itself, or the tin's top edge: they can be clicked however thin
# the painted lines look. Every other landmark is an edge of a 50 mm painted line.
SOLID_LANDMARKS = ("floor_front_left", "floor_front_right", "floor_back_left", "floor_back_right", "tin_top_left",
                   "tin_top_right")


def line_normal(xyz: np.ndarray) -> np.ndarray:
    """The outward normal of the surface a landmark's line is painted on: the floor, the front or the back wall."""
    if abs(xyz[1]) < 1e-9:
        return np.array([0.0, 1.0, 0.0])
    return np.array([0.0, 0.0, 1.0]) if xyz[2] < L / 2 else np.array([0.0, 0.0, -1.0])


def landmark_array(names: list[str] | None = None) -> tuple[list[str], np.ndarray]:
    """Landmark names and their court positions (n, 3)."""
    names = list(LANDMARKS) if names is None else list(names)
    unknown = [n for n in names if n not in LANDMARKS]
    if unknown:
        raise InputError(f"unknown court landmark(s) {unknown}. The names twoview knows are: {', '.join(LANDMARKS)}.")
    return names, np.array([LANDMARKS[n] for n in names], float)


def forehand_wall_x(hand: str) -> float:
    """x of the forehand side wall: the right wall for a right-hander, the left wall for a left-hander."""
    h = hand.strip().upper()[:1]
    if h not in ("R", "L"):
        raise InputError(f"hand must be R or L, not {hand!r}.")
    return W if h == "R" else 0.0


def from_tape(from_forehand_wall_m: float, from_front_wall_m: float, height_m: float, hand: str = "R") -> np.ndarray:
    """Court xyz of a point given the way it is measured on court with a tape."""
    fx = forehand_wall_x(hand)
    x = fx - from_forehand_wall_m if fx > 0 else from_forehand_wall_m
    p = np.array([x, height_m, from_front_wall_m], float)
    if not (-1e-9 <= p[0] <= W + 1e-9 and -1e-9 <= p[2] <= L + 1e-9 and p[1] >= 0):
        raise InputError(f"the point {from_forehand_wall_m} m from the forehand wall, {from_front_wall_m} m from the "
                         f"front wall and {height_m} m high is outside the court ({W} m wide, {L} m long).")
    return p


def to_tape(xyz: np.ndarray, hand: str = "R") -> dict[str, float]:
    """The tape measurements of a court point: from the front wall, from each side wall, and its height."""
    fx = forehand_wall_x(hand)
    x = float(xyz[0])
    fore = fx - x if fx > 0 else x
    return {"from_front_wall_m": float(xyz[2]), "from_forehand_wall_m": fore, "from_backhand_wall_m": W - fore,
            "height_m": float(xyz[1])}


def parse_xzh(text: str, hand: str = "R") -> np.ndarray:
    """'X,Z,H' as typed on the command line: metres from the forehand side wall, from the front wall, and height."""
    try:
        x, z, h = (float(v) for v in text.split(","))
    except ValueError:
        raise InputError(f"expected three numbers X,Z,H (metres from the forehand side wall, metres from the front "
                         f"wall, height), got {text!r}.") from None
    return from_tape(x, z, h, hand)
