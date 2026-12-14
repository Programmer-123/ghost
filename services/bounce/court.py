"""The squash court's named points and lines that a person can click, in the repo's court coordinates. Owner: aryan.

Court coordinates as in acoustic/geometry.py and physics/ball.py: x across from the left wall (0) to the right
wall (6.40), y up from the floor, z back from the front wall (0) to the back wall (9.75), metres.

Sizes are WSF: 9.75 m long, 6.40 m wide, painted lines 50 mm wide, service boxes 1.60 m inside. The short line's
front edge is 5.44 m from the front wall, as in services/autocal/court.py (ASSUMED edge convention, the same one
the repo already uses). A clicked floor line is clicked on its middle, so the named points sit on line centres.
Front wall points are the top edges of the tin (0.48 m) and service line (1.78 m), as pilot_eye.yaml wall_px.
"""

from __future__ import annotations

import numpy as np

from physics.ball import COURT_LENGTH_M, COURT_WIDTH_M

LINE_M = 0.050
SHORT_FRONT_M = 5.44
SHORT_Z = SHORT_FRONT_M + LINE_M / 2  # the short line's middle
BOX_M = 1.60
BOX_BACK_Z = SHORT_FRONT_M + LINE_M + BOX_M + LINE_M / 2  # the middle of the boxes' back lines
BOX_INNER_X = BOX_M + LINE_M / 2  # the middle of a box's inner line, from its side wall
HALF_X = COURT_WIDTH_M / 2
TIN_M, SERVICE_M, OUT_M = 0.48, 1.78, 4.57
L, W = COURT_LENGTH_M, COURT_WIDTH_M

FLOOR_POINTS: dict[str, tuple[float, float, float]] = {
    "front_left": (0.0, 0.0, 0.0), "front_right": (W, 0.0, 0.0),
    "back_left": (0.0, 0.0, L), "back_right": (W, 0.0, L),
    "short_left": (0.0, 0.0, SHORT_Z), "short_right": (W, 0.0, SHORT_Z), "t_point": (HALF_X, 0.0, SHORT_Z),
    "half_back": (HALF_X, 0.0, L),
    "box_left_wall": (0.0, 0.0, BOX_BACK_Z), "box_left_front": (BOX_INNER_X, 0.0, SHORT_Z),
    "box_left_corner": (BOX_INNER_X, 0.0, BOX_BACK_Z),
    "box_right_wall": (W, 0.0, BOX_BACK_Z), "box_right_front": (W - BOX_INNER_X, 0.0, SHORT_Z),
    "box_right_corner": (W - BOX_INNER_X, 0.0, BOX_BACK_Z),
}
WALL_POINTS: dict[str, tuple[float, float, float]] = {
    "tin_left": (0.0, TIN_M, 0.0), "tin_right": (W, TIN_M, 0.0),
    "service_left": (0.0, SERVICE_M, 0.0), "service_right": (W, SERVICE_M, 0.0),
    "out_left": (0.0, OUT_M, 0.0), "out_right": (W, OUT_M, 0.0),
}
POINTS = {**FLOOR_POINTS, **WALL_POINTS}

# Lines a person can click anywhere along (when the line's ends are out of view): two points on each.
LINES: dict[str, tuple[tuple[float, float, float], tuple[float, float, float]]] = {
    "front_floor": ((0.0, 0.0, 0.0), (W, 0.0, 0.0)),
    "left_floor": ((0.0, 0.0, 0.0), (0.0, 0.0, L)),
    "right_floor": ((W, 0.0, 0.0), (W, 0.0, L)),
    "back_floor": ((0.0, 0.0, L), (W, 0.0, L)),
    "short": ((0.0, 0.0, SHORT_Z), (W, 0.0, SHORT_Z)),
    "half": ((HALF_X, 0.0, SHORT_Z), (HALF_X, 0.0, L)),
    "tin": ((0.0, TIN_M, 0.0), (W, TIN_M, 0.0)),
    "service": ((0.0, SERVICE_M, 0.0), (W, SERVICE_M, 0.0)),
    "front_left_corner": ((0.0, 0.0, 0.0), (0.0, OUT_M, 0.0)),
    "front_right_corner": ((W, 0.0, 0.0), (W, OUT_M, 0.0)),
}

# The bounce zone the spec asks the map's error for: 5 to 9 m from the front wall, across the court.
ZONE_Z = (5.0, 6.0, 7.0, 8.0, 9.0)
ZONE_X = (0.5, 1.6, 3.2, 4.8, 5.9)


def zone_points() -> np.ndarray:
    """Floor points (n x 3) of the bounce zone grid."""
    return np.array([[x, 0.0, z] for z in ZONE_Z for x in ZONE_X], float)


def is_floor(name: str) -> bool:
    return name in FLOOR_POINTS
