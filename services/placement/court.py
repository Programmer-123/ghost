"""The court marks a placement must show, and the player, zone and wall target it is judged on. Owner: aryan.

Court coordinates as in bounce/court.py and physics/ball.py: x across from the left wall (0) to the right wall
(6.40), y up from the floor, z back from the front wall (0) to the back wall (9.75), metres. The named points are
copied from bounce.court (not imported, so nothing new imports bounce); tests/test_agreement.py checks, in a separate
process, that they equal bounce's and measure.pilot's. Front wall marks are the top edges of the tin (0.48 m),
service line (1.78 m) and out line (4.57 m) where they meet a side wall; floor points sit on line middles.

The player, the zone and the target are ASSUMED (a right-handed player's forehand straight drive; mirrored for a
left-hander): the plain words and the checks aryan can do are in ASSUMPTIONS.
"""

from __future__ import annotations

import numpy as np

from physics.ball import BACK_OUT_M, BALL_DIAMETER_M, COURT_LENGTH_M, COURT_WIDTH_M, FRONT_OUT_M, TIN_M

L, W = COURT_LENGTH_M, COURT_WIDTH_M
LINE_M = 0.050
SHORT_FRONT_M = 5.44
SHORT_Z = SHORT_FRONT_M + LINE_M / 2
BOX_M = 1.60
BOX_BACK_Z = SHORT_FRONT_M + LINE_M + BOX_M + LINE_M / 2
BOX_INNER_X = BOX_M + LINE_M / 2
HALF_X = W / 2
SERVICE_M, OUT_M = 1.78, FRONT_OUT_M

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
# Lines drawn in the phone's-eye view only (bounce has no name for them): boxes, out lines, back corners.
DRAW_EXTRA: dict[str, tuple[tuple[float, float, float], tuple[float, float, float]]] = {
    "out": ((0.0, OUT_M, 0.0), (W, OUT_M, 0.0)),
    "left_out": ((0.0, OUT_M, 0.0), (0.0, BACK_OUT_M, L)), "right_out": ((W, OUT_M, 0.0), (W, BACK_OUT_M, L)),
    "back_out": ((0.0, BACK_OUT_M, L), (W, BACK_OUT_M, L)),
    "back_left_corner": ((0.0, 0.0, L), (0.0, BACK_OUT_M, L)),
    "back_right_corner": ((W, 0.0, L), (W, BACK_OUT_M, L)),
    "box_left_inner": ((BOX_INNER_X, 0.0, SHORT_Z), (BOX_INNER_X, 0.0, BOX_BACK_Z)),
    "box_left_back": ((0.0, 0.0, BOX_BACK_Z), (BOX_INNER_X, 0.0, BOX_BACK_Z)),
    "box_right_inner": ((W - BOX_INNER_X, 0.0, SHORT_Z), (W - BOX_INNER_X, 0.0, BOX_BACK_Z)),
    "box_right_back": ((W, 0.0, BOX_BACK_Z), (W - BOX_INNER_X, 0.0, BOX_BACK_Z)),
}
WALL_LINE_NAMES = ("tin", "service", "front_left_corner", "front_right_corner", "front_floor", "out")

BALL_D_M = BALL_DIAMETER_M

# ---- ASSUMED: the player, the landing zone and the wall target -----------------------------------------------
PLAYER_HEIGHT_M = 1.80
BODY_HALF_WIDTH_M = 0.25  # half the body's width around the contact spot (shoulders, hips). ASSUMED
CONTACT_FROM_FOREHAND_M = (1.0, 1.5)
CONTACT_FROM_FRONT_M = (5.0, 7.0)
ZONE_Z = (5.0, 6.0, 7.0, 8.0, 9.0)  # where drives land, from the front wall
ZONE_X = (0.0, 1.6, 3.2, 4.8, 6.4)  # the full width: both side walls' floor lines and three points between
TARGET_FROM_FOREHAND_M = 1.0  # a straight drive's front wall strike: about 1 m from the forehand wall. ASSUMED
TARGET_HEIGHT_M = 1.2  # and about 1.2 m up (0.5 to 2.0 m). ASSUMED
TARGET_SPAN = ((0.3, 1.8), (0.5, 2.0))  # the strike area: from the forehand wall (m), height (m). ASSUMED
DRIVE_SPEED_AT_WALL_MPS = 25.0  # a drive's speed into the front wall, for the frame-to-frame step. ASSUMED


def forehand_x(from_forehand_m: float, hand: str = "right") -> float:
    """x of a point from_forehand_m from the forehand side wall (the right wall for a right-hander)."""
    if hand not in ("right", "left"):
        raise ValueError(f"hand must be 'right' or 'left', got {hand!r}")
    return W - from_forehand_m if hand == "right" else from_forehand_m


def zone_points() -> np.ndarray:
    """The landing zone grid on the floor (n x 3): 5 to 9 m from the front wall, across the full width."""
    return np.array([[x, 0.0, z] for z in ZONE_Z for x in ZONE_X], float)


def body_points(hand: str = "right", height_m: float = PLAYER_HEIGHT_M) -> np.ndarray:
    """Corners (8 x 3) of the box the player's whole body fills over the contact spots (ASSUMED sizes)."""
    xs = sorted(forehand_x(d, hand) for d in CONTACT_FROM_FOREHAND_M)
    xs = [xs[0] - BODY_HALF_WIDTH_M, xs[1] + BODY_HALF_WIDTH_M]
    return np.array([[x, y, z] for x in xs for y in (0.0, height_m) for z in CONTACT_FROM_FRONT_M], float)


def target_point(hand: str = "right") -> np.ndarray:
    return np.array([forehand_x(TARGET_FROM_FOREHAND_M, hand), TARGET_HEIGHT_M, 0.0])


def target_grid(hand: str = "right") -> np.ndarray:
    """Points (n x 3) over the front wall strike area, for the share of it the player's body hides."""
    (a0, a1), (h0, h1) = TARGET_SPAN
    return np.array([[forehand_x(a, hand), h, 0.0] for a in np.linspace(a0, a1, 6) for h in np.linspace(h0, h1, 5)])


def contact_centre(hand: str = "right") -> np.ndarray:
    a = float(np.mean(CONTACT_FROM_FOREHAND_M))
    return np.array([forehand_x(a, hand), 0.0, float(np.mean(CONTACT_FROM_FRONT_M))])
