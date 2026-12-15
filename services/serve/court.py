"""The tennis court in metres: named line corners to click, the service boxes, the targets and in or out. Owner: aryan.

Court coordinates, seen from the phone on the back fence behind the server: x across the court in metres, 0 on
the centre line, + to the right; y along the court from the OUTER edge of the near baseline (the server's), + towards
the net; z up. Standard ITF dimensions (Rules of Tennis), measured to the outer edges of the lines: 23.77 m long,
10.97 m wide for doubles and 8.23 m for singles; the net at 11.885 m; each service line 6.40 m from the net; the
centre service line 5 cm wide, centred on x = 0, and shared by both boxes. The same numbers are in
strike/packs/tennis_serve_world.py; they are copied, not imported, so the frontier packages stay apart, and a test
checks they agree.

Each named point is the OUTER corner of a painted intersection (the corner furthest from the middle of the court),
or, where the centre service line meets a service line, the middle of the centre line on the service line's outer
edge. A serve from the deuce side (right of the centre mark) goes to the far deuce box, x from -4.115 to +0.025;
from the ad side to the far ad box, x from -0.025 to +4.115; both from y = 11.885 to 18.285. A bounce on a line
is in, so the box runs to the lines' outer edges.

Box coordinates for one box: side_m from the middle of the centre service line towards the singles sideline (+ =
wide), depth_m beyond the net (the service line is at 6.40). Targets (ASSUMED, written down before any session):
wide 0.5 m inside the singles sideline and T 0.5 m from the centre line, both 1.0 m inside the service line.
Body (added with target mode, serve/targets.py) is the middle of the box across, at the same depth.
"""

from __future__ import annotations

import numpy as np

LENGTH_M = 23.77
DOUBLES_WIDTH_M = 10.97
SINGLES_WIDTH_M = 8.23
NET_Y_M = LENGTH_M / 2.0  # 11.885
SERVICE_FROM_NET_M = 6.40
NET_HEIGHT_CENTRE_M = 0.914
CENTRE_LINE_HALF_M = 0.025  # the centre service line is 5 cm wide
BOX_WIDTH_M = SINGLES_WIDTH_M / 2.0  # 4.115

XD, XS = DOUBLES_WIDTH_M / 2.0, SINGLES_WIDTH_M / 2.0
Y_NEAR_SERVICE = NET_Y_M - SERVICE_FROM_NET_M  # 5.485
Y_FAR_SERVICE = NET_Y_M + SERVICE_FROM_NET_M  # 18.285

POINTS: dict[str, tuple[float, float]] = {
    "far_base_dbl_L": (-XD, LENGTH_M), "far_base_sgl_L": (-XS, LENGTH_M), "far_base_centre": (0.0, LENGTH_M),
    "far_base_sgl_R": (XS, LENGTH_M), "far_base_dbl_R": (XD, LENGTH_M),
    "far_service_L": (-XS, Y_FAR_SERVICE), "far_service_T": (0.0, Y_FAR_SERVICE), "far_service_R": (XS, Y_FAR_SERVICE),
    "near_service_L": (-XS, Y_NEAR_SERVICE), "near_service_T": (0.0, Y_NEAR_SERVICE),
    "near_service_R": (XS, Y_NEAR_SERVICE),
    "near_base_dbl_L": (-XD, 0.0), "near_base_sgl_L": (-XS, 0.0), "near_base_centre": (0.0, 0.0),
    "near_base_sgl_R": (XS, 0.0), "near_base_dbl_R": (XD, 0.0),
}
POINT_HELP = {
    "far_base_dbl_L": "far baseline x left doubles sideline, outer corner",
    "far_base_sgl_L": "far baseline x left singles sideline, outer corner",
    "far_base_centre": "far baseline at the centre mark, outer edge",
    "far_base_sgl_R": "far baseline x right singles sideline, outer corner",
    "far_base_dbl_R": "far baseline x right doubles sideline, outer corner",
    "far_service_L": "far service line x left singles sideline, outer corner",
    "far_service_T": "far service line x centre service line (the far T), outer edge, middle of the centre line",
    "far_service_R": "far service line x right singles sideline, outer corner",
    "near_service_L": "near service line x left singles sideline, outer corner",
    "near_service_T": "near service line x centre service line (the near T), outer edge, middle of the centre line",
    "near_service_R": "near service line x right singles sideline, outer corner",
    "near_base_dbl_L": "near baseline x left doubles sideline, outer corner",
    "near_base_sgl_L": "near baseline x left singles sideline, outer corner",
    "near_base_centre": "near baseline at the centre mark, outer edge",
    "near_base_sgl_R": "near baseline x right singles sideline, outer corner",
    "near_base_dbl_R": "near baseline x right doubles sideline, outer corner",
}
POINT_ORDER = tuple(POINTS)

SIDES = ("deuce", "ad")
TARGETS = ("wide", "T", "body")  # the targets you call, tagged per serve on the label page (keys w, t, y)
SERVE_TYPES = ("first", "second", "flat")  # flat = flat out, the top of the effort ladder
EFFORT_ORDER = ("second", "first", "flat")
CALLS = ("in", "out", "net")
TARGET_BOX: dict[str, tuple[float, float]] = {"wide": (BOX_WIDTH_M - 0.5, SERVICE_FROM_NET_M - 1.0),
                                              "T": (0.5, SERVICE_FROM_NET_M - 1.0),
                                              "body": (round(BOX_WIDTH_M / 2.0, 2), SERVICE_FROM_NET_M - 1.0)}
# ASSUMED (side_m, depth_m) above

# The court's painted lines as (x0, y0, x1, y1) centre lines, for drawing a MOCK frame only.
LINES = (
    (-XD, 0.0, XD, 0.0), (-XD, LENGTH_M, XD, LENGTH_M), (-XD, 0.0, -XD, LENGTH_M), (XD, 0.0, XD, LENGTH_M),
    (-XS, 0.0, -XS, LENGTH_M), (XS, 0.0, XS, LENGTH_M), (-XS, Y_NEAR_SERVICE, XS, Y_NEAR_SERVICE),
    (-XS, Y_FAR_SERVICE, XS, Y_FAR_SERVICE), (0.0, Y_NEAR_SERVICE, 0.0, Y_FAR_SERVICE),
    (0.0, 0.0, 0.0, 0.10), (0.0, LENGTH_M - 0.10, 0.0, LENGTH_M),
)


def check_side(side: str) -> str:
    if side not in SIDES:
        raise ValueError(f"side must be deuce or ad, not {side!r}")
    return side


def box(side: str) -> tuple[float, float, float, float]:
    """(x_min, x_max, y_min, y_max) of the far service box a serve from this side must land in."""
    check_side(side)
    if side == "deuce":
        return -BOX_WIDTH_M, CENTRE_LINE_HALF_M, NET_Y_M, Y_FAR_SERVICE
    return -CENTRE_LINE_HALF_M, BOX_WIDTH_M, NET_Y_M, Y_FAR_SERVICE


def wide_sign(side: str) -> float:
    """+1 when wide is +x (the ad box), -1 when wide is -x (the deuce box)."""
    return -1.0 if check_side(side) == "deuce" else 1.0


def to_box(xy: np.ndarray, side: str) -> np.ndarray:
    """Court (x, y) to box (side_m, depth_m): side from the centre line, + = wide; depth beyond the net."""
    p = np.atleast_2d(np.asarray(xy, float))
    return np.column_stack([wide_sign(side) * p[:, 0], p[:, 1] - NET_Y_M])


def from_box(sd: np.ndarray, side: str) -> np.ndarray:
    """Box (side_m, depth_m) to court (x, y)."""
    p = np.atleast_2d(np.asarray(sd, float))
    return np.column_stack([wide_sign(side) * p[:, 0], p[:, 1] + NET_Y_M])


def target_xy(target: str, side: str, targets: dict[str, tuple[float, float]] | None = None) -> np.ndarray:
    """The court (x, y) of a target ('wide' or 'T') for a serve from `side`."""
    t = (targets or TARGET_BOX)[target]
    return from_box(np.array([t]), side)[0]


def edge_margins(xy: np.ndarray, side: str) -> np.ndarray:
    """(n, 4) signed distances inside each edge of the box (x_min, x_max, y_min, y_max); all >= 0 means in."""
    x0, x1, y0, y1 = box(side)
    p = np.atleast_2d(np.asarray(xy, float))
    return np.column_stack([p[:, 0] - x0, x1 - p[:, 0], p[:, 1] - y0, y1 - p[:, 1]])


def is_in(xy: np.ndarray, side: str) -> np.ndarray:
    """True where a bounce at court (x, y) lands in the far service box (lines are in)."""
    return (edge_margins(xy, side) >= 0).all(axis=1)


def close_to_line(xy: np.ndarray, sd_xy: np.ndarray, side: str, k: float = 2.0) -> np.ndarray:
    """True where the nearest box edge is within k standard deviations (along that edge's normal)."""
    m = np.abs(edge_margins(xy, side))
    sd = np.atleast_2d(np.asarray(sd_xy, float))
    per_edge = np.column_stack([sd[:, 0], sd[:, 0], sd[:, 1], sd[:, 1]])
    return (m <= k * per_edge).any(axis=1)
