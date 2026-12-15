"""The tennis court in metres: sizes, named points and lines, service boxes, target areas and margins. Owner: aryan.

A mirror of services/serve/court.py (the same names and numbers, typed again, because rallytrack must not import
serve). x across, 0 on the centre line, + to the right as the camera sees it; y along, 0 at the OUTER edge of the
near baseline, + towards the far end; z up. "Near" is the baseline the camera is behind. Sizes run to outer line
edges (ITF Rules of Tennis), so a ball on a line is in.

Named lines (new here, for clicks anywhere along them) mean their outer edge (away from the court's middle; a
service line's is away from the net); centre_line means its middle.

Target area (SPEC 3.2): a serve's is its box beyond the net from the hit (deuce when the hit's x is above 0 at the
near end or below 0 at the far end). Any other shot's is the singles half beyond the net from the hitter. Lines are
in. The ball's footprint is not added (ASSUMED 0, as in serve).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

LENGTH_M = 23.77
DOUBLES_WIDTH_M = 10.97
SINGLES_WIDTH_M = 8.23
NET_Y_M = LENGTH_M / 2.0  # 11.885
SERVICE_FROM_NET_M = 6.40
NET_HEIGHT_CENTRE_M = 0.914
NET_HEIGHT_POST_M = 1.07
CENTRE_LINE_HALF_M = 0.025  # the centre service line is 5 cm wide
BOX_WIDTH_M = SINGLES_WIDTH_M / 2.0  # 4.115

XD, XS = DOUBLES_WIDTH_M / 2.0, SINGLES_WIDTH_M / 2.0
Y_NEAR_SERVICE = NET_Y_M - SERVICE_FROM_NET_M  # 5.485
Y_FAR_SERVICE = NET_Y_M + SERVICE_FROM_NET_M  # 18.285
POST_X_M = XD + 0.914  # the net posts stand 0.914 m outside the doubles sidelines (ITF)
TAPE_DEPTH_M = 0.06  # the net tape, opaque (MOCK world, ASSUMED)
BASELINE_WIDTH_M = 0.10  # painted widths, inward from the outer edge (ITF: baseline at most 10 cm, others 5 cm)
LINE_WIDTH_M = 0.05

POINTS: dict[str, tuple[float, float]] = {
    "far_base_dbl_L": (-XD, LENGTH_M), "far_base_sgl_L": (-XS, LENGTH_M), "far_base_centre": (0.0, LENGTH_M),
    "far_base_sgl_R": (XS, LENGTH_M), "far_base_dbl_R": (XD, LENGTH_M),
    "far_service_L": (-XS, Y_FAR_SERVICE), "far_service_T": (0.0, Y_FAR_SERVICE), "far_service_R": (XS, Y_FAR_SERVICE),
    "near_service_L": (-XS, Y_NEAR_SERVICE), "near_service_T": (0.0, Y_NEAR_SERVICE),
    "near_service_R": (XS, Y_NEAR_SERVICE),
    "near_base_dbl_L": (-XD, 0.0), "near_base_sgl_L": (-XS, 0.0), "near_base_centre": (0.0, 0.0),
    "near_base_sgl_R": (XS, 0.0), "near_base_dbl_R": (XD, 0.0),
}
POINT_ORDER = tuple(POINTS)

# Each named line's outer edge as a segment (x0, y0, x1, y1) on the court plane.
LINES: dict[str, tuple[float, float, float, float]] = {
    "far_baseline": (-XD, LENGTH_M, XD, LENGTH_M),
    "near_baseline": (-XD, 0.0, XD, 0.0),
    "far_service_line": (-XS, Y_FAR_SERVICE, XS, Y_FAR_SERVICE),
    "near_service_line": (-XS, Y_NEAR_SERVICE, XS, Y_NEAR_SERVICE),
    "centre_line": (0.0, Y_NEAR_SERVICE, 0.0, Y_FAR_SERVICE),
    "sgl_sideline_L": (-XS, 0.0, -XS, LENGTH_M),
    "sgl_sideline_R": (XS, 0.0, XS, LENGTH_M),
    "dbl_sideline_L": (-XD, 0.0, -XD, LENGTH_M),
    "dbl_sideline_R": (XD, 0.0, XD, LENGTH_M),
}

# The painted bands (x0, x1, y0, y1) on the court plane, for the MOCK picture only: each line runs inward from its
# outer edge; the centre service line is 5 cm wide about x = 0; the centre marks are 10 cm long.
PAINT: tuple[tuple[float, float, float, float], ...] = (
    (-XD, XD, 0.0, BASELINE_WIDTH_M), (-XD, XD, LENGTH_M - BASELINE_WIDTH_M, LENGTH_M),
    (-XD, -XD + LINE_WIDTH_M, 0.0, LENGTH_M), (XD - LINE_WIDTH_M, XD, 0.0, LENGTH_M),
    (-XS, -XS + LINE_WIDTH_M, 0.0, LENGTH_M), (XS - LINE_WIDTH_M, XS, 0.0, LENGTH_M),
    (-XS, XS, Y_NEAR_SERVICE, Y_NEAR_SERVICE + LINE_WIDTH_M), (-XS, XS, Y_FAR_SERVICE - LINE_WIDTH_M, Y_FAR_SERVICE),
    (-CENTRE_LINE_HALF_M, CENTRE_LINE_HALF_M, Y_NEAR_SERVICE, Y_FAR_SERVICE),
    (-CENTRE_LINE_HALF_M, CENTRE_LINE_HALF_M, BASELINE_WIDTH_M, BASELINE_WIDTH_M + 0.10),
    (-CENTRE_LINE_HALF_M, CENTRE_LINE_HALF_M, LENGTH_M - BASELINE_WIDTH_M - 0.10, LENGTH_M - BASELINE_WIDTH_M),
)

BOXES: dict[str, tuple[float, float, float, float]] = {  # (x_min, x_max, y_min, y_max)
    "far_deuce": (-BOX_WIDTH_M, CENTRE_LINE_HALF_M, NET_Y_M, Y_FAR_SERVICE),
    "far_ad": (-CENTRE_LINE_HALF_M, BOX_WIDTH_M, NET_Y_M, Y_FAR_SERVICE),
    "near_deuce": (-CENTRE_LINE_HALF_M, BOX_WIDTH_M, Y_NEAR_SERVICE, NET_Y_M),
    "near_ad": (-BOX_WIDTH_M, CENTRE_LINE_HALF_M, Y_NEAR_SERVICE, NET_Y_M),
}
HALVES: dict[str, tuple[float, float, float, float]] = {
    "far_half": (-XS, XS, NET_Y_M, LENGTH_M),
    "near_half": (-XS, XS, 0.0, NET_Y_M),
}


@dataclass(frozen=True)
class Area:
    """A target area: a rectangle with lines in, and which of its four edges are painted (the net edge is not)."""

    name: str
    x0: float
    x1: float
    y0: float
    y1: float
    painted: tuple[bool, bool, bool, bool]  # x0, x1, y0, y1


def _area(name: str) -> Area:
    x0, x1, y0, y1 = {**BOXES, **HALVES}[name]
    far = name.startswith("far")
    return Area(name, x0, x1, y0, y1, (True, True, not far, far))


AREAS = {n: _area(n) for n in (*BOXES, *HALVES)}


def hit_end(y: float) -> str:
    return "near" if y < NET_Y_M else "far"


def target_area(is_serve: bool, end: str, hit_x: float) -> Area:
    """The area a shot must land in (SPEC 3.2)."""
    if end not in ("near", "far"):
        raise ValueError(f"end must be near or far, not {end!r}")
    other = "far" if end == "near" else "near"
    if not is_serve:
        return AREAS[f"{other}_half"]
    deuce = hit_x > 0 if end == "near" else hit_x < 0
    return AREAS[f"{other}_{'deuce' if deuce else 'ad'}"]


def margins(xy: np.ndarray, a: Area) -> np.ndarray:
    """(n, 2) mx, my: distance to the nearer x edge and to the nearer y edge, + inside, - outside."""
    p = np.atleast_2d(np.asarray(xy, float))
    mx = np.minimum(p[:, 0] - a.x0, a.x1 - p[:, 0])
    my = np.minimum(p[:, 1] - a.y0, a.y1 - p[:, 1])
    return np.column_stack([mx, my])


def is_in(xy: np.ndarray, a: Area) -> np.ndarray:
    return (margins(xy, a) >= 0.0).all(axis=1)


def painted_edge_distance(xy: np.ndarray, a: Area) -> tuple[np.ndarray, np.ndarray]:
    """(distance to the nearest painted edge segment of the area, which edge: 'side' or 'depth'). The net edge is
    not a painted edge (BARS.md 1)."""
    p = np.atleast_2d(np.asarray(xy, float))
    d = np.full((len(p), 4), np.inf)
    for k, (on, ax, val) in enumerate(zip(a.painted, (0, 0, 1, 1), (a.x0, a.x1, a.y0, a.y1))):
        if not on:
            continue
        if ax == 0:  # an x edge runs along y from y0 to y1
            along = np.clip(p[:, 1], a.y0, a.y1)
            d[:, k] = np.hypot(p[:, 0] - val, p[:, 1] - along)
        else:
            along = np.clip(p[:, 0], a.x0, a.x1)
            d[:, k] = np.hypot(p[:, 1] - val, p[:, 0] - along)
    k = np.argmin(d, axis=1)
    return d[np.arange(len(p)), k], np.where(k < 2, "side", "depth")


def line_group(edge: str, a: Area) -> str:
    """The L rows' groups: sidelines, near depth lines, far depth lines."""
    if edge == "side":
        return "sidelines"
    return "far depth lines" if a.y1 > NET_Y_M + 1e-9 else "near depth lines"


def to_box(xy: np.ndarray, box: str) -> np.ndarray:
    """Court (x, y) to box (side, depth): side from the centre line towards the sideline, depth from the net."""
    p = np.atleast_2d(np.asarray(xy, float))
    sign = {"far_deuce": -1.0, "far_ad": 1.0, "near_deuce": 1.0, "near_ad": -1.0}[box]
    depth = p[:, 1] - NET_Y_M if box.startswith("far") else NET_Y_M - p[:, 1]
    return np.column_stack([sign * p[:, 0], depth])


def net_top(x: np.ndarray | float) -> np.ndarray:
    """Height of the net tape's top at x: straight from the centre strap to each post."""
    ax = np.minimum(np.abs(np.asarray(x, float)), POST_X_M)
    return NET_HEIGHT_CENTRE_M + (NET_HEIGHT_POST_M - NET_HEIGHT_CENTRE_M) * ax / POST_X_M


def in_hull(xy: np.ndarray, pad_m: float = 4.0) -> np.ndarray:
    """Inside the doubles court plus pad_m on every side."""
    p = np.atleast_2d(np.asarray(xy, float))
    return (np.abs(p[:, 0]) <= XD + pad_m) & (p[:, 1] >= -pad_m) & (p[:, 1] <= LENGTH_M + pad_m)


def zone(y: float) -> str:
    """The Z rows' zones: near half, far service boxes, far back court."""
    if y < NET_Y_M:
        return "near half"
    return "far service boxes" if y <= Y_FAR_SERVICE else "far back court"
