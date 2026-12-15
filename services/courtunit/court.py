"""The squash court courtunit checks against: sizes, the lines the fit looks for, named points and checks. Owner: aryan.

Court coordinates are the repo's (physics/ball.py, acoustic/geometry.py): x across from the left side wall (0) to
the right side wall (6.40) as you face the front wall, y up from the floor, z from the front wall (0) to the back
wall (9.75). Metres. Every size is ASSUMED to be the standard (WSF) court; nobody tapes the court on the day.

Where the sizes come from: court length and width, tin, out lines, short line from physics/ball.py; the service line
from acoustic/geometry.py; the front-wall points from measure/pilot.py KNOWN_WALL_POINTS (all imported, read only).
The 50 mm line width, the 1.60 m service boxes and the floor point names (line middles) are copied as numbers from
services/bounce/court.py, and the line list from services/autocal/court.py (both refuse outside importers). The
bounce zone grid (5 to 9 m from the front wall) is bounce/court.py's ZONE_X, ZONE_Z.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from acoustic.geometry import SERVICE_LINE_M
from measure.pilot import KNOWN_WALL_POINTS
from physics.ball import BACK_OUT_M, COURT_LENGTH_M, COURT_WIDTH_M, FRONT_OUT_M, SHORT_LINE_M, TIN_M

W, L = COURT_WIDTH_M, COURT_LENGTH_M
LINE_M = 0.050  # painted line width (WSF, as in bounce/court.py). ASSUMED
BOX_M = 1.60  # service box inside size (WSF). ASSUMED
SHORT_Z = SHORT_LINE_M + LINE_M / 2  # the short line's middle
SHORT_BACK_M = SHORT_LINE_M + LINE_M
BOX_BACK_Z = SHORT_BACK_M + BOX_M + LINE_M / 2  # the middle of the boxes' back lines
BOX_INNER_X = BOX_M + LINE_M / 2
HALF_X = W / 2
WALL_TOP_M = 5.64  # how high the drawn walls go in the MOCK frames. ASSUMED
CORNER_TOP_M = 4.40  # the front corners are looked for from the floor up to here. ASSUMED
ZONE_X = (0.5, 1.6, 3.2, 4.8, 5.9)  # bounce/court.py: the drive bounce zone grid
ZONE_Z = (5.0, 6.0, 7.0, 8.0, 9.0)
HIT_SPOT_B = (4.7, 1.0, 5.0)  # twoview: camera B aims here (right-handed player). ASSUMED

RIDGE, STEP = 0, 1  # a painted band (thin, darker than round it) or an edge where two surfaces meet


@dataclass(frozen=True)
class Line:
    """One straight court feature the fit looks for."""

    name: str
    a: tuple[float, float, float]
    b: tuple[float, float, float]
    kind: int
    axis: str  # x, y or z: which court direction it runs in
    back: bool = False  # on the back wall (camera B only; behind glass camera A does not see it)


def _mid(lo: float) -> float:
    return lo + LINE_M / 2


H = LINE_M / 2
LINES: tuple[Line, ...] = (
    Line("tin", (0, TIN_M - H, 0), (W, TIN_M - H, 0), RIDGE, "x"),
    Line("service", (0, _mid(SERVICE_LINE_M), 0), (W, _mid(SERVICE_LINE_M), 0), RIDGE, "x"),
    Line("front_out", (0, _mid(FRONT_OUT_M), 0), (W, _mid(FRONT_OUT_M), 0), RIDGE, "x"),
    Line("left_out", (0, _mid(FRONT_OUT_M), 0), (0, _mid(BACK_OUT_M), L), RIDGE, "z"),
    Line("right_out", (W, _mid(FRONT_OUT_M), 0), (W, _mid(BACK_OUT_M), L), RIDGE, "z"),
    Line("short", (0, 0, SHORT_Z), (W, 0, SHORT_Z), RIDGE, "x"),
    Line("half_court", (HALF_X, 0, SHORT_BACK_M), (HALF_X, 0, L), RIDGE, "z"),
    Line("left_box_side", (BOX_INNER_X, 0, SHORT_BACK_M), (BOX_INNER_X, 0, BOX_BACK_Z + H), RIDGE, "z"),
    Line("left_box_back", (0, 0, BOX_BACK_Z), (BOX_INNER_X + H, 0, BOX_BACK_Z), RIDGE, "x"),
    Line("right_box_side", (W - BOX_INNER_X, 0, SHORT_BACK_M), (W - BOX_INNER_X, 0, BOX_BACK_Z + H), RIDGE, "z"),
    Line("right_box_back", (W - BOX_INNER_X - H, 0, BOX_BACK_Z), (W, 0, BOX_BACK_Z), RIDGE, "x"),
    Line("front_left_corner", (0, 0, 0), (0, CORNER_TOP_M, 0), STEP, "y"),
    Line("front_right_corner", (W, 0, 0), (W, CORNER_TOP_M, 0), STEP, "y"),
    Line("front_floor", (0, 0, 0), (W, 0, 0), STEP, "x"),
    Line("left_floor", (0, 0, 0), (0, 0, L), STEP, "z"),
    Line("right_floor", (W, 0, 0), (W, 0, L), STEP, "z"),
    Line("back_out", (0, _mid(BACK_OUT_M), L), (W, _mid(BACK_OUT_M), L), RIDGE, "x", back=True),
    Line("back_floor", (0, 0, L), (W, 0, L), STEP, "x", back=True),
)
LINE_NAMES = tuple(ln.name for ln in LINES)

WALL_POINTS: dict[str, tuple[float, float, float]] = {k: (float(v[0]), float(v[1]), 0.0)
                                                       for k, v in KNOWN_WALL_POINTS.items()}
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
BACK_WALL_POINTS: dict[str, tuple[float, float, float]] = {
    "back_out_left": (0.0, BACK_OUT_M, L), "back_out_right": (W, BACK_OUT_M, L)}
POINTS: dict[str, tuple[float, float, float]] = {**WALL_POINTS, **FLOOR_POINTS, **BACK_WALL_POINTS}


@dataclass(frozen=True)
class Check:
    """One thing the measurement needs in view. kind: 'point' (one court point), 'zone' (a share of a floor grid),
    'count' (at least `need` of a set of points), 'centre' (a point near the frame's middle) or 'level' (roll)."""

    id: str
    what: str
    kind: str
    points: tuple[str, ...] = ()
    lines: tuple[str, ...] = ()  # lines whose pixels near the point count as seeing it
    need: float = 1.0
    why: str = ""


CHECKS_A: tuple[Check, ...] = (
    Check("front_left", "left front corner at floor level", "point", ("front_left",),
          ("front_floor", "left_floor", "front_left_corner"), why="the floor map and the wall map both use it"),
    Check("front_right", "right front corner at floor level", "point", ("front_right",),
          ("front_floor", "right_floor", "front_right_corner"), why="the floor map and the wall map both use it"),
    Check("out_left", "left end of the out line on the front wall", "point", ("out_left",),
          ("front_out", "left_out", "front_left_corner"), why="the wall map needs the out line's two ends"),
    Check("out_right", "right end of the out line on the front wall", "point", ("out_right",),
          ("front_out", "right_out", "front_right_corner"), why="the wall map needs the out line's two ends"),
    Check("short_left", "left end of the short line", "point", ("short_left",), ("short", "left_floor"),
          why="a floor point for the floor map"),
    Check("short_right", "right end of the short line", "point", ("short_right",), ("short", "right_floor"),
          why="a floor point for the floor map"),
    Check("t_point", "the T", "point", ("t_point",), ("short", "half_court"), why="a floor point for the floor map"),
    Check("bounce_zone", "floor 5 to 9 m from the front wall, wall to wall (drive bounces)", "zone",
          need=1.0, lines=("half_court", "left_box_side", "right_box_side", "left_box_back", "right_box_back"),
          why="drives land 5 to 9 m from the front wall (BOUNCE.md)"),
)
CHECKS_B: tuple[Check, ...] = (
    Check("landmarks", "6 or more court landmarks (floor points, back out line ends)", "count",
          tuple(FLOOR_POINTS) + tuple(BACK_WALL_POINTS), need=6, why="twoview calibrates camera B from 6 or more"),
    Check("t_point", "the T", "point", ("t_point",), ("short", "half_court"), why="a landmark every view should hold"),
    Check("hit_spot", "the hitting spot (5.0 m from the front wall, 4.7 m from the left wall, 1 m up) near the "
          "middle of the frame", "centre", why="twoview aims camera B there"),
    Check("level", "the long side level (roll within 3 degrees)", "level", need=3.0,
          why="twoview's camera B is held level"),
)


def checks_for(camera: str) -> tuple[Check, ...]:
    return CHECKS_A if camera == "A" else CHECKS_B


def lines_for(camera: str) -> tuple[Line, ...]:
    """The lines camera A (behind the court, back wall glass) or B (by the front wall, facing back) can see."""
    if camera == "A":
        return tuple(ln for ln in LINES if not ln.back)
    return tuple(ln for ln in LINES if ln.name not in ("tin", "service", "front_out", "front_floor",
                                                         "front_left_corner", "front_right_corner"))


def zone_points() -> np.ndarray:
    return np.array([[x, 0.0, z] for z in ZONE_Z for x in ZONE_X], float)


@dataclass(frozen=True)
class Samples:
    P: np.ndarray  # (n, 3) court points
    D: np.ndarray  # (n, 3) the line's direction
    kind: np.ndarray
    line: np.ndarray  # index into the given lines


def samples(lines: tuple[Line, ...], spacing: float) -> Samples:
    """Points every `spacing` metres along the given lines."""
    P, D, K, I = [], [], [], []
    for i, ln in enumerate(lines):
        a, b = np.asarray(ln.a, float), np.asarray(ln.b, float)
        n = max(2, int(np.ceil(np.linalg.norm(b - a) / spacing)))
        s = (np.arange(n) + 0.5) / n
        P.append(a + s[:, None] * (b - a))
        D.append(np.repeat(((b - a) / np.linalg.norm(b - a))[None], n, axis=0))
        K.append(np.full(n, ln.kind))
        I.append(np.full(n, i))
    return Samples(np.concatenate(P), np.concatenate(D), np.concatenate(K), np.concatenate(I))


SIZES = {"court_length_m": L, "court_width_m": W, "tin_top_m": TIN_M, "service_line_m": SERVICE_LINE_M,
         "front_out_m": FRONT_OUT_M, "back_out_m": BACK_OUT_M, "short_line_front_edge_m": SHORT_LINE_M,
         "line_width_m": LINE_M, "service_box_m": BOX_M, "label": "ASSUMED (standard WSF court, not taped)"}
