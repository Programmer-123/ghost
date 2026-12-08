"""The standard squash court as lines autocal can look for: painted bands, wall corners and the wall points.
Owner: aryan.

Court coordinates are the repo's (physics/ball.py, acoustic/geometry.py): x across from the left side wall (0)
to the right side wall (6.40) as you face the front wall, y up from the floor, z from the front wall (0) to the
back wall (9.75). Metres.

Where each size comes from (every one is read from the repo, none is typed here except where said):
    court length 9.75, width 6.40, front-wall out line 4.57, tin top 0.48, back-wall out line 2.13,
    short line 5.44 from the front wall ............................................ physics/ball.py
    front-wall service line 1.78 ................................................... acoustic/geometry.py
    the wall points (both ends of the tin, the service line and the out line) ...... measure/pilot.py
    line width 50 mm, service box 1.60 m inside, short line's back edge 4.26 m from the back wall: World Squash
    court specification as typed in services/twoview/court.py (copied here as numbers; twoview is not imported).
Which edge of a 50 mm band sits at the quoted height is ASSUMED: the tin's TOP edge at 0.48 (physics/ball.py
says "top of the tin"), the LOWER edge of the service line at 1.78 (twoview/court.py), the LOWER edge of the
out lines at 4.57 and 2.13, the FRONT edge of the short line at 5.44 (twoview/court.py: back edge 4.26 m from
the back wall). A court painted the other way moves a line by 5 cm.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from acoustic.geometry import SERVICE_LINE_M
from measure.pilot import KNOWN_WALL_POINTS, WALL_POINTS  # read only; measure never imports autocal
from physics.ball import BACK_OUT_M, COURT_LENGTH_M, COURT_WIDTH_M, FRONT_OUT_M, SHORT_LINE_M, TIN_M

W, L = COURT_WIDTH_M, COURT_LENGTH_M
LINE_M = 0.050  # every painted line is 50 mm wide (WSF, as in twoview/court.py)
SERVICE_BOX_M = 1.60  # inside size of each square service box (WSF, as in twoview/court.py)
SHORT_BACK_M = SHORT_LINE_M + LINE_M  # 5.49 m from the front wall = 4.26 m from the back wall
BOX_BACK_M = SHORT_BACK_M + SERVICE_BOX_M  # inside edge of the boxes' back lines
WALL_TOP_M = 5.64  # height the rendered walls go up to. ASSUMED (the solver does not use it)
CORNER_TOP_M = 4.40  # the wall corners are looked for from the floor up to here (below the out line). ASSUMED

# The wall points of pilot_eye.yaml's wall_px, as court xyz: measure/pilot.py KNOWN_WALL_POINTS gives
# (metres from the left wall, height) on the front wall (z = 0).

WALL_XYZ: dict[str, tuple[float, float, float]] = {k: (float(v[0]), float(v[1]), 0.0)
                                                    for k, v in KNOWN_WALL_POINTS.items()}
FOUR_WALL_POINTS = tuple(WALL_POINTS)  # tin_left, tin_right, service_left, service_right
RIDGE, STEP = 0, 1  # a painted band (a thin line darker and redder than round it) or a corner between surfaces


@dataclass(frozen=True)
class Line:
    """One straight court feature: a painted band's centre line, or the edge where two surfaces meet."""

    name: str
    a: tuple[float, float, float]
    b: tuple[float, float, float]
    kind: int  # RIDGE or STEP
    family: str  # front, side, floor or corner: which surface it is on

    def points(self, spacing: float) -> tuple[np.ndarray, np.ndarray]:
        """Points every `spacing` metres along the line (ends inset by half a step) and its unit direction."""
        a, b = np.asarray(self.a, float), np.asarray(self.b, float)
        n = max(2, int(np.ceil(np.linalg.norm(b - a) / spacing)))
        s = (np.arange(n) + 0.5) / n
        d = (b - a) / np.linalg.norm(b - a)
        return a + s[:, None] * (b - a), np.repeat(d[None], n, axis=0)


def _band(lo: float) -> float:
    return lo + LINE_M / 2.0


H = LINE_M / 2.0
LINES: tuple[Line, ...] = (
    # front wall (z = 0)
    Line("tin", (0.0, TIN_M - H, 0.0), (W, TIN_M - H, 0.0), RIDGE, "front"),
    Line("service", (0.0, _band(SERVICE_LINE_M), 0.0), (W, _band(SERVICE_LINE_M), 0.0), RIDGE, "front"),
    Line("front_out", (0.0, _band(FRONT_OUT_M), 0.0), (W, _band(FRONT_OUT_M), 0.0), RIDGE, "front"),
    # side walls: the out line slopes from the front-wall out line to the back-wall out line
    Line("left_out", (0.0, _band(FRONT_OUT_M), 0.0), (0.0, _band(BACK_OUT_M), L), RIDGE, "side"),
    Line("right_out", (W, _band(FRONT_OUT_M), 0.0), (W, _band(BACK_OUT_M), L), RIDGE, "side"),
    # floor (y = 0)
    Line("short", (0.0, 0.0, _band(SHORT_LINE_M)), (W, 0.0, _band(SHORT_LINE_M)), RIDGE, "floor"),
    Line("half_court", (W / 2, 0.0, SHORT_BACK_M), (W / 2, 0.0, L), RIDGE, "floor"),
    Line("left_box_side", (SERVICE_BOX_M + H, 0.0, SHORT_BACK_M), (SERVICE_BOX_M + H, 0.0, BOX_BACK_M + LINE_M),
         RIDGE, "floor"),
    Line("left_box_back", (0.0, 0.0, BOX_BACK_M + H), (SERVICE_BOX_M + LINE_M, 0.0, BOX_BACK_M + H), RIDGE, "floor"),
    Line("right_box_side", (W - SERVICE_BOX_M - H, 0.0, SHORT_BACK_M),
         (W - SERVICE_BOX_M - H, 0.0, BOX_BACK_M + LINE_M), RIDGE, "floor"),
    Line("right_box_back", (W - SERVICE_BOX_M - LINE_M, 0.0, BOX_BACK_M + H), (W, 0.0, BOX_BACK_M + H), RIDGE,
         "floor"),
    # corners between surfaces (no paint: a change of brightness)
    Line("front_left_corner", (0.0, 0.0, 0.0), (0.0, CORNER_TOP_M, 0.0), STEP, "corner"),
    Line("front_right_corner", (W, 0.0, 0.0), (W, CORNER_TOP_M, 0.0), STEP, "corner"),
    Line("front_floor", (0.0, 0.0, 0.0), (W, 0.0, 0.0), STEP, "corner"),
    Line("left_floor", (0.0, 0.0, 0.0), (0.0, 0.0, L), STEP, "corner"),
    Line("right_floor", (W, 0.0, 0.0), (W, 0.0, L), STEP, "corner"),
)
LINE_NAMES = tuple(ln.name for ln in LINES)

# Painted bands as rectangles (four corners each, court xyz) for the renderer. The tin board below the tin line
# is drawn separately.
BANDS: dict[str, np.ndarray] = {}


def _rect(p0: tuple, p1: tuple, p2: tuple, p3: tuple) -> np.ndarray:
    return np.array([p0, p1, p2, p3], float)


def _make_bands() -> None:
    t0, s0, o0 = TIN_M - LINE_M, SERVICE_LINE_M, FRONT_OUT_M
    for name, lo in (("tin", t0), ("service", s0), ("front_out", o0)):
        BANDS[name] = _rect((0, lo, 0), (W, lo, 0), (W, lo + LINE_M, 0), (0, lo + LINE_M, 0))
    for name, x in (("left_out", 0.0), ("right_out", W)):
        BANDS[name] = _rect((x, FRONT_OUT_M, 0), (x, BACK_OUT_M, L), (x, BACK_OUT_M + LINE_M, L),
                            (x, FRONT_OUT_M + LINE_M, 0))
    z0, z1 = SHORT_LINE_M, SHORT_BACK_M
    BANDS["short"] = _rect((0, 0, z0), (W, 0, z0), (W, 0, z1), (0, 0, z1))
    BANDS["half_court"] = _rect((W / 2 - H, 0, z1), (W / 2 + H, 0, z1), (W / 2 + H, 0, L), (W / 2 - H, 0, L))
    xb, zb = SERVICE_BOX_M, BOX_BACK_M
    zt = zb + LINE_M
    BANDS["left_box_side"] = _rect((xb, 0, z1), (xb + LINE_M, 0, z1), (xb + LINE_M, 0, zt), (xb, 0, zt))
    BANDS["left_box_back"] = _rect((0, 0, zb), (xb + LINE_M, 0, zb), (xb + LINE_M, 0, zt), (0, 0, zt))
    xr = W - SERVICE_BOX_M
    BANDS["right_box_side"] = _rect((xr - LINE_M, 0, z1), (xr, 0, z1), (xr, 0, zt), (xr - LINE_M, 0, zt))
    BANDS["right_box_back"] = _rect((xr - LINE_M, 0, zb), (W, 0, zb), (W, 0, zt), (xr - LINE_M, 0, zt))


_make_bands()


SURFACE_NORMAL = {"front": (0.0, 0.0, 1.0), "side": (1.0, 0.0, 0.0), "floor": (0.0, 1.0, 0.0),
                  "corner": (0.0, 0.0, 0.0)}


def band_side(name: str) -> np.ndarray:
    """The unit vector across a painted band, in its surface: the way a band painted off its plan moves."""
    ln = LINES[LINE_NAMES.index(name)]
    d = np.asarray(ln.b, float) - np.asarray(ln.a, float)
    return np.cross(np.asarray(SURFACE_NORMAL[ln.family]), d / np.linalg.norm(d))


@dataclass(frozen=True)
class Samples:
    """Points along the court's lines: position, unit direction, kind (RIDGE or STEP) and line index."""

    P: np.ndarray
    D: np.ndarray
    kind: np.ndarray
    line: np.ndarray


def samples(spacing: float, names: tuple[str, ...] | None = None) -> Samples:
    """Points every `spacing` metres along every court line (or the named ones)."""
    P, D, K, I = [], [], [], []
    for i, ln in enumerate(LINES):
        if names is not None and ln.name not in names:
            continue
        p, d = ln.points(spacing)
        P.append(p)
        D.append(d)
        K.append(np.full(len(p), ln.kind))
        I.append(np.full(len(p), i))
    return Samples(np.concatenate(P), np.concatenate(D), np.concatenate(K), np.concatenate(I))


def wall_points(names: tuple[str, ...] = FOUR_WALL_POINTS) -> np.ndarray:
    """Court xyz (n, 3) of named wall points."""
    return np.array([WALL_XYZ[n] for n in names], float)


def to_phone_block(xyz: np.ndarray, hand: str = "right") -> dict[str, float]:
    """Court xyz of the lens as session.yaml's phone block (acoustic/geometry.py geometry_from_dict, inverted)."""
    x, y, z = (float(v) for v in xyz)
    return {"from_front_wall_m": z, "from_forehand_wall_m": W - x if hand == "right" else x, "height_m": y}


def from_phone_block(block: dict, hand: str = "right") -> np.ndarray:
    """session.yaml's phone block as court xyz, the same rule as acoustic/geometry.py geometry_from_dict."""
    fh = float(block["from_forehand_wall_m"])
    return np.array([W - fh if hand == "right" else fh, float(block["height_m"]), float(block["from_front_wall_m"])])


DIMENSIONS = {"court_length_m": L, "court_width_m": W, "tin_top_m": TIN_M, "service_line_m": SERVICE_LINE_M,
              "front_out_m": FRONT_OUT_M, "back_out_m": BACK_OUT_M, "short_line_front_edge_m": SHORT_LINE_M,
              "short_line_from_back_wall_m": round(L - SHORT_BACK_M, 4), "line_width_m": LINE_M,
              "service_box_m": SERVICE_BOX_M}
