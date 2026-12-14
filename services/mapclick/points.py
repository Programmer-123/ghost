"""The guided list of marks to click: front wall marks, floor points and lines, in plain words. Owner: aryan.

Names come from the code that reads them: the front wall's from measure/pilot.py (KNOWN_WALL_POINTS, the layout
of pilot_eye.yaml wall_px, plus the taped cross), the floor's and the lines' from bounce/court.py (via
mapclick.floormap). Left and right are as seen in the frame: the phone faces the front wall, so left is the left
wall. Floor points sit on the middle of painted lines; wall points on the top edge of the tin, service and out lines.
"""

from __future__ import annotations

from dataclasses import dataclass

from measure.pilot import KNOWN_WALL_POINTS

from mapclick import floormap as fm

CROSS = "cross"
WALL_ORDER = ("tin_left", "tin_right", "service_left", "service_right", "out_left", "out_right")
FLOOR_ORDER = ("front_left", "front_right", "short_left", "short_right", "t_point", "box_left_front",
               "box_right_front", "box_left_corner", "box_right_corner", "box_left_wall", "box_right_wall",
               "back_left", "back_right", "half_back")
LINE_ORDER = ("front_floor", "short", "half", "left_floor", "right_floor", "back_floor", "tin", "service",
              "front_left_corner", "front_right_corner")

_EDGE = {"tin": "the top edge of the tin (0.48 m up)", "service": "the top edge of the service line (1.78 m up)",
         "out": "the top edge of the out line (4.57 m up)"}
HELP: dict[str, str] = {}
for _n in WALL_ORDER:
    _line, _side = _n.split("_")
    HELP[_n] = f"Front wall: {_EDGE[_line]} where it meets the {_side} side wall."
HELP[CROSS] = ("Front wall: the centre of the taped cross, if there is one. Optional: it checks the wall map "
               "against the cross's tape-measured place in session.yaml.")
HELP.update({
    "front_left": "Floor: the front-left corner, where the front wall, the left wall and the floor meet.",
    "front_right": "Floor: the front-right corner, where the front wall, the right wall and the floor meet.",
    "short_left": "Floor: where the middle of the short line meets the left wall.",
    "short_right": "Floor: where the middle of the short line meets the right wall.",
    "t_point": "Floor: the T, where the middle of the half-court line meets the middle of the short line.",
    "box_left_front": "Floor: the left service box's front inner corner (middle of its inner line on the middle of "
                      "the short line).",
    "box_right_front": "Floor: the right service box's front inner corner (middle of its inner line on the middle "
                       "of the short line).",
    "box_left_corner": "Floor: the left service box's back inner corner (middle of its inner line on the middle of "
                       "its back line).",
    "box_right_corner": "Floor: the right service box's back inner corner (middle of its inner line on the middle "
                        "of its back line).",
    "box_left_wall": "Floor: where the middle of the left service box's back line meets the left wall.",
    "box_right_wall": "Floor: where the middle of the right service box's back line meets the right wall.",
    "back_left": "Floor: the back-left corner, where the back wall, the left wall and the floor meet (often out "
                 "of view).",
    "back_right": "Floor: the back-right corner, where the back wall, the right wall and the floor meet (often "
                  "out of view).",
    "half_back": "Floor: where the middle of the half-court line meets the back wall (often out of view).",
})
LINE_HELP = {
    "front_floor": "where the front wall meets the floor", "left_floor": "where the left wall meets the floor",
    "right_floor": "where the right wall meets the floor", "back_floor": "where the back wall meets the floor",
    "short": "the middle of the short line", "half": "the middle of the half-court line",
    "tin": "the top edge of the tin", "service": "the top edge of the service line",
    "front_left_corner": "the corner where the front wall meets the left wall, at any height",
    "front_right_corner": "the corner where the front wall meets the right wall, at any height",
}
for _ln, _what in LINE_HELP.items():
    HELP[f"line:{_ln}"] = (f"Line: click anywhere on {_what}, as many places as you like. Use it when a corner "
                           "is hidden. Two or more clicks far apart help most.")


@dataclass(frozen=True)
class Item:
    id: str  # a point's name, or "line:<name>"
    kind: str  # "point" or "line"
    group: str  # "wall", "floor" or "line"
    name: str
    help: str
    optional: bool


def items() -> list[Item]:
    """Every mark in the order the page asks for them."""
    out = [Item(n, "point", "wall", n, HELP[n], False) for n in WALL_ORDER]
    out.append(Item(CROSS, "point", "wall", CROSS, HELP[CROSS], True))
    out += [Item(n, "point", "floor", n, HELP[n], False) for n in FLOOR_ORDER]
    out += [Item(f"line:{n}", "line", "line", n, HELP[f"line:{n}"], True) for n in LINE_ORDER]
    return out


def check_names() -> list[str]:
    """Problems if the lists here no longer match the code that reads the clicks ([] when they match)."""
    problems = []
    if set(WALL_ORDER) != set(KNOWN_WALL_POINTS):
        problems.append("WALL_ORDER is not measure.pilot.KNOWN_WALL_POINTS")
    if set(WALL_ORDER) != set(fm.WALL_POINTS):
        problems.append("WALL_ORDER is not bounce.court.WALL_POINTS")
    if set(FLOOR_ORDER) != set(fm.FLOOR_POINTS):
        problems.append("FLOOR_ORDER is not bounce.court.FLOOR_POINTS")
    if set(LINE_ORDER) != set(fm.LINES):
        problems.append("LINE_ORDER is not bounce.court.LINES")
    for n in WALL_ORDER:
        if tuple(KNOWN_WALL_POINTS[n]) != (fm.WALL_POINTS[n][0], fm.WALL_POINTS[n][1]):
            problems.append(f"{n}: measure and bounce put it in different places")
    return problems
