"""mapclick's and bounce's minimum rules for a map, as a planner reads them from the marks in frame. Owner: aryan.

The same rules as the code that will read the clicks (tests/test_agreement.py checks both in a separate process,
so nothing here imports mapclick, measure or bounce):
- Front wall map (measure.pilot.wall_homography, mapclick.maps.wall_missing): two of tin, service and out on EACH
  side, at the corner where the front wall meets that side wall.
- Floor map (bounce.floor.solve_clicks and MIN_FLOOR_CLICKS, mapclick.maps.floor_missing): 4 or more named floor
  points, and 7 or more constraints (2 per clicked point, wall marks included; 1 per line click).
"""

from __future__ import annotations

from collections.abc import Iterable

from placement import court

WALL_SIDES = {"left": ("tin_left", "service_left", "out_left"), "right": ("tin_right", "service_right", "out_right")}
WALL_PER_SIDE = 2
MIN_FLOOR_POINTS = 4  # bounce.floor.MIN_FLOOR_CLICKS
MIN_CONSTRAINTS = 7  # bounce.floor.solve_clicks refuses fewer


def wall_missing(names: Iterable[str]) -> str:
    """'' when these marks can make the front wall map, else what is missing, in plain words."""
    have = set(names)
    out = []
    for side, marks in WALL_SIDES.items():
        got = [m for m in marks if m in have]
        if len(got) < WALL_PER_SIDE:
            out.append(f"{side} side has {len(got)} of the {WALL_PER_SIDE} front wall marks needed"
                       f"{' (' + ', '.join(got) + ')' if got else ''}")
    return "; ".join(out)


def floor_missing(names: Iterable[str], line_clicks: int = 0) -> str:
    """'' when these named points can make bounce's clicked floor map, else what is missing."""
    have = set(names)
    floor = [n for n in court.FLOOR_POINTS if n in have]
    cons = 2 * sum(n in court.POINTS for n in have) + int(line_clicks)
    out = []
    if len(floor) < MIN_FLOOR_POINTS:
        out.append(f"the floor map needs {MIN_FLOOR_POINTS} floor points and has {len(floor)}"
                   f"{' (' + ', '.join(floor) + ')' if floor else ''}")
    if cons < MIN_CONSTRAINTS:
        out.append(f"the camera needs {MIN_CONSTRAINTS} constraints and has {cons}")
    return "; ".join(out)


def wall_solvable(names: Iterable[str]) -> bool:
    return wall_missing(names) == ""


def floor_solvable(names: Iterable[str], line_clicks: int = 0) -> bool:
    return floor_missing(names, line_clicks) == ""
