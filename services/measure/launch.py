"""Launch angles for one hit: from where it was struck, where it met the front wall and its flight time.

acoustic.flight.solve_launch finds the launch speed, elevation and direction whose gravity-and-drag flight
(services/physics/ball.py) carries the ball from the contact point to the wall point in the flight time.
measure.build.ball_numbers calls launch_angles whenever a hit has a measured wall point (a hand click in
measure/fixes.py, or the video in measure/wall_point.py), so the angles come from the same contact point,
wall point and flight time as the ball speed beside them.

- Until the video gives each hit's own contact point, the contact point is the taped hitting spot, and
  flags says "launch angles use the taped hitting spot" (as "speed uses the taped hitting spot").
- Only the two angles are kept. The speed columns stay acoustic.flight.estimate_flight's straight-path
  speed with its uncertainty; the solver's own speed (within about 3% of it for a drive) only finds the angles.
- A hit with no wall point gets no angles: an assumed wall point would make them assumed too, and
  measure.build's "wall point not measured yet" already covers both columns.
- A hit with a wall point but no flight time, or whose flight the solver can't fit, keeps both angles empty,
  and flags says "no launch angles: <why>".

Angles use ball.py's convention, as the hit table does (docs/showcase/SHOWCASE.md): launch_elev_deg
+ = upwards, launch_dir_deg 0 = straight at the front wall and + = towards the right wall.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

LAUNCH_COLUMNS = ("launch_elev_deg", "launch_dir_deg")
LAUNCH_TAPED = "launch angles use the taped hitting spot"
NO_LAUNCH = "no launch angles"
NO_LAUNCH_TIME = f"{NO_LAUNCH}: no flight time"
NO_LAUNCH_SOLVE = f"{NO_LAUNCH}: the flight could not be solved"
LAUNCH_REASONS = (LAUNCH_TAPED, NO_LAUNCH)  # what a new solve replaces (measure.fixes._drop also drops "...: why")

LAUNCH_DT_S = 0.002  # the solver's integration step: the angles match its 0.25 ms default to 1e-9 degrees, faster
MAX_RESIDUAL_M = 0.01  # the solved flight must land this close to the wall point...
MAX_RESIDUAL_S = 0.001  # ...and take this close to the flight time, or the hit gets no angles


def launch_angles(contact_xyz: Any, wall_xyz: Any, flight_time_s: float) -> tuple[dict[str, float], list[str]]:
    """({launch_elev_deg, launch_dir_deg}, reasons) for one hit; ({}, [why]) when the flight can't be solved.
    contact_xyz and wall_xyz are court xyz in metres; flight_time_s is the ball's corrected flight time."""
    from acoustic.flight import solve_launch

    try:
        sol = solve_launch(np.asarray(contact_xyz, float), np.asarray(wall_xyz, float), float(flight_time_s),
                           dt=LAUNCH_DT_S)
    except (ValueError, ArithmeticError, TypeError):
        return {}, [NO_LAUNCH_SOLVE]
    elev, az = sol["launch_elev_deg"], sol["launch_dir_deg"]
    if not (math.isfinite(elev) and math.isfinite(az) and abs(sol["residual_m"]) <= MAX_RESIDUAL_M
            and abs(sol["residual_s"]) <= MAX_RESIDUAL_S):
        return {}, [NO_LAUNCH_SOLVE]
    return {"launch_elev_deg": round(float(elev), 3), "launch_dir_deg": round(float(az), 3)}, []
