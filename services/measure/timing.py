"""When a hit happened, from when it was heard. Owner: aryan.

The hit table's t_contact_s and t_wall_s are when the racket's sound and the front wall's sound
REACHED THE PHONE, in seconds on the clip's audio clock (acoustic.run's onsets). They keep that
meaning everywhere: acoustic.flight takes the flight time as their gap less the difference in the two
sounds' travel, (d3 - d2) / c, and measure/fixes.py writes a hand-clicked frame back as the frame's
time plus the sound's travel, so a hand-fixed time means the same.

Each sound was made earlier than the phone heard it, by its travel time to the phone: d2 / c for the
racket (d2 = contact to phone) and d3 / c for the front wall (d3 = wall point to phone), with the
distances from the session geometry (acoustic/geometry.py) and c its speed of sound. From spot A at
the back wall that is about 15 ms for the racket and 29 ms for the wall: 3.5 and 7 frames at 240 fps.
So everything that looks at the video or the watch at a hit uses the moment the sound was made, never
the moment it was heard:

    contact_frame   the frame nearest t_contact_s - d2 / c (measure.build). A hand-clicked contact
                    frame is that moment by definition.
    body numbers    posed around, and read at, t_contact_s - d2 / c (measure/body.py).
    watch numbers   read at t_contact_s less the sound delay the watch's clock was fitted with
                    (measure/watch.py). sync.run matches the watch's knocks to the heard sounds less
                    d2 / c, so the fitted clock line already maps the moment of contact.
    wall frame      the frame nearest t_wall_s - d3 / c (the fix page's opening frame in
                    measure/fixes.py, and the pilot report's eye check in measure/pilot.py).
    skeleton files  swings/<hit_id>.json's contactFrame (measure/hit_files.py). The file records the
                    racket sound's travel it used (metadata.sound_travel_s), so a reader holding the hit
                    table's t_contact_s, a hand-fixed one included, gets the moment of contact with
                    moment_of_contact(t_contact_s, swing).

Putting hits in order and minutes_since_warmup use t_contact_s as it is: 15 ms changes neither.

The contact point is the taped hitting spot until the video gives one. The wall point is the hit's own
(wall_x_m, wall_y_m) when it has one, else the session's target. Using the target instead changes d3 by
at most the distance between the two points (3 ms a metre), and usually by much less, because the phone
stands far behind both.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def travel_s(geo: Any, wall_point: np.ndarray | None = None) -> tuple[float, float]:
    """(racket sound's, front wall sound's) travel time to the phone, in seconds, from the session geometry.

    wall_point: where the ball struck the front wall (court x, y, z); None = the session's target."""
    d = geo.distances(wall_point)
    return float(d["d2_m"]) / geo.c, float(d["d3_m"]) / geo.c


def row_wall_point(geo: Any, row: dict[str, Any]) -> np.ndarray | None:
    """The hit's wall point (court x, y, z) from its wall_x_m (from the side wall on the forehand side) and
    wall_y_m (above the floor), or None when it has none."""
    x, y = row.get("wall_x_m"), row.get("wall_y_m")
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in (x, y)):
        return None
    return np.array([geo.x_from_forehand(float(x)), float(y), 0.0])


def _finite(x: Any) -> float | None:
    """x as a float when it is a real finite number (numpy's included), else None (NaN, None, bools, junk)."""
    if isinstance(x, bool) or x is None:
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def moment_of_contact(t_contact_s: Any, swing: dict[str, Any]) -> float | None:
    """The moment of contact on a skeleton file's clock, from the hit table's t_contact_s (when the racket's
    sound reached the phone): t_contact_s less the racket sound's travel the file records
    (metadata.sound_travel_s, written by measure.build). A file without one is taken at t_contact_s as it is.
    None when t_contact_s is missing or not a finite number."""
    tc = _finite(t_contact_s)
    if tc is None:
        return None
    travel = _finite((swing.get("metadata") or {}).get("sound_travel_s"))
    return tc - (travel or 0.0)


__all__ = ["moment_of_contact", "row_wall_point", "travel_s"]
