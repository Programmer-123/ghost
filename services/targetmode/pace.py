"""How high on the front wall to aim for a landing spot, at each pace. Owner: aryan.

The same length needs a different height at each pace: a harder ball comes back further off the front wall, so it has
to be aimed lower. So a drive is judged by where it lands (a floor zone, targets.py), and the front-wall box is only a
guide. `table()` is that guide, PREDICTED by the repo's ball flight (physics/ball.py) from ASSUMED numbers: a named
contact spot per shot (CONTACTS), three speeds off the racket (PACES) and that module's own estimates of drag and
bounce. For each shot, pace and landing depth it gives the front-wall height that lands there. The web page
(/ghost/target) draws its aim box from this table (app/ghost/target/pace.json, written by `python -m targetmode pace
--write`; a test keeps the two the same). The direction (harder is lower) does not depend on the estimates; the
heights do: with the front wall's bounciness at 0.40 in place of 0.30, a medium drive's height drops by about a
quarter. So the page says PREDICTED and lets the player move the box to where theirs land well.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from physics.ball import COURT_WIDTH_M, ball_speed_from_racket, predict_ball_path

LABEL = "PREDICTED"
# speed off the racket, km/h (ASSUMED: three round numbers across a club player's drives)
PACES: dict[str, float] = {"easy": 110.0, "medium": 130.0, "hard": 160.0}
# where each shot is hit from and how far across the front wall it is aimed: from the forehand side wall, up, from the
# front wall, then the aim across (ASSUMED; the aim is the shot's own preset, shots.py)
CONTACTS: dict[str, tuple[float, float, float, float]] = {
    "straight-drive": (1.0, 0.6, 7.0, 0.8),
    "cross-court-drive": (1.0, 0.6, 7.0, 3.6),
    "volley-drive": (1.0, 1.4, 5.5, 0.8),
}
DEPTHS_M = tuple(4.0 + 0.5 * i for i in range(11))  # first bounce, from the front wall: 4.0 to 9.0 m
ELEVATIONS_DEG = tuple(range(-14, 44))
WEB_TABLE = Path(__file__).resolve().parents[2] / "app" / "ghost" / "target" / "pace.json"


def heights(shot: str, kmh: float, depths: tuple[float, ...] = DEPTHS_M) -> list[float | None]:
    """The front-wall height (m) that lands the first bounce at each depth, or None when that speed never does."""
    x, y, z, aim = CONTACTS[shot]
    contact = (COURT_WIDTH_M - x, y, z)  # a right-hander: the forehand side wall is the right one
    azimuth = math.degrees(math.atan2(x - aim, z))
    racket = kmh / 3.6 / ball_speed_from_racket(1.0)
    pts: list[tuple[float, float]] = []  # (landing depth, wall height), rising with the elevation
    for el in ELEVATIONS_DEG:
        r = predict_ball_path(racket, float(el), azimuth, contact)
        if r["outcome"] in ("tin", "down") or r["landing"] is None:
            continue
        if any(e["type"] == "back_wall" for e in r["events"][:2]):  # reached the back wall before it bounced
            break
        if pts and r["landing"][1] <= pts[-1][0]:  # past the longest ball this speed can hit
            break
        pts.append((r["landing"][1], r["frontWallHeightM"]))
    out: list[float | None] = []
    for d in depths:
        got = None
        for (d0, h0), (d1, h1) in zip(pts, pts[1:]):
            if d0 <= d <= d1:
                got = round(h0 + (h1 - h0) * (d - d0) / (d1 - d0), 2)
                break
        out.append(got)
    return out


def table() -> dict[str, Any]:
    """Every shot's heights by pace and landing depth, as the web page reads them."""
    return {"label": LABEL, "speeds_kmh": PACES, "depths_m": list(DEPTHS_M),
            "heights_m": {s: {p: heights(s, v) for p, v in PACES.items()} for s in CONTACTS}}


def as_json(t: dict[str, Any]) -> str:
    return json.dumps(t, indent=1) + "\n"


__all__ = ["CONTACTS", "DEPTHS_M", "LABEL", "PACES", "WEB_TABLE", "as_json", "heights", "table"]
