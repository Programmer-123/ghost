"""The floor map, checked by bounce's own code: the only mapclick file that imports bounce. Owner: aryan.

Everything here calls bounce read only (bounce.court's names, bounce.floor.parse_clicks and solve_clicks, the
label rule in bounce.floor.machine_made and bounce.__main__.label_for, and bounce.__main__.floor_map to re-read a
session), so the clicks are checked by exactly the code that will read the saved floor_px block. Nothing in bounce
changes.

bounce's own test (bounce/tests/test_isolation.py) says nothing outside bounce may import it; this file does, on
purpose and only here, so that test lists this one file until the lead decides (docs/frontier/MAPCLICK.md). Nothing
imports mapclick, so bounce stays out of the coach, the trial runner and the measuring code.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from bounce import court
from bounce import floor as fl
from bounce import io as bio
from bounce.__main__ import floor_map as bounce_floor_map
from bounce.__main__ import label_for
from bounce.camera import Camera, focal_from_fov, look_at

FloorMapError = fl.FloorMapError
FloorMap = fl.FloorMap
POINTS = court.POINTS
FLOOR_POINTS = court.FLOOR_POINTS
WALL_POINTS = court.WALL_POINTS
LINES = court.LINES
MIN_FLOOR_CLICKS = fl.MIN_FLOOR_CLICKS
MEASURED_OK = fl.MEASURED_OK
CLICK_SD_PX = fl.CLICK_SD_PX
MACHINE_WORDS = fl.MACHINE_WORDS
MIN_CONSTRAINTS = 7  # bounce.floor.solve_clicks refuses fewer (2 per point, 1 per line click)
EXTRA_SEGMENTS = {  # painted lines bounce has no name for, drawn on the check only (the service boxes, the out line)
    "box_left_inner": ((court.BOX_INNER_X, 0.0, court.SHORT_Z), (court.BOX_INNER_X, 0.0, court.BOX_BACK_Z)),
    "box_left_back": ((0.0, 0.0, court.BOX_BACK_Z), (court.BOX_INNER_X, 0.0, court.BOX_BACK_Z)),
    "box_right_inner": ((court.W - court.BOX_INNER_X, 0.0, court.SHORT_Z),
                        (court.W - court.BOX_INNER_X, 0.0, court.BOX_BACK_Z)),
    "box_right_back": ((court.W, 0.0, court.BOX_BACK_Z), (court.W - court.BOX_INNER_X, 0.0, court.BOX_BACK_Z)),
    "out": ((0.0, court.OUT_M, 0.0), (court.W, court.OUT_M, 0.0)),
}

__all__ = ["Camera", "focal_from_fov", "look_at", "FloorMapError", "FloorMap"]


def is_floor(name: str) -> bool:
    return court.is_floor(name)


def parse(block: dict[str, Any]) -> tuple[dict[str, np.ndarray], dict[str, list[np.ndarray]]]:
    """bounce.floor.parse_clicks on a floor_px block."""
    return fl.parse_clicks(block)


def provenance(block: dict[str, Any]) -> dict[str, str]:
    return fl.provenance(block)


def machine_made(prov: dict[str, str]) -> str:
    """bounce's own words when the block's source or clicked_by names a machine ('' when nothing does)."""
    return fl.machine_made(prov)


def start_from(raw: dict[str, Any]) -> np.ndarray | None:
    """The fit's starting lens position from session.yaml's phone block, as bounce.__main__.floor_map works it out."""
    hand = str(raw.get("hand", "right")).lower()
    phone = raw.get("phone") or {}
    try:
        fh = float(phone["from_forehand_wall_m"])
        return np.array([court.W - fh if hand == "right" else fh, float(phone["height_m"]),
                         float(phone["from_front_wall_m"])])
    except (KeyError, TypeError, ValueError):
        return None


def solve(points: dict[str, np.ndarray], lines: dict[str, list[np.ndarray]], width: int, height: int,
          start_c: np.ndarray | None, prov: dict[str, str]) -> fl.FloorMap:
    """bounce.floor.solve_clicks as bounce runs it on a block from the session's own pilot_eye.yaml."""
    return fl.solve_clicks(points, lines, width, height, start_c=start_c, from_session=True, prov=prov)


def point_error(cam: Camera, name: str, uv: np.ndarray) -> float:
    """Pixels between a click and where the camera puts the named court point."""
    p = cam.project(np.asarray([POINTS[name]], float))[0]
    return float(np.hypot(*(p - uv))) if np.all(np.isfinite(p)) else math.inf


def _visible(cam: Camera, a: Any, b: Any, n: int = 33) -> list[np.ndarray]:
    """The parts of the 3D segment a-b in front of the lens, as runs of pixels."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    s = np.linspace(0.0, 1.0, n)
    X = a[None, :] + s[:, None] * (b - a)[None, :]
    ok = cam.depth(X) > 0.3
    uv = cam.project(X)
    far = 20.0 * max(cam.width, cam.height)
    ok &= np.all(np.isfinite(uv), axis=1) & np.all(np.abs(uv) < far, axis=1)
    runs, cur = [], []
    for good, q in zip(ok, uv):
        if good:
            cur.append(q)
        elif cur:
            runs.append(np.array(cur))
            cur = []
    if cur:
        runs.append(np.array(cur))
    return [r for r in runs if len(r) >= 2]


def line_error(cam: Camera, line: str, uv: np.ndarray) -> float:
    """Pixels from a click to the projection of the named line (its part in front of the lens)."""
    runs = _visible(cam, *LINES[line], n=65)
    if not runs:
        return math.inf
    u0, u1 = runs[0][0], runs[-1][-1]
    d = u1 - u0
    n = float(np.hypot(*d))
    if n < 1e-9:
        return float(np.hypot(*(uv - u0)))
    return abs(float(d[0] * (uv[1] - u0[1]) - d[1] * (uv[0] - u0[0]))) / n


def overlay(cam: Camera) -> list[list[list[float]]]:
    """Every painted court line and wall join as the camera sees it: pixel polylines for the page."""
    out = []
    for a, b in list(LINES.values()) + list(EXTRA_SEGMENTS.values()):
        for run in _visible(cam, a, b):
            out.append([[round(float(u), 1), round(float(v), 1)] for u, v in run])
    return out


def predicted(cam: Camera, names: list[str]) -> dict[str, list[float]]:
    out = {}
    for n in names:
        p = cam.project(np.asarray([POINTS[n]], float))[0]
        if np.all(np.isfinite(p)):
            out[n] = [round(float(p[0]), 2), round(float(p[1]), 2)]
    return out


def describe(fm: fl.FloorMap) -> dict[str, Any]:
    return fl.describe(fm)


def bounce_label(raw: dict[str, Any], fm: fl.FloorMap, mock: bool = False) -> str:
    """The label bounce gives its numbers with this floor map (bounce.__main__.label_for): MOCK, MEASURED or
    PREDICTED."""
    return label_for(raw, fm, mock)


def read_back_session(folder: Path, spot: str, size: tuple[int, int]) -> fl.FloorMap:
    """The floor map exactly as `python -m bounce --session <folder> --spot <spot>` builds it from the session's
    pilot_eye.yaml (bounce.__main__.floor_map, no --fov, no --autocal)."""
    raw = bio.read_session(folder)
    return bounce_floor_map(folder, raw, spot, size, floor_file=None, autocal=None, fov=None)


def read_back_file(path: Path, folder: Path, raw: dict[str, Any], spot: str, size: tuple[int, int]) -> fl.FloorMap:
    """The floor map as bounce builds it from a clicks file (--floor-file): always PREDICTED, being outside the
    session."""
    return bounce_floor_map(folder, raw, spot, size, floor_file=path, autocal=None, fov=None)
