"""Which of a caller's court points one or more placements see, for another package to ask by command line.
Owner: aryan.

    python -m placement cover --points FILE.json        (FILE.json may be - for standard input)

Nothing imports placement (tests/test_isolation.py), so a package that needs the camera model's verdict on its own
points (target mode: is a block's front-wall box or floor landing zone in view?) runs this command and reads its
JSON. The input names each placement and each point set:

    {"placements": {"centre": {"lens": "0.5x", "from_forehand_wall_m": 3.2, "from_front_wall_m": 9.6,
                               "height_m": 2.3, "yaw_deg": 0, "pitch_deg": -35, "width": 3840, "height": 2160,
                               "hand": "right"}},
     "points": {"floor zone": [[0.5, 0.0, 7.6], ...]}}

A point is [from the forehand side wall, up from the floor, from the front wall], metres, so the caller never needs
placement's own x (from the left wall); `hand` mirrors it, as everywhere in placement. A placement may give
`hfov_deg` (a measured field of view) instead of a lens preset's, and `behind_glass_m` instead of
`from_front_wall_m`. A point is in view when it sits at least MARGIN_PX inside every edge of the frame (the same
rule as every requirement in evaluate.py). The output gives, per placement, each set's insets and in-view flags and
counts, and the placement's own checks from evaluate() (wall map, floor map, whole body, ball width at the wall).
Every number is the geometric model's: PREDICTED, from ASSUMED inputs. Report only.
"""

from __future__ import annotations

import json
import math
from typing import Any

import numpy as np

from placement import court
from placement.camera import OUTSIDE, insets
from placement.evaluate import PlacementError, evaluate, make
from placement.lenses import MARGIN_PX

KEYS = ("lens", "from_forehand_wall_m", "from_front_wall_m", "behind_glass_m", "height_m", "yaw_deg", "pitch_deg",
        "width", "height", "hand", "hfov_deg")
MAX_POINTS = 2000  # in all sets together: a caller's grids, not a search


def _num(v: Any, where: str) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
        raise PlacementError(f"{where} must be a number (got {v!r})")
    return float(v)


def placement_from(name: str, spec: Any) -> Any:
    """One placement from the input's record, checked by evaluate.make's own rules."""
    if not isinstance(spec, dict):
        raise PlacementError(f"placement {name!r}: expected a mapping of {', '.join(KEYS)}")
    extra = sorted(str(k) for k in spec if k not in KEYS)
    if extra:
        raise PlacementError(f"placement {name!r}: unknown key(s) {extra}; use {', '.join(KEYS)}")
    for k in ("from_forehand_wall_m", "height_m"):
        if k not in spec:
            raise PlacementError(f"placement {name!r}: {k} is missing")
    hand = spec.get("hand", "right")
    if hand not in ("right", "left"):
        raise PlacementError(f"placement {name!r}: hand must be right or left (got {hand!r})")
    kw: dict[str, Any] = {k: _num(spec[k], f"placement {name!r} {k}") for k in
                          ("from_front_wall_m", "behind_glass_m", "yaw_deg", "pitch_deg", "hfov_deg") if k in spec}
    width = int(_num(spec.get("width", 1920), f"placement {name!r} width"))
    height = int(_num(spec.get("height", 1080), f"placement {name!r} height"))
    return make(str(spec.get("lens", "1x")), from_forehand_m=_num(spec["from_forehand_wall_m"], "from_forehand_wall_m"),
                height_m=_num(spec["height_m"], "height_m"), yaw_deg=kw.get("yaw_deg", 0.0),
                pitch_deg=kw.get("pitch_deg", 0.0), from_front_m=kw.get("from_front_wall_m"),
                behind_glass_m=kw.get("behind_glass_m"), hfov_deg=kw.get("hfov_deg"), width=width, height=height,
                hand=hand)


def points_from(raw: Any) -> dict[str, np.ndarray]:
    """The input's point sets as arrays of [from the forehand wall, up, from the front wall], checked."""
    if not isinstance(raw, dict) or not raw:
        raise PlacementError("points: expected a mapping of set name to a list of [across, up, along] points")
    out, total = {}, 0
    for name, pts in raw.items():
        if not isinstance(pts, list) or not pts:
            raise PlacementError(f"points {name!r}: expected a non-empty list of [across, up, along] points")
        arr = []
        for p in pts:
            if not isinstance(p, (list, tuple)) or len(p) != 3:
                raise PlacementError(f"points {name!r}: each point is [from the forehand wall, up, from the front "
                                     f"wall] in metres (got {p!r})")
            arr.append([_num(v, f"points {name!r}") for v in p])
        total += len(arr)
        out[str(name)] = np.array(arr, float)
    if total > MAX_POINTS:
        raise PlacementError(f"points: {total} points is more than {MAX_POINTS}; send a coarser grid")
    return out


def cover(request: Any) -> dict[str, Any]:
    """The answer for one request (module doc): per placement, its checks and each point set's view."""
    if not isinstance(request, dict):
        raise PlacementError("the request must be a JSON object with placements and points")
    pls = request.get("placements")
    if not isinstance(pls, dict) or not pls:
        raise PlacementError("placements: expected a mapping of name to a placement")
    sets = points_from(request.get("points"))
    out: dict[str, Any] = {}
    for name, spec in pls.items():
        pl = placement_from(str(name), spec)
        cam = pl.cam()
        rep = evaluate(pl)
        views = {}
        for sname, pts in sets.items():
            X = np.c_[[court.forehand_x(float(a), pl.hand) for a in pts[:, 0]], pts[:, 1], pts[:, 2]]
            ins = insets(X - cam.C, cam.R[None], cam.f, cam.width, cam.height)[0]
            ok = ins >= MARGIN_PX
            views[sname] = {"in_view": [bool(v) for v in ok], "n_in_view": int(ok.sum()), "n_points": int(ok.size),
                            "inset_px": [None if i <= OUTSIDE / 2 else round(float(i), 1) for i in ins]}
        out[str(name)] = {
            "placement": rep["placement"],
            "checks": {"wall_map": rep["wall"]["solvable"], "wall_marks": rep["wall"]["n_in_frame"],
                       "floor_map": rep["floor"]["solvable"], "floor_points": rep["floor"]["n_in_frame"],
                       "floor_seen_to_z_m": rep["floor"]["floor_seen_to_z_m"],
                       "body": rep["body"]["all_in_view"], "ball_px": rep["ball"]["px_at_target"],
                       "ball_verdict": rep["ball"]["verdict"]},
            "sets": views}
    return {"tool": "placement", "report_only": True, "label": "PREDICTED", "margin_px": MARGIN_PX,
            "what": "which of the caller's court points each placement sees (pinhole model, ASSUMED lens)",
            "placements": out}


def read_request(text: str) -> Any:
    try:
        return json.loads(text)
    except ValueError as exc:
        raise PlacementError(f"the points file is not JSON ({exc})") from exc


__all__ = ["cover", "placement_from", "points_from", "read_request"]
