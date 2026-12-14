"""The live check of a person's clicks, and the blocks that are saved from them. Owner: aryan.

Two maps, each fitted by the code that will read the saved block (read only, nothing reimplemented):

- Front wall: measure.pilot.wall_homography (the map measure.fixes.wall_map and measure.wall_point use) from the
  wall marks. Each clicked mark's error is the pixel distance from its click to where the map puts it. Four marks
  fix the map exactly, so their errors are 0 and say nothing: a fifth and sixth mark (the out line) make it a check.
  With session.yaml's tape-measured cross and a cross click, measure.pilot.wall_mapping_check says how far off the
  map puts the cross.
- Floor (the phone's camera): bounce.floor.solve_clicks from every named court point and line click, wall marks
  included (mapclick.floormap). Each click's error is the pixel distance to the camera's projection of its point,
  or to its line. A camera has 7 numbers, so with 8 or more clicked points every click is checked.

A click is flagged when its error is over flag_px (3 times bounce's assumed click error, CLICK_SD_PX, scaled to the
frame size). Mis-clicks are found one at a time: the worst click over the bar is set aside, the map is fitted
again without it, and its error is then measured against that map, so one bad click does not drag the good ones
over the bar. The saved map still uses every click that is not skipped: re-click a flagged mark, or skip it.

This checks only that the clicks agree with one camera and one wall. It cannot tell who clicked, or that a click
is on the right mark when the map agrees with it.
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Any, Callable

import numpy as np

from measure.fixes import wall_map
from measure.pilot import KNOWN_WALL_POINTS, PilotError, apply_h, wall_homography, wall_mapping_check

from mapclick import floormap as fm
from mapclick import points as pt

SOURCE = "hand-clicked"
FLAG_SD = 3.0  # flag a click whose error is over 3 click sds. ASSUMED
MAX_SET_ASIDE = 3  # mis-clicks looked for one at a time, at most this many
WALL_LINES_M = {  # front wall segments drawn from the wall map, in (metres from the left wall, height)
    "tin": ((0.0, 0.48), (6.40, 0.48)), "service": ((0.0, 1.78), (6.40, 1.78)), "out": ((0.0, 4.57), (6.40, 4.57)),
    "floor": ((0.0, 0.0), (6.40, 0.0)), "left_corner": ((0.0, 0.0), (0.0, 4.57)),
    "right_corner": ((6.40, 0.0), (6.40, 4.57)),
}
PLAIN_NOTE = ("a person's clicks, made with mapclick; mapclick cannot verify who clicked them or that each "
              "click is on the right mark")

Pixel = tuple[float, float]


def flag_px(width: int, height: int) -> float:
    """The flag bar in pixels: FLAG_SD x bounce's CLICK_SD_PX (2 px at 1080p), scaled to the frame's short side."""
    return round(max(2.0, FLAG_SD * fm.CLICK_SD_PX * min(width, height) / 1080.0), 2)


# ---- what is missing --------------------------------------------------------------------------------------------

def wall_missing(points: dict[str, Pixel]) -> str:
    """'' when the wall marks can make a map, else which marks to click (measure.pilot.wall_homography's rule:
    two of tin, service and out on each side)."""
    out = []
    for side in ("left", "right"):
        names = [n for n in pt.WALL_ORDER if n.endswith("_" + side)]
        have = [n for n in names if n in points]
        if len(have) < 2:
            todo = [n for n in names if n not in points]
            out.append(f"{side} side has {len(have)} of the 2 wall marks needed"
                       f"{' (' + ', '.join(have) + ')' if have else ''}: click {2 - len(have)} more of "
                       + ", ".join(todo))
    return "; ".join(out)


def floor_constraints(points: dict[str, Pixel], lines: dict[str, list[Pixel]]) -> int:
    return 2 * sum(n in fm.POINTS for n in points) + sum(len(v) for v in lines.values())


def floor_missing(points: dict[str, Pixel], lines: dict[str, list[Pixel]]) -> str:
    """'' when the clicks can make a clicked floor map (bounce: 4 or more floor points and 7 or more constraints),
    else what to click."""
    have = [n for n in pt.FLOOR_ORDER if n in points]
    out = []
    if len(have) < fm.MIN_FLOOR_CLICKS:
        todo = [n for n in pt.FLOOR_ORDER if n not in points]
        out.append(f"the floor map needs {fm.MIN_FLOOR_CLICKS} floor points and has {len(have)}"
                   f"{' (' + ', '.join(have) + ')' if have else ''}: click {fm.MIN_FLOOR_CLICKS - len(have)} more "
                   "of " + ", ".join(todo))
    n = floor_constraints(points, lines)
    if n < fm.MIN_CONSTRAINTS:
        out.append(f"the camera needs {fm.MIN_CONSTRAINTS} constraints (2 per point, 1 per line click) and has {n}")
    return "; ".join(out)


# ---- finding mis-clicks one at a time ---------------------------------------------------------------------------

def set_aside(ids: list[str], fit: Callable[[list[str]], Any], errors: Callable[[Any, list[str]], dict[str, float]],
              can_drop: Callable[[list[str]], bool], bar: float, tries: int = 3) -> tuple[Any, dict[str, float],
                                                                                         list[str], str]:
    """The fit without the mis-clicks, every click's error against it, the clicks set aside, and why the fit of
    them all failed ('' when it did not). fit raises ValueError when it cannot fit.

    While some click is over the bar, each of the `tries` worst clicks is left out in turn and the rest fitted
    again; the click whose leaving out makes the rest agree best is set aside. A click is set aside only when the
    rest still over-determine the map (can_drop), so the rest can vouch for each other."""
    active, aside, why_all = list(ids), [], ""

    def best_drop(cands: list[str]) -> tuple[float, str, Any] | None:
        best = None
        for i in cands:
            rest = [j for j in active if j != i]
            if not can_drop(rest):
                continue
            try:
                m = fit(rest)
            except ValueError:
                continue
            e = errors(m, rest)
            worst = max(e.values()) if e else 0.0
            if best is None or worst < best[0] - 1e-9:
                best = (worst, i, m)
        return best

    try:
        model = fit(active)
    except ValueError as exc:  # the fit of every click failed: find the click whose leaving out makes it fit best
        why_all = str(exc)
        got = best_drop(list(ids))
        if got is None:
            return None, {}, [], why_all
        _, worst, model = got
        active.remove(worst)
        aside.append(worst)
    while len(aside) < MAX_SET_ASIDE:
        e = errors(model, active)
        if not e or max(e.values()) <= bar:
            break
        got = best_drop(sorted(e, key=lambda k: -e[k])[:tries])
        if got is None:
            break
        _, worst, model = got
        active.remove(worst)
        aside.append(worst)
    return model, errors(model, ids), aside, why_all


# ---- the front wall ---------------------------------------------------------------------------------------------

def _wall_ok(names: list[str]) -> bool:
    """The marks left can still map the wall and check each other: two per side, and five or more in all."""
    return len(names) >= 5 and all(sum(n.endswith("_" + s) for n in names) >= 2 for s in ("left", "right"))


def check_wall(points: dict[str, Pixel], bar: float, raw: dict[str, Any] | None = None) -> dict[str, Any]:
    clicks = {n: list(points[n]) for n in pt.WALL_ORDER if n in points}
    missing = wall_missing(points)
    out: dict[str, Any] = {"ok": False, "missing": missing, "errors": {}, "flagged": [], "lines": [], "pred": {}}
    if missing:
        out["why"] = "not enough wall marks yet: " + missing
        return out

    def fit(ids: list[str]) -> np.ndarray:
        h, _ = wall_homography({k: clicks[k] for k in ids})
        return h

    def errors(h: np.ndarray, ids: list[str]) -> dict[str, float]:
        hi = np.linalg.inv(h)
        return {k: float(np.hypot(*(apply_h(hi, [KNOWN_WALL_POINTS[k]])[0] - np.asarray(clicks[k])))) for k in ids}

    try:
        h_all, names = wall_homography(clicks)
    except PilotError as exc:
        out["why"] = f"measure.pilot.wall_homography refused the wall marks: {exc}"
        return out
    _, errs, aside, _ = set_aside(list(names), fit, errors, _wall_ok, bar, tries=len(names))
    hi = np.linalg.inv(h_all)
    out.update(ok=True, why="", names=list(names), exact=len(names) == 4,
               errors={k: round(v, 2) for k, v in errs.items()},
               flagged=sorted(set(aside) | {k for k, v in errs.items() if v > bar}),
               pred={k: [round(float(c), 2) for c in apply_h(hi, [KNOWN_WALL_POINTS[k]])[0]] for k in names},
               lines=[[[round(float(c), 1) for c in q] for q in apply_h(hi, list(seg))]
                      for seg in WALL_LINES_M.values()])
    if out["exact"]:
        out["note"] = ("4 wall marks fix the wall map exactly, so their errors are 0 and check nothing here: click "
                       "the out line's ends too, or rely on the camera check below")
    out["cross"] = cross_check(points, h_all, raw or {})
    return out


def cross_check(points: dict[str, Pixel], h: np.ndarray, raw: dict[str, Any]) -> dict[str, Any] | None:
    """How far the wall map puts the clicked cross from session.yaml's tape-measured cross
    (measure.pilot.wall_mapping_check), and where the map puts the taped cross in the frame."""
    cross = raw.get("cross") if isinstance(raw.get("cross"), dict) else None
    if cross is None:
        return None
    try:
        fh, ht = float(cross["from_forehand_wall_m"]), float(cross["height_m"])
    except (KeyError, TypeError, ValueError):
        return None
    hand = str(raw.get("hand", "right")).lower()
    x_left = 6.40 - fh if hand == "right" else fh
    out: dict[str, Any] = {"taped_px": [round(float(c), 2) for c in apply_h(np.linalg.inv(h), [[x_left, ht]])[0]]}
    if pt.CROSS in points:
        clicks = {n: list(points[n]) for n in (*pt.WALL_ORDER, pt.CROSS) if n in points}
        try:
            out.update(wall_mapping_check(clicks, fh, ht, hand))
        except PilotError as exc:
            out["error"] = str(exc)
    return out


# ---- the floor (the phone's camera) -----------------------------------------------------------------------------

def _items(points: dict[str, Pixel], lines: dict[str, list[Pixel]]) -> dict[str, tuple[str, str, np.ndarray]]:
    """Every click the camera fit uses: id -> (kind, name, pixel)."""
    out = {n: ("point", n, np.asarray(points[n], float)) for n in points if n in fm.POINTS}
    for ln, clicks in lines.items():
        for k, q in enumerate(clicks):
            out[f"line:{ln}:{k}"] = ("line", ln, np.asarray(q, float))
    return out


def _split(items: dict[str, tuple[str, str, np.ndarray]], ids: list[str]) -> tuple[dict, dict]:
    pts = {items[i][1]: items[i][2] for i in ids if items[i][0] == "point"}
    lns: dict[str, list[np.ndarray]] = {}
    for i in ids:
        if items[i][0] == "line":
            lns.setdefault(items[i][1], []).append(items[i][2])
    return pts, lns


def check_floor(points: dict[str, Pixel], lines: dict[str, list[Pixel]], size: tuple[int, int], bar: float,
                raw: dict[str, Any] | None = None, prov: dict[str, str] | None = None) -> dict[str, Any]:
    raw = raw or {}
    prov = dict(prov or {})
    missing = floor_missing(points, lines)
    out: dict[str, Any] = {"ok": False, "missing": missing, "errors": {}, "flagged": [], "lines": [], "pred": {}}
    if floor_constraints(points, lines) < fm.MIN_CONSTRAINTS:
        out["why"] = "not enough clicks for a camera yet: " + missing
        return out
    items = _items(points, lines)
    w, h = size
    start = fm.start_from(raw)

    def fit(ids: list[str]) -> Any:
        pts, lns = _split(items, ids)
        return fm.solve(pts, lns, w, h, start, prov)

    def errors(m: Any, ids: list[str]) -> dict[str, float]:
        return {i: (fm.point_error(m.cam, items[i][1], items[i][2]) if items[i][0] == "point"
                    else fm.line_error(m.cam, items[i][1], items[i][2])) for i in ids}

    def can_drop(ids: list[str]) -> bool:
        pts, lns = _split(items, ids)
        return 2 * len(pts) + sum(len(v) for v in lns.values()) >= fm.MIN_CONSTRAINTS + 1

    _, errs, aside, why_all = set_aside(list(items), fit, errors, can_drop, bar)
    if not errs and why_all:
        out["why"] = f"bounce could not fit one camera to these clicks: {why_all}"
        return out
    try:
        full = fit(list(items))  # the map that would be saved: every click
    except ValueError as exc:
        full = None
        why_all = why_all or str(exc)
    out.update(errors={k: round(v, 2) if math.isfinite(v) else None for k, v in errs.items()},
               flagged=sorted(set(aside) | {k for k, v in errs.items() if not v <= bar}))
    if full is None:
        out["why"] = (f"bounce could not fit one camera to all the clicks ({why_all}); the flagged click is the "
                      "likely mis-click")
        return out
    d = fm.describe(full)
    out.update(ok=True, why="", label=full.label, why_label=d["why_label"], rms_px=d["rms_px"],
               n_floor=full.n_floor_points, focal_px=d["focal_px"], lens_court_xyz_m=d["lens_court_xyz_m"],
               lines=fm.overlay(full.cam), pred=fm.predicted(full.cam, [n for n in points if n in fm.POINTS]),
               measured_ok=full.label == fm.MEASURED_OK)
    return out


# ---- both -------------------------------------------------------------------------------------------------------

def check(points: dict[str, Pixel], lines: dict[str, list[Pixel]], size: tuple[int, int], *,
          raw: dict[str, Any] | None = None, by: str = "") -> dict[str, Any]:
    """The live check (module doc) and whether a save would be refused, with every reason."""
    bar = flag_px(*size)
    prov = {"source": SOURCE, "clicked_by": by}
    wall = check_wall(points, bar, raw)
    floor = check_floor(points, lines, size, bar, raw, prov)
    problems = []
    if not wall["ok"]:
        problems.append("front wall map: " + wall.get("why", ""))
    if not floor["ok"] or floor["missing"]:
        problems.append("floor map: " + (floor.get("why") or floor["missing"]))
    flagged = sorted(set(wall["flagged"]) | set(floor["flagged"]))
    machine = fm.machine_made(prov) if by else ""
    return {"flag_px": bar, "wall": wall, "floor": floor, "flagged": flagged, "problems": problems,
            "can_save": not problems, "machine_words": machine, "report_only": True, "note": PLAIN_NOTE}


def most_used_frame(frames: list[int]) -> int | None:
    return Counter(frames).most_common(1)[0][0] if frames else None


def _px(q: Pixel) -> list[float]:
    return [round(float(q[0]), 2), round(float(q[1]), 2)]


def blocks(points: dict[str, Pixel], lines: dict[str, list[Pixel]], *, by: str, clip: str, frame: int | None,
           frames: list[int], date: str, flagged: list[str]) -> tuple[dict[str, Any], dict[str, Any]]:
    """The wall_px and floor_px blocks for one phone spot, with their provenance. The floor block carries only the
    keys bounce.floor.parse_clicks accepts (source, clicked_by, frame, note, point names, lines)."""
    others = sorted(set(frames) - {frame})
    note = "clicked by hand with mapclick" + (f", also on frames {', '.join(map(str, others))}" if others else "")
    if flagged:
        note += f"; saved with flagged clicks: {', '.join(flagged)}"
    wall: dict[str, Any] = {"source": SOURCE, "clicked_by": by, "frame": frame, "date": date, "clip": clip,
                            "note": note}
    wall.update({n: _px(points[n]) for n in (*pt.WALL_ORDER, pt.CROSS) if n in points})
    floor: dict[str, Any] = {"source": SOURCE, "clicked_by": by, "frame": frame,
                             "note": f"{note}; clip {clip}; date {date}"}
    floor.update({n: _px(points[n]) for n in (*pt.WALL_ORDER, *pt.FLOOR_ORDER) if n in points})
    if any(lines.values()):
        floor["lines"] = {ln: [_px(q) for q in qs] for ln, qs in lines.items() if qs}
    return wall, floor


def read_blocks(wall: dict[str, Any], floor: dict[str, Any], spot: str, size: tuple[int, int],
                raw: dict[str, Any] | None = None) -> dict[str, Any]:
    """The blocks read the way measure and bounce read them (measure.fixes.wall_map; bounce.floor.parse_clicks and
    solve_clicks as for the session's own pilot_eye.yaml). Raises ValueError when either refuses them."""
    raw = raw or {}
    wm, why = wall_map({"wall_px": {spot: wall}}, spot)
    if wm is None:
        raise ValueError(f"measure.fixes.wall_map refuses the wall block: {why}")
    pts, lns = fm.parse(floor)
    m = fm.solve(pts, lns, size[0], size[1], fm.start_from(raw), fm.provenance(floor))
    return {"wall_basis": wm.basis, "floor_label": m.label, "floor_why_label": m.details.get("why_label", ""),
            "floor_rms_px": round(float(m.rms_px), 3), "floor_n_points": m.n_floor_points}
