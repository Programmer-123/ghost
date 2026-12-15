"""Where to put the phone behind a baseline: what the frame will hold and what the clicked map will give. Owner: aryan.

`python -m rallytrack place --height-m H --behind-m D [--side-m S] [--lens 1x|0.5x] [--frame WxH] [--hfov-deg X]
[--aim-y Y]` prints, all PREDICTED (pinhole arithmetic on camera.py's model, nothing measured): whether every named
court point and the far baseline are in frame, with pixel margins; the ball's size in pixels and how many centimetres
of court one pixel is at the near service line, the net and the far baseline; and the clicked map's SD at SPEC 2's
7 places (camera.map_table, the same click assumptions as SPEC 2: every named point in frame and the 12 design line
clicks, 1.5 px each, ASSUMED). `--grid` searches heights 1.5 to 4.0 m and 0 to 6 m behind the baseline for both
lenses and both frame sizes and ranks them by the far half's map SD.

The lens fields of view are services/placement's table (read there, not imported): 1x 69.0 deg and 0.5x 106.0 deg
across in 16:9 video, ASSUMED. The 0.5x lens fits the pinhole only with the phone's lens correction on. The aim is
the centre line 15 m up the court (SPEC 2's planted camera, ASSUMED) unless --aim-y says otherwise.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from . import camera as cm
from . import court as ct
from .core import RallyError

LENS_HFOV_DEG = {"1x": 69.0, "0.5x": 106.0}  # services/placement/lenses.py, ASSUMED
LENS_NOTE = {"1x": "iPhone main camera (1x)", "0.5x": "iPhone ultra wide (0.5x), lens correction on"}
FRAMES = {"1920x1080": (1920, 1080), "3840x2160": (3840, 2160)}
AIM_Y_M = 15.0  # SPEC 2's planted camera aims at the centre line 15 m up the court (ASSUMED)
EDGE_PX = 40.0  # BARS.md 5's draw rule: both ends of the far baseline and the near service line this far inside
GRID_HEIGHTS_M = tuple(round(1.5 + 0.25 * k, 2) for k in range(11))  # 1.5 to 4.0 m
GRID_BEHIND_M = tuple(round(0.5 * k, 1) for k in range(13))  # 0 to 6 m
FAR_PLACES = ("far court, y = 14 m", "far service line", "far court, y = 21 m", "far baseline")
BALL_PLACES = (("near service line", ct.Y_NEAR_SERVICE), ("net", ct.NET_Y_M), ("far baseline", ct.LENGTH_M))
FRAME_RATE_NOTE = ("240 fps slo-mo on aryan's iPhone 17 is 1080p only, so truth sessions (the R bars, 240 fps) are "
                   "1920 x 1080. 4K (3840 x 2160) is 60 fps at most: a 4K placement is for 60 fps footage, never "
                   "for the 240 fps truth.")
SLOMO_05X_NOTE = ("0.5x in 240 fps slo-mo: check on the phone (services/placement marks it 'check'); if the Camera "
                  "app will not film 0.5x at 240 fps, use a 1x placement.")


@dataclass
class Placement:
    height_m: float
    behind_m: float
    side_m: float
    lens: str
    size: tuple[int, int]
    hfov_deg: float
    hfov_given: bool
    aim_y_m: float = AIM_Y_M


def parse_frame(text: str) -> tuple[int, int]:
    key = text.lower().replace(" ", "")
    if key not in FRAMES:
        raise RallyError(f"--frame {text!r}: use one of {', '.join(FRAMES)}")
    return FRAMES[key]


def placement(height_m: float, behind_m: float, side_m: float = 0.0, lens: str = "1x",
              frame: str = "1920x1080", hfov_deg: float | None = None, aim_y_m: float = AIM_Y_M) -> Placement:
    """The arguments checked, in plain words (RallyError, exit 2)."""
    if lens not in LENS_HFOV_DEG:
        raise RallyError(f"--lens {lens!r}: use 1x or 0.5x")
    if not (0.3 <= height_m <= 10.0):
        raise RallyError(f"--height-m {height_m}: give the lens height above the court, 0.3 to 10 m")
    if not (0.0 <= behind_m <= 30.0):
        raise RallyError(f"--behind-m {behind_m}: give the distance behind the near baseline, 0 to 30 m")
    if abs(side_m) > 15.0:
        raise RallyError(f"--side-m {side_m}: give the distance off the centre line, at most 15 m either way")
    if not (0.0 < aim_y_m < 40.0):
        raise RallyError(f"--aim-y {aim_y_m}: give a point on the centre line up the court, 0 to 40 m")
    if hfov_deg is not None and not (20.0 <= hfov_deg <= 150.0):
        raise RallyError(f"--hfov-deg {hfov_deg}: give the field of view across, 20 to 150 deg")
    size = parse_frame(frame)
    return Placement(float(height_m), float(behind_m), float(side_m), lens, size,
                     float(hfov_deg) if hfov_deg is not None else LENS_HFOV_DEG[lens], hfov_deg is not None,
                     float(aim_y_m))


def camera_of(p: Placement) -> cm.Camera:
    """The phone as a pinhole: x = side, y = -behind, z = height, aimed at (0, aim, 0), no roll."""
    C = np.array([p.side_m, -p.behind_m, p.height_m])
    W, H = p.size
    return cm.Camera(cm.look_at(C, np.array([0.0, p.aim_y_m, 0.0])), C, cm.focal_from_hfov(W, p.hfov_deg), W, H)


def predicted_map(cam: cm.Camera, hfov_deg: float, click_sd_px: float = cm.CLICK_SD_PX) -> cm.CourtMap | None:
    """camera.design_map's covariance for any camera: exact clicks of every named point in frame and the 12 design line
    clicks in frame, click_sd_px each, the field of view prior centred on hfov_deg (SD 8%). None when the named
    points in frame cannot fix a camera (fewer than 4, or no 4 with no 3 in a line)."""
    clicks = cm.exact_clicks(cam, True)
    if clicks.n_points < cm.MIN_POINTS or not cm._general(np.array([ct.POINTS[n] for n in clicks.points])):
        return None
    f0 = cm.focal_from_hfov(cam.width, hfov_deg)
    J = cm._jacobian(lambda q: cm._residuals(q, cam, clicks, click_sd_px, f0), np.zeros(7))
    cov = np.linalg.pinv(J.T @ J)
    return cm.CourtMap(cam=cam, cov=cov, click_sd_px=click_sd_px, click_sd_basis="ASSUMED (SPEC 2)",
                       resid_px=np.zeros((0, 2)), line_resid_px=np.zeros(0), n_points=clicks.n_points,
                       n_line_clicks=clicks.n_line_clicks)


def margin_px(cam: cm.Camera, uv: np.ndarray) -> float:
    """Pixels to the nearest frame edge (negative outside the frame, -inf behind the lens)."""
    if not np.all(np.isfinite(uv)):
        return -math.inf
    return float(min(uv[0], cam.width - 1 - uv[0], uv[1], cam.height - 1 - uv[1]))


def frame_check(cam: cm.Camera) -> dict[str, Any]:
    """Every named point's pixel and margin, and the two pairs of ends of BARS.md 5's draw rule."""
    pts = {}
    for n in ct.POINT_ORDER:
        x, y = ct.POINTS[n]
        uv = cam.project(np.array([[x, y, 0.0]]))[0]
        m = margin_px(cam, uv)
        pts[n] = {"uv": uv, "margin_px": m, "in_frame": m >= 0}
    ends = {}
    for key, names in (("far baseline (doubles ends)", ("far_base_dbl_L", "far_base_dbl_R")),
                       ("near service line (singles ends)", ("near_service_L", "near_service_R"))):
        ms = [pts[n]["margin_px"] for n in names]
        ends[key] = {"margins_px": ms, "in_frame": min(ms) >= 0, "rule_40px": min(ms) >= EDGE_PX}
    return {"points": pts, "ends": ends, "n_in_frame": sum(1 for v in pts.values() if v["in_frame"])}


def ball_rows(cam: cm.Camera) -> list[dict[str, Any]]:
    """Ball width in pixels and court centimetres per pixel (along and across) on the centre line, at ball height."""
    out = []
    r = cm.BALL_R_M
    for name, y in BALL_PLACES:
        X = np.array([[0.0, y, r]])
        depth = float(cam.depth(X)[0])
        uv = cam.project(X)[0]
        J = cm.metres_per_px(cam, X[:, :2], r)[0] if np.all(np.isfinite(uv)) else np.full((2, 2), np.nan)
        out.append({"place": name, "y_m": y, "depth_m": depth, "ball_px": 2 * r * cam.f / depth if depth > 0 else
                    math.nan, "along_cm_per_px": 100 * abs(J[1, 1]), "across_cm_per_px": 100 * abs(J[0, 0]),
                    "margin_px": margin_px(cam, uv)})
    return out


def far_half_sd_cm(table: list[dict[str, Any]]) -> float:
    """The grid's rank: the mean along-court map SD over the four far-half places of SPEC 2's table."""
    return float(np.mean([r["map_sd_along_cm"] for r in table if r["place"] in FAR_PLACES]))


def evaluate(p: Placement) -> dict[str, Any]:
    cam = camera_of(p)
    fc = frame_check(cam)
    cmap = predicted_map(cam, p.hfov_deg)
    table = cm.map_table(cmap) if cmap is not None else None
    return {"placement": p, "camera": cam, "frame": fc, "balls": ball_rows(cam), "map": cmap, "map_table": table,
            "far_half_sd_cm": far_half_sd_cm(table) if table else math.nan}


# ---- printing -------------------------------------------------------------------------------------------------------

def _m(x: float) -> str:
    return "behind the lens" if x == -math.inf else f"{x:.0f} px"


def _lens_text(p: Placement) -> str:
    basis = "given with --hfov-deg" if p.hfov_given else "ASSUMED, services/placement's lens table"
    return f"lens {p.lens} ({LENS_NOTE[p.lens]}): {p.hfov_deg:.1f} deg across in 16:9 video ({basis})"


def report_lines(ev: dict[str, Any]) -> list[str]:
    p: Placement = ev["placement"]
    W, H = p.size
    side = "on the centre line" if p.side_m == 0 else (f"{abs(p.side_m):.2f} m {'right' if p.side_m > 0 else 'left'} "
                                                        "of the centre line (as the camera sees it)")
    out = ["rallytrack place: where to put the phone. Every number below is PREDICTED (pinhole arithmetic on the "
           "package's own camera model); nothing is measured.",
           f"  phone {p.height_m:.2f} m up, {p.behind_m:.2f} m behind the near baseline, {side}; aimed at the centre "
           f"line {p.aim_y_m:.1f} m up the court (ASSUMED aim, SPEC 2's; --aim-y changes it)",
           f"  {_lens_text(p)}; frame {W} x {H}",
           f"  frame rates: {FRAME_RATE_NOTE}"]
    if p.lens == "0.5x":
        out.append(f"  {SLOMO_05X_NOTE}")
    if W > 1920:
        out.append("  this is a 4K placement: 60 fps at most, so it cannot give the 240 fps truth of the R bars")
    fc = ev["frame"]
    out.append("")
    out.append("In frame (PREDICTED; margin = pixels to the nearest frame edge, negative = outside):")
    for key, e in fc["ends"].items():
        ms = ", ".join(_m(m) for m in e["margins_px"])
        verdict = "both in frame" if e["in_frame"] else "NOT both in frame"
        out.append(f"  {key}: {verdict} (margins {ms}); at least {EDGE_PX:.0f} px inside, BARS.md 5's draw rule: "
                   f"{'yes' if e['rule_40px'] else 'no'}")
    out.append(f"  named points: {fc['n_in_frame']} of {len(fc['points'])} in frame")
    for n, e in fc["points"].items():
        uv = e["uv"]
        where = f"[{uv[0]:7.1f}, {uv[1]:7.1f}]" if np.all(np.isfinite(uv)) else "[behind the lens]"
        out.append(f"    {n:<16} {where}  {'in ' if e['in_frame'] else 'OUT'}  margin {_m(e['margin_px'])}")
    out.append("")
    out.append("The ball on the centre line at ball-centre height (PREDICTED):")
    out.append(f"  {'place':<18} {'from lens':>9} {'ball':>8} {'1 px along':>11} {'1 px across':>12}")
    for b in ev["balls"]:
        tail = "" if b["margin_px"] >= 0 else "  (outside the frame)"
        out.append(f"  {b['place']:<18} {b['depth_m']:7.1f} m {b['ball_px']:6.1f} px {b['along_cm_per_px']:8.1f} cm "
                   f"{b['across_cm_per_px']:9.1f} cm{tail}")
    out.append("")
    cmap, table = ev["map"], ev["map_table"]
    if table is None:
        out.append("Clicked map: NOT PREDICTED. Fewer than 4 named points in frame (or no 4 with no 3 in a line): "
                   "the court cannot be clicked from here.")
        return out
    out.append(f"The clicked map's SD (PREDICTED; {cmap.n_points} named points in frame and {cmap.n_line_clicks} "
               f"line clicks, {cmap.click_sd_px:.1f} px each and a field of view prior SD 8%, all ASSUMED as SPEC 2):")
    out.append(f"  {'place':<22} {'map SD along':>12} {'across':>8} {'ball':>8} {'1 px along':>11}")
    for r in table:
        out.append(f"  {r['place']:<22} {r['map_sd_along_cm']:9.1f} cm {r['map_sd_across_cm']:5.1f} cm "
                   f"{r['ball_px']:6.1f} px {r['along_cm_per_px']:8.1f} cm")
    out.append(f"  far-half map SD (mean along the court at the 4 far places): {ev['far_half_sd_cm']:.1f} cm")
    if cmap.n_points < cm.MEASURED_POINTS:
        out.append(f"  fewer than {cm.MEASURED_POINTS} named points in frame: rows from this placement are never "
                   "MEASURED (SPEC 3.4)")
    return out


# ---- the grid -------------------------------------------------------------------------------------------------------

def grid(side_m: float = 0.0, aim_y_m: float = AIM_Y_M, lenses: tuple[str, ...] = ("1x", "0.5x"),
         frames: tuple[str, ...] = ("1920x1080", "3840x2160"), heights: tuple[float, ...] = GRID_HEIGHTS_M,
         behind: tuple[float, ...] = GRID_BEHIND_M) -> dict[str, Any]:
    """Every placement of the grid with its frame check and far-half map SD."""
    rows = []
    for lens in lenses:
        for fr in frames:
            for h in heights:
                for d in behind:
                    p = placement(h, d, side_m, lens, fr, None, aim_y_m)
                    cam = camera_of(p)
                    fc = frame_check(cam)
                    far_ok = fc["ends"]["far baseline (doubles ends)"]["rule_40px"]
                    near_ok = fc["ends"]["near service line (singles ends)"]["rule_40px"]
                    row = {"height_m": h, "behind_m": d, "lens": lens, "frame": fr, "far_ok": far_ok,
                           "near_ok": near_ok, "n_points": fc["n_in_frame"], "far_half_sd_cm": math.nan}
                    if far_ok and near_ok:
                        cmap = predicted_map(cam, p.hfov_deg)
                        if cmap is not None:
                            table = cm.map_table(cmap)
                            fb = next(r for r in table if r["place"] == "far baseline")
                            row.update(far_half_sd_cm=far_half_sd_cm(table), far_base_sd_cm=fb["map_sd_along_cm"],
                                       far_base_ball_px=fb["ball_px"], far_base_along_cm=fb["along_cm_per_px"])
                    rows.append(row)
    kept = sorted((r for r in rows if math.isfinite(r["far_half_sd_cm"])), key=lambda r: (r["far_half_sd_cm"],
                                                                                         r["height_m"], r["behind_m"]))
    return {"rows": rows, "kept": kept, "side_m": side_m, "aim_y_m": aim_y_m, "lenses": lenses, "frames": frames,
            "heights": heights, "behind": behind}


def _grid_row(k: int | str, r: dict[str, Any]) -> str:
    return (f"  {str(k):<4} {r['height_m']:4.2f} m {r['behind_m']:4.1f} m  {r['lens']:<4} {r['frame']:<9} "
            f"{r['far_half_sd_cm']:7.1f} cm {r['far_base_sd_cm']:8.1f} cm {r['far_base_ball_px']:7.1f} px "
            f"{r['far_base_along_cm']:8.1f} cm  {r['n_points']:>2}")


def grid_lines(g: dict[str, Any], top: int = 5) -> list[str]:
    n = len(g["rows"])
    far_only = sum(1 for r in g["rows"] if r["far_ok"] and not r["near_ok"])
    hs, bs = g["heights"], g["behind"]
    out = ["rallytrack place --grid: every number below is PREDICTED (pinhole arithmetic); nothing is measured.",
           f"  heights {hs[0]:.2f} to {hs[-1]:.2f} m, {bs[0]:.1f} to {bs[-1]:.1f} m behind the near baseline, "
           f"{g['side_m']:.2f} m off the centre line, aimed at the centre line {g['aim_y_m']:.1f} m up (ASSUMED); "
           f"lenses {' and '.join(g['lenses'])} at {', '.join(f'{LENS_HFOV_DEG[k]:.0f}' for k in g['lenses'])} deg "
           f"across (ASSUMED, services/placement's table); frames {' and '.join(g['frames'])}: {n} placements",
           f"  frame rates: {FRAME_RATE_NOTE}",
           f"  kept: both ends of the far baseline (doubles) and of the near service line at least {EDGE_PX:.0f} px "
           f"inside the frame (BARS.md 5's draw rule): {len(g['kept'])} of {n} ({far_only} more had the far "
           "baseline but lost the near service line)",
           "  ranked by the far-half map SD: the mean along-court SD of the clicked map at y = 14 m, the far service "
           "line, y = 21 m and the far baseline (named points in frame and 12 line clicks, 1.5 px each, ASSUMED)"]
    head = (f"  {'rank':<4} {'height':>6} {'behind':>6}  {'lens':<4} {'frame':<9} {'far half':>10} "
            f"{'far baseline':>11} {'ball there':>10} {'1 px along':>11}  pts")
    for fr in g["frames"]:
        rows = [r for r in g["kept"] if r["frame"] == fr]
        why = "240 fps slo-mo: the size for truth sessions" if fr == "1920x1080" else "60 fps at most: no 240 fps truth"
        out += ["", f"  best at {fr} ({why}):", head]
        out += [_grid_row(k, r) for k, r in enumerate(rows[:top], 1)]
        for lens in g["lenses"]:
            shown = any(r["lens"] == lens for r in rows[:top])
            best = next((r for r in rows if r["lens"] == lens), None)
            if not shown and best is not None:
                out.append(_grid_row(f"#{rows.index(best) + 1}", best) + f"   (best with {lens})")
    if "0.5x" in g["lenses"]:
        out.append(f"  {SLOMO_05X_NOTE}")
    return out


def main(args: Any) -> int:
    """The command line's `place` (RallyError for bad arguments: exit 2)."""
    if args.grid:
        if args.hfov_deg is not None:
            raise RallyError("--grid uses the lens table's fields of view; leave out --hfov-deg")
        g = grid(side_m=args.side_m, aim_y_m=args.aim_y)
        for ln in grid_lines(g):
            print(ln)
        return 0
    if args.height_m is None or args.behind_m is None:
        raise RallyError("place needs --height-m and --behind-m (or --grid)")
    ev = evaluate(placement(args.height_m, args.behind_m, args.side_m, args.lens, args.frame, args.hfov_deg,
                            args.aim_y))
    for ln in report_lines(ev):
        print(ln)
    return 0
