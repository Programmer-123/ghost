"""The search: every tripod spot on a grid, the best aim for each, and the top placements in plain words. Owner: aryan.

Spots: on court near the back wall (ON_COURT_Z) or behind the back wall glass (BEHIND_M), across the court
(X_STEP_M), at tripod heights 0.5 to 2.2 m. For each spot and lens, every aim on the yaw and pitch grid (roll 0) is
judged at once (evaluate.margins) and the aim with the most spare pixels is kept. A spot passes when its best aim
passes every requirement. Passing placements whose ball is at least BALL_MIN_PX wide at the front wall target come
first; within that, they are ranked by SCORE: the ball's width in pixels times the share of the strike area the
player's body does not hide (the ball the phone can see), plus the spare margin over 100 (up to 100 px, about 4 deg
of aim error at 1x), so 100 px of margin is worth 1 px of ball (ASSUMED weighting).
The top list keeps the best placement of each lens and place (on court, behind the glass) first, so it shows the
real choices, then each one's instructions and what it gives up.
Options for a court with no glass back wall (all off by default, so the default plan is unchanged): glass=False
searches on court only; zone="forehand-half" requires the landing zone's forehand half instead of the full width;
the wide aim grid (YAWS_WIDE, PITCHES_STEEP) reaches yaw 60 deg and a 55 deg down tilt; chosen=LENS puts that lens's
best placement first, with on-court steps (setup_steps).
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from placement import court, rules
from placement.camera import aim_many, focal_from_hfov, insets
from placement.evaluate import ZONES, Placement, evaluate, hidden_share, margins, required, sets
from placement.lenses import BALL_GOOD_PX, BALL_MIN_PX, LENSES, MARGIN_PX, MAX_BEHIND_GLASS_M, TRIPOD_HEIGHTS_M

ON_COURT_Z = (8.5, 9.0, 9.5)
BEHIND_M = (0.3, 0.75, 1.25, 1.75, 2.25, 2.75, 3.25, 4.0)
X_STEP_M = 0.4
HEIGHTS_M = (0.5, 0.7, 0.9, 1.1, 1.3, 1.5, 1.7, 1.9, 2.1, 2.2)
YAWS = tuple(float(v) for v in np.arange(-40.0, 40.01, 2.0))
PITCHES = tuple(float(v) for v in np.arange(-35.0, 10.01, 1.0))
YAWS_WIDE = tuple(float(v) for v in np.arange(-60.0, 60.01, 2.0))  # on court the best aim turns hard into the court
PITCHES_STEEP = tuple(float(v) for v in np.arange(-55.0, 10.01, 1.0))  # and tilts down past the default grid's -35
MARGIN_CAP_PX = 100.0  # about 4 deg of aim error at 1x: more margin than that adds nothing. ASSUMED


@dataclass(frozen=True)
class Grid:
    lenses: tuple[str, ...] = ("1x", "0.5x", "ipad")
    xs: tuple[float, ...] = tuple(round(float(v), 2) for v in np.arange(0.4, court.W - 0.39, X_STEP_M))
    on_court_z: tuple[float, ...] = ON_COURT_Z
    behind_m: tuple[float, ...] = BEHIND_M
    heights: tuple[float, ...] = HEIGHTS_M
    yaws: tuple[float, ...] = YAWS
    pitches: tuple[float, ...] = PITCHES
    hfov: dict[str, float] = field(default_factory=dict)  # overrides of a preset's field of view
    width: int = 1920
    height: int = 1080
    hand: str = "right"
    player_height_m: float = court.PLAYER_HEIGHT_M
    max_behind_m: float = MAX_BEHIND_GLASS_M
    glass: bool = True  # False: the back wall has no glass, so every spot is on court
    zone: str = "full"  # the landing zone requirement: "full" (wall to wall) or "forehand-half"
    chosen: str | None = None  # a lens to lead with (the setup aryan chose), or None to lead with the best

    def zs(self) -> list[float]:
        behind = [court.L + b for b in self.behind_m if b <= self.max_behind_m + 1e-9] if self.glass else []
        return list(self.on_court_z) + behind


def score(ball_px: float, margin_px: float, hidden: float = 0.0) -> float:
    return float(ball_px * (1.0 - hidden) + min(max(margin_px, 0.0), MARGIN_CAP_PX) / 100.0)


def run(grid: Grid) -> list[dict[str, Any]]:
    """The best aim at every spot of the grid, for every lens: one row each (passing or not)."""
    for h in grid.heights:
        if not TRIPOD_HEIGHTS_M[0] - 1e-9 <= h <= TRIPOD_HEIGHTS_M[1] + 1e-9:
            raise ValueError(f"tripod heights run {TRIPOD_HEIGHTS_M[0]} to {TRIPOD_HEIGHTS_M[1]} m, got {h}")
    yy, pp = np.meshgrid(np.asarray(grid.yaws, float), np.asarray(grid.pitches, float), indexing="ij")
    yy, pp = yy.ravel(), pp.ravel()
    R = aim_many(yy, pp)
    key = required(grid.zone)
    pts = sets(grid.hand, grid.player_height_m)
    tgt = pts["target"][0]
    rows = []
    for lens in grid.lenses:
        hfov = float(grid.hfov.get(lens, LENSES[lens].hfov_deg if lens in LENSES else np.nan))
        if not np.isfinite(hfov):
            raise ValueError(f"unknown lens {lens!r}: use one of {', '.join(LENSES)}, or give its field of view")
        f = focal_from_hfov(grid.width, grid.height, hfov)
        for z in grid.zs():
            for x in grid.xs:
                for h in grid.heights:
                    C = np.array([x, h, z])
                    ins = {k: insets(v - C, R, f, grid.width, grid.height) for k, v in pts.items() if k != "target"}
                    mg = margins(ins)
                    i = int(np.argmax(mg[key]))
                    depth = float(R[i, 2] @ (tgt - C))
                    ball = f * court.BALL_D_M / depth if depth > 0 else 0.0
                    m = float(mg[key][i])
                    hid = hidden_share(C, grid.hand, grid.player_height_m)
                    j = int(np.argmax(mg["all_half"]))
                    dj = float(R[j, 2] @ (tgt - C))
                    rows.append({"lens": lens, "hfov_deg": hfov, "x": x, "z": z, "height_m": h,
                                 "yaw_deg": float(yy[i]), "pitch_deg": float(pp[i]), "margin_px": m,
                                 "passes": bool(m >= 0.0), "ball_px": ball, "hidden": hid,
                                 "full_passes": bool(float(mg["all"].max()) >= 0.0),
                                 "score": score(ball, m, hid),
                                 "half": {"yaw_deg": float(yy[j]), "pitch_deg": float(pp[j]),
                                          "margin_px": float(mg["all_half"][j]),
                                          "passes": bool(mg["all_half"][j] >= 0.0),
                                          "ball_px": f * court.BALL_D_M / dj if dj > 0 else 0.0}})
    return rows


def placement_of(row: dict[str, Any], grid: Grid) -> Placement:
    return Placement(row["lens"], row["hfov_deg"], row["x"], row["z"], row["height_m"], row["yaw_deg"],
                     row["pitch_deg"], grid.width, grid.height, grid.hand)


def rank_key(r: dict[str, Any]) -> tuple[int, float, float, float]:
    """A usable ball (BALL_MIN_PX or more) first, then the higher score, then more margin, then nearer the wall."""
    return (0 if r["ball_px"] >= BALL_MIN_PX else 1, -r["score"], -r["margin_px"], r["z"])


def top(rows: list[dict[str, Any]], n: int = 4) -> list[dict[str, Any]]:
    """The best passing row of each lens and place first (best first), then the next best overall, n in all."""
    ok = sorted((r for r in rows if r["passes"]), key=rank_key)
    picked: list[dict[str, Any]] = []
    seen = set()
    for r in ok:
        key = (r["lens"], r["z"] > court.L)
        if key not in seen:
            seen.add(key)
            picked.append(r)
    picked.sort(key=rank_key)
    for r in ok:
        if len(picked) >= n:
            break
        if r not in picked and all(abs(r["x"] - p["x"]) + abs(r["z"] - p["z"]) > 0.6 or r["lens"] != p["lens"]
                                   for p in picked):
            picked.append(r)
    return picked[:n]


def instructions(rep: dict[str, Any]) -> str:
    """The placement in the words aryan uses on court."""
    p = rep["placement"]
    side = "right" if p["hand"] == "right" else "left"
    where = (f"{p['behind_back_glass_m']:.2f} m behind the back wall glass" if p["behind_back_glass_m"] is not None
             else f"{court.L - p['from_front_wall_m']:.2f} m in front of the back wall (on court)")
    yaw = p["yaw_deg"]
    turn = ("square to the front wall" if abs(yaw) < 0.5 else
            f"turned {abs(yaw):.0f} deg {'right' if yaw > 0 else 'left'} of square to the front wall")
    pitch = p["pitch_deg"]
    tilt = ("level" if abs(pitch) < 0.5 else f"tilt {'down' if pitch < 0 else 'up'} {abs(pitch):.0f} deg")
    return (f"Tripod {p['from_forehand_wall_m']:.2f} m from the {side} side wall (your forehand wall), {where}; "
            f"phone (lens) {p['height_m']:.2f} m high; lens {p['lens']}; {turn}; {tilt}; {rep['aim']['text']}.")


def gives_up(rep: dict[str, Any]) -> list[str]:
    """What this placement gives up, in plain words."""
    p, b, w, fl, body = rep["placement"], rep["ball"], rep["wall"], rep["floor"], rep["body"]
    out = []
    if b["px_at_target"] < BALL_GOOD_PX:
        out.append(f"the ball is only {b['px_at_target']:.1f} px wide at the front wall (11 Dec: 7.4 px); wall points "
                   "will be harder to find, at 60 fps most")
    four_k = p["width"] > 1920
    if p["lens"] == "0.5x" and not four_k:
        out.append("needs 0.5x in Slo-mo at 240 fps (A3) and lens correction on (A2); distortion left over can flag "
                   "correct clicks near the frame's edge (MAPCLICK limit 2)")
    elif p["lens"] == "0.5x":
        out.append("needs lens correction on (A2); distortion left over can flag correct clicks near the frame's "
                   "edge (MAPCLICK limit 2)")
    if four_k:
        out.append(f"{p['width']} x {p['height']} video is 60 fps (120 on some iPhones, A14), not 240 fps Slo-mo: "
                   "wall point and bounce work at 60 fps (as on 11 Dec), the 240 fps contact timing does not")
    if rep["zone"].get("requirement") == ZONES["forehand-half"]:
        out.append(f"only the forehand half of the landing zone is required (forehand straight drives): "
                   f"{rep['zone']['n_in_view']} of the full width's {rep['zone']['n_points']} points are in view, so a "
                   "drive that lands on the backhand half may be out of the picture")
    if p["lens"] == "ipad":
        out.append("needs the iPad, not the iPhone: a second device to set up and to sync")
    if not w["self_check"]:
        out.append(f"only {w['n_in_frame']} front wall marks in frame: the wall map is exact with 4 and cannot "
                   "check itself (mapclick needs 5 or more for that)")
    if fl["n_in_frame"] == 4:
        out.append("exactly 4 floor points in frame: bounce's minimum, none spare")
    if p["behind_back_glass_m"] is None:
        out.append("the tripod stands on court, where a drive or a boast can hit it")
    else:
        out.append("films through the glass: clean it, and keep lights behind the phone off to stop reflections")
        if p["behind_back_glass_m"] >= 2.5:
            out.append(f"needs {p['behind_back_glass_m']:.1f} m of room behind the glass (A12)")
    if body["target_hidden_share"] > 0:
        out.append(f"your body can hide {100 * body['target_hidden_share']:.0f}% of the front wall strike area at "
                   "contact")
    if rep["margin_px"] < 60:
        out.append(f"little room for aim error ({rep['margin_px']:.0f} px spare, about {rep['aim_slack_deg']:.1f} deg):"
                   " set the aim carefully and check the first frame")
    return out


def _edge(r: dict[str, Any], grid: Grid) -> list[str]:
    """Which ends of the aim grid the row's best aim sits on: there a wider grid may find a better aim."""
    out = []
    if r["yaw_deg"] in (grid.yaws[0], grid.yaws[-1]):
        out.append(f"yaw {r['yaw_deg']:.0f} deg")
    if r["pitch_deg"] in (grid.pitches[0], grid.pitches[-1]):
        out.append(f"pitch {r['pitch_deg']:.0f} deg")
    return out


def _report(r: dict[str, Any], grid: Grid, rank: int | None) -> dict[str, Any]:
    rep = evaluate(placement_of(r, grid), player_height_m=grid.player_height_m, zone=grid.zone)
    edge = _edge(r, grid)
    rep.update({"rank": rank, "score": round(r["score"], 2), "instructions": instructions(rep),
                "gives_up": gives_up(rep), "aim_at_grid_edge": edge})
    if edge:
        rep["gives_up"].append(f"its best aim is at the edge of the searched grid ({', '.join(edge)}): an aim "
                               "beyond it may do better")
    return rep


def _binding(marks: dict[str, dict[str, Any]], group: str) -> str:
    """The mark that sets the wall or floor margin: the second best on the worse side, or the fourth best point."""
    def inset(n: str) -> float:
        v = marks[n]["inset_px"]
        return -1e9 if v is None else float(v)

    if group == "wall":
        sides = [sorted(ms, key=inset, reverse=True)[rules.WALL_PER_SIDE - 1] for ms in rules.WALL_SIDES.values()]
        name = min(sides, key=inset)
    else:
        name = sorted(marks, key=inset, reverse=True)[rules.MIN_FLOOR_POINTS - 1]
    return name.replace("_", " ")


def _words(names: list[str]) -> str:
    return ", ".join(n.replace("_", " ") for n in names) or "none"


def check_command(rep: dict[str, Any]) -> str:
    """The placement check command for this placement, with its numbers (aryan puts in what he measured)."""
    p = rep["placement"]
    fh = p["from_forehand_wall_m"]
    bh = court.W - fh
    where = (f"--behind-glass {p['behind_back_glass_m']:.2f}" if p["behind_back_glass_m"] is not None
             else f"--from-front-wall {p['from_front_wall_m']:.2f}")
    side = f"--from-backhand-wall {bh:.2f}" if bh < fh else f"--from-forehand-wall {fh:.2f}"
    zone = "forehand-half" if rep["zone"].get("requirement") == ZONES["forehand-half"] else "full"
    hand = " --hand left" if p["hand"] == "left" else ""
    return (f"python -m placement check --lens {p['lens']} {side} {where} --height {p['height_m']:.2f} "
            f"--yaw {p['yaw_deg']:.0f} --pitch {p['pitch_deg']:.0f} --zone {zone} --frame {p['width']}x{p['height']}"
            f"{hand}")


def setup_steps(rep: dict[str, Any]) -> list[str]:
    """The placement as steps to do on court, then the checks of the first frame, in plain words."""
    p, a = rep["placement"], rep["aim"]
    fh = p["from_forehand_wall_m"]
    bh = court.W - fh
    fh_side, bh_side = ("right", "left") if p["hand"] == "right" else ("left", "right")
    near = (f"{bh:.2f} m from the {bh_side} side wall (your backhand wall; {fh:.2f} m from the {fh_side})"
            if bh < fh else f"{fh:.2f} m from the {fh_side} side wall (your forehand wall)")
    where = (f"{p['behind_back_glass_m']:.2f} m behind the back wall glass" if p["behind_back_glass_m"] is not None
             else f"{court.L - p['from_front_wall_m']:.2f} m in front of the back wall, on court")
    four_k = p["width"] > 1920
    lens = {"1x": "1x", "0.5x": "0.5x", "ipad": "the iPad's back camera"}.get(p["lens"], p["lens"])
    k4 = " (4K)" if p["width"] >= 3840 else ""
    video = (f"{p['width']} x {p['height']}{k4} at 60 fps (Settings > Camera > Record Video). That is not Slo-mo, "
             "so there is no 240 fps" if four_k else "Slo-mo 1080p at 240 fps (Settings > Camera > Record Slo-mo)")
    fix = " Settings > Camera > Lens Correction: on." if p["lens"] == "0.5x" else ""
    yaw, pitch = p["yaw_deg"], p["pitch_deg"]
    turn = ("square to the front wall" if abs(yaw) < 0.5 else
            f"{abs(yaw):.0f} deg {'right' if yaw > 0 else 'left'} of square to the front wall")
    tilt = "level" if abs(pitch) < 0.5 else f"tilted {'down' if pitch < 0 else 'up'} {abs(pitch):.0f} deg"
    if a["surface"] == "floor":
        x, _, z = a["court_xyz_m"]
        mark = (f"put a ball on the floor {z:.1f} m from the front wall and {court.W - x:.1f} m from the right wall "
                f"({x:.1f} m from the left wall), then turn and tilt the phone until the ball sits in the middle of "
                "the picture")
    elif a["surface"] == "front wall":
        x, y, _ = a["court_xyz_m"]
        mark = (f"stick a piece of tape on the front wall {y:.1f} m up and {court.W - x:.1f} m from the right wall, "
                "then turn and tilt the phone until it sits in the middle of the picture")
    else:
        mark = "set the angles with a protractor"
    z, w, fl, b = rep["zone"], rep["wall"], rep["floor"], rep["body"]
    half = z.get("requirement") == ZONES["forehand-half"]
    zone_words = (f"the landing zone's forehand half (5 to 9 m from the front wall, from the middle line to the "
                  f"{fh_side} wall)" if half else "the whole landing zone (5 to 9 m from the front wall, wall to wall)")
    tight = {f"{_binding(w['marks'], 'wall')} (the front wall map)": w["margin_px"],
             f"{_binding(fl['marks'], 'floor')} (the floor map's fourth point)": fl["margin_px"],
             "the landing zone's far corner": z["forehand_half_margin_px"] if half else z["margin_px"],
             "your body": b["margin_px"]}
    worst = min(tight, key=lambda k: tight[k])
    cmd = check_command(rep)
    steps = [
        f"Tripod: put the spot under the lens {near} and {where}. Measure both with a tape from the walls' faces, "
        "and mark the spot on the floor with tape.",
        f"Height: raise the phone until the lens is {p['height_m']:.2f} m above the floor (tape from the floor to "
        "the lens).",
        f"Phone in landscape and level side to side (Settings > Camera > Level, A13). Camera: {lens}, {video}.{fix}",
        f"Aim: {turn}, {tilt}. The easy way: {mark}.",
        f"First frame: film 5 s and look at it before you play. In the picture, with room to the edges: the front "
        f"wall marks {_words(w['in_frame'])}; the floor points {_words(fl['in_frame'])} (the floor map needs 4 of "
        f"them); {zone_words}; and your whole body where you hit. The tightest is {worst}, {tight[worst]:.0f} px "
        f"inside the 20 px border (about "
        f"{rep['aim_slack_deg']:.1f} deg of aim). If anything sits at an edge, re-aim and film again. 'What the "
        "phone sees' on this page shows where each mark should be.",
        f"Measure what you set up and run, from services/ (put in your numbers): {cmd}. It must say PASSES.",
        "Then open one frame in mapclick (python -m mapclick <session> --spot A --video <clip> --by aryan) and click "
        "the marks. mapclick saying both maps are accepted is the real test.",
    ]
    if p["behind_back_glass_m"] is None:
        steps.append("The tripod stands on court: play forehand drives down the forehand wall only; a boast, a "
                     "cross-court ball or a lob can hit it.")
    return steps


def plan(grid: Grid, n: int = 4) -> dict[str, Any]:
    """The search's result: the top placements with every check, their instructions and what each gives up."""
    rows = run(grid)
    best = top(rows, n)
    reps = [_report(r, grid, rank) for rank, r in enumerate(best, 1)]
    chosen = None
    if grid.chosen is not None:
        lr = [r for r in rows if r["lens"] == grid.chosen]
        cand = sorted((r for r in lr if r["passes"]), key=rank_key)
        rep = None
        if cand:
            rank = next((i for i, b in enumerate(best, 1) if b is cand[0]), None)
            rep = _report(cand[0], grid, rank)
            rep["setup_steps"] = setup_steps(rep)
        chosen = {"lens": grid.chosen, "passes": bool(cand), "n_passing": len(cand), "n_spots": len(lr),
                  "closest_miss_margin_px": round(max((r["margin_px"] for r in lr), default=-9999.0), 1),
                  "report": rep}
    passing = [r for r in rows if r["passes"]]
    by_lens = {}
    for lens in grid.lenses:
        lr = [r for r in rows if r["lens"] == lens]
        lp = [r for r in lr if r["passes"]]
        near = max(lr, key=lambda r: r["margin_px"]) if lr else None
        by_lens[lens] = {"spots": len(lr), "passing": len(lp),
                         "best_ball_px": round(max((r["ball_px"] for r in lp), default=0.0), 2),
                         "closest_miss_margin_px": None if near is None else round(near["margin_px"], 1)}
    return {"label": "PREDICTED", "report_only": True, "grid": _grid_summary(grid), "n_spots": len(rows),
            "n_passing": len(passing), "by_lens": by_lens, "top": reps,
            "forehand_half": _half_best(rows, grid) if grid.zone == "full" else None,
            "n_passing_full_width": sum(r["full_passes"] for r in rows), "chosen": chosen}


def _half_best(rows: list[dict[str, Any]], grid: Grid) -> dict[str, Any] | None:
    """Context only, not a requirement: the best placement if drives were only filmed landing on the forehand half
    (x from the middle to the forehand wall), so it is clear what the full width costs."""
    ok = [r for r in rows if r["half"]["passes"]]
    if not ok:
        return None
    r = min(ok, key=lambda r: rank_key({"ball_px": r["half"]["ball_px"], "margin_px": r["half"]["margin_px"],
                                        "z": r["z"], "score": score(r["half"]["ball_px"], r["half"]["margin_px"],
                                                                    r["hidden"])}))
    pl = replace(placement_of(r, grid), yaw_deg=r["half"]["yaw_deg"], pitch_deg=r["half"]["pitch_deg"])
    rep = evaluate(pl, player_height_m=grid.player_height_m)
    return {"instructions": instructions(rep), "ball_px": rep["ball"]["px_at_target"],
            "margin_px_forehand_half": round(r["half"]["margin_px"], 1), "n_passing": len(ok),
            "gives_up": "the backhand half of the landing zone is not in view (the spec asks for the full width), "
                        "so this placement is not in the ranking", "report": rep}


def _grid_summary(grid: Grid) -> dict[str, Any]:
    return {"lenses": list(grid.lenses), "hfov_deg": {k: grid.hfov.get(k, LENSES[k].hfov_deg) for k in grid.lenses},
            "x_m": [grid.xs[0], grid.xs[-1], len(grid.xs)], "z_m": grid.zs(), "heights_m": list(grid.heights),
            "yaw_deg": [grid.yaws[0], grid.yaws[-1], len(grid.yaws)],
            "pitch_deg": [grid.pitches[0], grid.pitches[-1], len(grid.pitches)], "frame": [grid.width, grid.height],
            "hand": grid.hand, "player_height_m": grid.player_height_m, "margin_px": MARGIN_PX,
            "max_behind_glass_m": grid.max_behind_m if grid.glass else 0.0, "glass": grid.glass,
            "zone": grid.zone, "zone_words": ZONES[grid.zone], "chosen": grid.chosen}


QUICK_WIDE_AIM = {"yaws": tuple(float(v) for v in np.arange(-60.0, 60.01, 6.0)),
                  "pitches": tuple(float(v) for v in np.arange(-54.0, 6.01, 3.0))}  # the wide aim, coarse


def small_grid(**kw: Any) -> Grid:
    """A coarse grid for tests and quick runs."""
    base = Grid(xs=(1.2, 3.2, 5.2), on_court_z=(9.0,), behind_m=(0.75, 2.25, 4.0), heights=(0.9, 1.5, 2.1),
                yaws=tuple(float(v) for v in np.arange(-20.0, 20.01, 4.0)),
                pitches=tuple(float(v) for v in np.arange(-30.0, 6.01, 2.0)))
    return replace(base, **kw)
