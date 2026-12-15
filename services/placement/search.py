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
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from placement import court
from placement.camera import aim_many, focal_from_hfov, insets
from placement.evaluate import Placement, evaluate, hidden_share, margins, sets
from placement.lenses import BALL_GOOD_PX, BALL_MIN_PX, LENSES, MARGIN_PX, MAX_BEHIND_GLASS_M, TRIPOD_HEIGHTS_M

ON_COURT_Z = (8.5, 9.0, 9.5)
BEHIND_M = (0.3, 0.75, 1.25, 1.75, 2.25, 2.75, 3.25, 4.0)
X_STEP_M = 0.4
HEIGHTS_M = (0.5, 0.7, 0.9, 1.1, 1.3, 1.5, 1.7, 1.9, 2.1, 2.2)
YAWS = tuple(float(v) for v in np.arange(-40.0, 40.01, 2.0))
PITCHES = tuple(float(v) for v in np.arange(-35.0, 10.01, 1.0))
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

    def zs(self) -> list[float]:
        return list(self.on_court_z) + [court.L + b for b in self.behind_m if b <= self.max_behind_m + 1e-9]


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
                    i = int(np.argmax(mg["all"]))
                    depth = float(R[i, 2] @ (tgt - C))
                    ball = f * court.BALL_D_M / depth if depth > 0 else 0.0
                    m = float(mg["all"][i])
                    hid = hidden_share(C, grid.hand, grid.player_height_m)
                    j = int(np.argmax(mg["all_half"]))
                    dj = float(R[j, 2] @ (tgt - C))
                    rows.append({"lens": lens, "hfov_deg": hfov, "x": x, "z": z, "height_m": h,
                                 "yaw_deg": float(yy[i]), "pitch_deg": float(pp[i]), "margin_px": m,
                                 "passes": bool(m >= 0.0), "ball_px": ball, "hidden": hid,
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
    if p["lens"] == "0.5x":
        out.append("needs 0.5x in Slo-mo at 240 fps (A3) and lens correction on (A2); distortion left over can flag "
                   "correct clicks near the frame's edge (MAPCLICK limit 2)")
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


def plan(grid: Grid, n: int = 4) -> dict[str, Any]:
    """The search's result: the top placements with every check, their instructions and what each gives up."""
    rows = run(grid)
    best = top(rows, n)
    reps = []
    for rank, r in enumerate(best, 1):
        rep = evaluate(placement_of(r, grid), player_height_m=grid.player_height_m)
        rep.update({"rank": rank, "score": round(r["score"], 2), "instructions": instructions(rep),
                    "gives_up": gives_up(rep)})
        reps.append(rep)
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
            "n_passing": len(passing), "by_lens": by_lens, "top": reps, "forehand_half": _half_best(rows, grid)}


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
            "max_behind_glass_m": grid.max_behind_m}


def small_grid(**kw: Any) -> Grid:
    """A coarse grid for tests and quick runs."""
    base = Grid(xs=(1.2, 3.2, 5.2), on_court_z=(9.0,), behind_m=(0.75, 2.25, 4.0), heights=(0.9, 1.5, 2.1),
                yaws=tuple(float(v) for v in np.arange(-20.0, 20.01, 4.0)),
                pitches=tuple(float(v) for v in np.arange(-30.0, 6.01, 2.0)))
    return replace(base, **kw)
