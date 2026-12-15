"""A made-up practice match, clearly MOCK: a rallytrack-shaped shot table and its points.yaml. Owner: aryan.

Nothing here is a real player or a real ball. The generator plays a best-of-three practice match point by point
with the score rules of points.py, and plants a few tendencies so the report has something to find:

- the wearer's last shot cross-court and deep wins far more often than the rest (PLANT_WIN);
- under pressure the wearer goes down the line more and deep less (PLANT_STYLE), and makes fewer first serves;
- first serves out wide go unreturned more often than at the body.

The rows have rallytrack's columns (RT_COLUMNS, a copy of rallytrack's table.py COLUMNS that a test checks as
text) and the label MOCK; a few bounces are placed with one side seen (bounce_method one_side), so the report's
MOCK and PREDICTED (MOCK) classes both show. About one hitter in twelve is unknown, as from a watch that missed a
contact. The seed was picked so the planted patterns show: docs/frontier/TACTICS.md says so.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from tactics import features as ft
from tactics.points import FORMAT, Scorer, other

RT_COLUMNS = (
    "shot_id", "rally_id", "shot_in_rally", "is_serve", "t_hit_s", "t_hit_sd_s", "hitter", "hit_end",
    "t_bounce_s", "t_bounce_sd_s", "t_bounce_video_s", "bounce_frame", "landing_x_m", "landing_y_m",
    "landing_sd_x_m", "landing_sd_y_m", "landing_unc_m", "landing_cov", "landing_cov_track", "landing_side_m",
    "landing_depth_m", "box", "in_out", "in_out_point", "close_call", "line_margin_m", "bounce_method",
    "gap_before_s", "gap_after_s", "sound_used", "watch_used", "sync_unc_ms", "label", "source", "why_predicted",
    "missing", "flags",
)
DEFAULT_SEED = 6
SESSION = "mock-practice"
PLANT_WIN = {"cross deep": 0.82, "cross mid": 0.52, "line deep": 0.55, "line mid": 0.42, "middle deep": 0.45,
             "middle mid": 0.40, "short": 0.30}
PLANT_STYLE = {False: {"dir": (0.50, 0.22, 0.28), "depth": (0.18, 0.37, 0.45)},
               True: {"dir": (0.28, 0.46, 0.26), "depth": (0.25, 0.45, 0.30)}}
FIRST_IN = {False: 0.64, True: 0.50}
ZONES = {"T": (0.36, 0.28), "body": (0.24, 0.10), "wide": (0.40, 0.38)}  # share of first serves, unreturned share
MISS_LAST = 0.12  # the wearer's last shot goes out or into the net
ONE_SIDE = 0.06  # a bounce seen on one side only (PREDICTED (MOCK))
UNKNOWN_HITTER = 0.08


class _Gen:
    def __init__(self, seed: int) -> None:
        self.rng = np.random.default_rng(seed)
        self.rows: list[dict[str, Any]] = []
        self.t = 0.0

    def u(self, a: float, b: float) -> float:
        return float(self.rng.uniform(a, b))

    def pick(self, names: tuple[str, ...], probs: tuple[float, ...]) -> str:
        p = np.asarray(probs, float)
        return str(self.rng.choice(names, p=p / p.sum()))

    def row(self, rid: int, k: int, hitter: str, end: str, xy: tuple[float, float] | None, in_out: str,
            serve_box: tuple[str, float, float] | None = None) -> dict[str, Any]:
        self.t += self.u(0.9, 1.4) if k else self.u(12.0, 25.0)
        r = {c: None for c in RT_COLUMNS}
        method = "one_side" if self.rng.random() < ONE_SIDE else "cusp"
        seen = hitter if self.rng.random() > UNKNOWN_HITTER else "unknown"
        r.update(shot_id=f"{SESSION}:r{rid}:s{k}", rally_id=rid, shot_in_rally=k, is_serve=k == 0,
                 t_hit_s=round(self.t, 3), t_hit_sd_s=0.002, hitter=seen, hit_end=end, in_out=in_out,
                 label="MOCK", why_predicted="", source="MOCK", missing={}, flags=[], sound_used=True,
                 watch_used=seen != "unknown", sync_unc_ms=0.6)
        if seen == "unknown":
            r["missing"]["hitter"] = "no watch contact within 60 ms (MOCK)"
        if xy is not None:
            sd = 0.03 if method == "cusp" else 0.09
            r.update(t_bounce_s=round(self.t + 0.6, 3), t_bounce_sd_s=0.003, landing_x_m=round(xy[0], 3),
                     landing_y_m=round(xy[1], 3), landing_sd_x_m=sd, landing_sd_y_m=sd,
                     landing_unc_m=round(sd * 2 ** 0.5, 3), bounce_method=method)
        else:
            r["missing"]["landing_x_m"] = "the ball stopped at the net (MOCK)"
        if serve_box is not None:
            r.update(box=serve_box[0], landing_side_m=round(serve_box[1], 3), landing_depth_m=round(serve_box[2], 3))
        else:
            r["missing"]["box"] = "not a serve"
        return r


def _cam(end: str, x_h: float, depth: float) -> tuple[float, float]:
    """Hitter frame (x across, depth beyond the net) to rallytrack's court frame for a hitter at that end."""
    return (x_h, ft.NET_Y_M + depth) if end == "near" else (-x_h, ft.NET_Y_M - depth)


def _serve(g: _Gen, end: str, deuce: bool, zone: str) -> tuple[tuple[float, float], tuple[str, float, float]]:
    lo, hi = {"T": (0.15, 1.25), "body": (1.5, 2.6), "wide": (2.9, 3.95)}[zone]
    side, depth = g.u(lo, hi), g.u(3.5, 6.2)
    far = "far" if end == "near" else "near"
    box = f"{far}_{'deuce' if deuce else 'ad'}"
    sign = {"far_deuce": -1.0, "far_ad": 1.0, "near_deuce": 1.0, "near_ad": -1.0}[box]
    x = sign * side
    y = ft.NET_Y_M + depth if far == "far" else ft.NET_Y_M - depth
    return (x, y), (box, side, depth)


def _other_shot(g: _Gen, end: str) -> tuple[float, float]:
    """The other player's ball, landing in the wearer's half (their hitter frame: beyond the net from them)."""
    x = g.u(1.1, 3.9) * (1 if g.rng.random() < 0.5 else -1)
    return _cam(end, x, g.u(3.0, 11.4))


def _wearer_shot(g: _Gen, end: str, prev_xy: tuple[float, float], d: str, dep: str) -> tuple[float, float]:
    hit_x = prev_xy[0]  # rallytrack's frame: a sign comparison does not need the hitter's frame
    s = 1.0 if hit_x >= 0 else -1.0
    if abs(hit_x) < ft.MIDDLE_M and d != "middle":
        s = 1.0 if g.rng.random() < 0.5 else -1.0
    lx = {"line": s * g.u(1.3, 3.8), "cross": -s * g.u(1.3, 3.8), "middle": g.u(-0.8, 0.8)}[d]
    depth = {"short": g.u(2.5, 6.2), "mid": g.u(6.6, 8.8), "deep": g.u(9.2, 11.6)}[dep]
    x_h = lx if end == "near" else -lx
    return _cam(end, x_h, depth)


def _rally(g: _Gen, rid: int, rows: list[dict[str, Any]], srv: str, ends: dict[str, str], pres: bool
           ) -> tuple[str, str]:
    """The shots after the serve, ending on the wearer's planted last shot, then how the point ended."""
    n_more = 1 + int(g.rng.geometric(0.16))
    last_wearer = n_more if (n_more % 2 == 1) == (srv == "other") else n_more + 1
    hitter = other(srv)
    pattern = ("", "")
    for k in range(1, last_wearer + 1):
        if hitter == "other":
            rows.append(g.row(rid, k, "other", ends["other"], _other_shot(g, ends["other"]), "in"))
        else:
            st = PLANT_STYLE[pres]
            d = g.pick(("cross", "line", "middle"), st["dir"])
            dep = g.pick(("short", "mid", "deep"), st["depth"])
            prev = (rows[-1]["landing_x_m"], rows[-1]["landing_y_m"])
            xy = _wearer_shot(g, ends["wearer"], prev, d, dep)
            rows.append(g.row(rid, k, "wearer", ends["wearer"], xy, "in"))
            pattern = (ft.direction(prev[0], xy[0]), dep)
        hitter = other(hitter)
    last = rows[-1]
    if g.rng.random() < MISS_LAST:
        last["in_out"] = "out"
        y = last["landing_y_m"]
        last["landing_y_m"] = round(ft.NET_Y_M + (12.6 if y > ft.NET_Y_M else -12.6), 3)
        return "other", "unforced error"
    d, dep = pattern
    p_win = PLANT_WIN["short"] if dep == "short" else PLANT_WIN[f"{d} {dep}"]
    if g.rng.random() < p_win:
        if g.rng.random() < 0.4:
            xy = _other_shot(g, ends["other"])
            xy = (xy[0], ft.NET_Y_M + (-12.8 if xy[1] < ft.NET_Y_M else 12.8))
            rows.append(g.row(rid, len(rows), "other", ends["other"], xy, "out"))
            return "wearer", "unforced error"
        return "wearer", "winner" if g.rng.random() < 0.5 else "forced error"
    rows.append(g.row(rid, len(rows), "other", ends["other"], _other_shot(g, ends["other"]), "in"))
    return "other", "winner"


def generate(seed: int = DEFAULT_SEED) -> tuple[dict[str, Any], dict[str, Any]]:
    """(the rallytrack-shaped table, the points sheet as a mapping)."""
    g = _Gen(seed)
    fmt = {**FORMAT, "best_of": 3}
    sc = Scorer(fmt, "wearer")
    lines: list[dict[str, Any]] = []
    rid = 0
    while not sc.over and len(lines) < 400:
        now = sc.peek()
        srv = now["server_by_score"]
        pres = now["pressure"]
        we_end = "near" if ((now["games_played"] + 1) // 2) % 2 == 0 else "far"
        ends = {"wearer": we_end, "other": "far" if we_end == "near" else "near"}
        serve = "first"
        first_in = FIRST_IN[pres] if srv == "wearer" else 0.62
        if g.rng.random() > first_in:
            serve = "second"
            if g.rng.random() < 0.09:
                winner = other(srv)
                lines.append({"rally": None, "server": srv, "winner": winner, "how": "double fault",
                              "serve": "second"})
                sc.add(winner)
                continue
        zone = g.pick(tuple(ZONES), tuple(v[0] for v in ZONES.values()))
        xy, box = _serve(g, ends[srv], now["deuce_court"], zone)
        rows = [g.row(rid, 0, srv, ends[srv], xy, "in", box)]
        unret = ZONES[zone][1] if (srv == "wearer" and serve == "first") else 0.10
        if g.rng.random() < unret:
            winner, how = srv, "winner"
        else:
            winner, how = _rally(g, rid, rows, srv, ends, pres)
        g.rows += rows
        lines.append({"rally": f"{SESSION}:r{rid}", "server": srv, "winner": winner, "how": how, "serve": serve})
        rid += 1
        sc.add(winner)
    table = {"report_only": True, "label": "MOCK", "sport": "tennis", "mock": True,
             "provenance": {"made_by": "python -m tactics mock", "seed": int(seed),
                            "note": "MOCK: a made-up practice match, no footage, in rallytrack's table shape"},
             "rows": g.rows}
    sheet = {"kind": "tactics_points", "mock": True, "label": "COUNT (MOCK: made up, as if typed by hand)",
             "format": fmt, "first_server": "wearer", "points": lines}
    return table, sheet


def sheet_yaml(sheet: dict[str, Any]) -> str:
    """points.yaml as a person would type it: one line per point."""
    f = sheet["format"]
    out = ["# tactics points sheet: one line per point, typed by hand (COUNT).",
           "# MOCK: made up by python -m tactics mock, not a real match." if sheet.get("mock") else "#",
           "kind: tactics_points", f"mock: {'true' if sheet.get('mock') else 'false'}",
           "format: {" + ", ".join(f"{k}: {str(v).lower() if isinstance(v, bool) else ('null' if v is None else v)}"
                                   for k, v in f.items()) + "}",
           f"first_server: {sheet['first_server']}", "points:"]
    for p in sheet["points"]:
        parts = [f"rally: {chr(34) + p['rally'] + chr(34) if p['rally'] is not None else 'null'}",
                 f"server: {p['server']}", f"winner: {p['winner']}"]
        if p.get("how"):
            parts.append(f"how: {p['how']}")
        if p.get("serve"):
            parts.append(f"serve: {p['serve']}")
        out.append("  - {" + ", ".join(parts) + "}")
    return "\n".join(out) + "\n"


__all__ = ["DEFAULT_SEED", "PLANT_STYLE", "PLANT_WIN", "RT_COLUMNS", "SESSION", "generate", "sheet_yaml"]
