"""Rows, columns, missing, flags and labels (SPEC 3.3, 3.4). Owner: aryan.

One row per shot: its hit and its first bounce. Column names follow services/serve/table.py where serve has the
column (serve is not imported). A shot with no first bounce in view still has a row, with a reason in `missing` for
each empty cell. Labels: MOCK for any synthetic session; MEASURED only for a real recording with a person's clicks
on this session's own file (at least 6 named points, no machine word in source or clicked_by), an unmoved camera
and a bounce the picture shows on both sides ("cusp"); PREDICTED for every other row, with the reason.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from . import core
from . import court as ct
from . import fit as ft
from . import uncert as uc

COLUMNS = (
    "shot_id", "rally_id", "shot_in_rally", "is_serve", "t_hit_s", "t_hit_sd_s", "hitter", "hit_end",
    "t_bounce_s", "t_bounce_sd_s", "t_bounce_video_s", "bounce_frame", "landing_x_m", "landing_y_m",
    "landing_sd_x_m", "landing_sd_y_m", "landing_unc_m", "landing_cov", "landing_cov_track", "landing_side_m",
    "landing_depth_m", "box", "in_out", "in_out_point", "close_call", "line_margin_m", "bounce_method",
    "gap_before_s", "gap_after_s", "sound_used", "watch_used", "sync_unc_ms", "label", "source", "why_predicted",
    "missing", "flags",
)
BOUNCE_COLS = ("t_bounce_s", "t_bounce_sd_s", "t_bounce_video_s", "bounce_frame", "landing_x_m", "landing_y_m",
               "landing_sd_x_m", "landing_sd_y_m", "landing_unc_m", "landing_cov", "landing_cov_track", "in_out_point",
               "close_call", "line_margin_m", "bounce_method", "gap_before_s", "gap_after_s")
SERVE_COLS = ("landing_side_m", "landing_depth_m", "box")
SERVE_MIN_H = 1.8
SOURCES = {
    "cusp": "the picture shows both sides of the touch-down; joint flight fit on the clicked court map",
    "one_side+sound": "one side seen; the instant from a matched sound, the place on the seen flight's track",
    "one_side": "one side seen; the instant and place lean on the flight model and its neighbours",
    "sound+arc": "neither side seen; the instant from a matched sound, the place carried by the neighbours' flights",
    "arc": "neither side seen; instant and place from the flight model alone",
}


def label_for(inputs: Any, method: str | None, failed: bool) -> tuple[str, str]:
    """(label, why_predicted) by SPEC 3.4."""
    if getattr(inputs, "label", "MOCK") == core.MOCK:
        return core.MOCK, ""
    why = []
    clicks = inputs.clicks
    words = f"{clicks.source} {clicks.clicked_by}".lower()
    if clicks.n_points < 6:
        why.append("the court map has fewer than 6 clicked named points")
    if any(w in words for w in core.MACHINE_WORDS):
        why.append("the court clicks name a machine, not a person")
    if getattr(inputs, "clicks_other_file", False):
        why.append("the court clicks were made on another file")
    if getattr(inputs, "camera_moved", False):
        why.append("the camera moved since the clicks")
    if method != "cusp":
        why.append("the bounce was placed by sound or by the flight model, not seen on both sides")
    if failed:
        why.append("the joint solve failed; start values")
    if why:
        return core.PREDICTED, "; ".join(why)
    return core.MEASURED, ""


def _blank(ri: int, k: int, shot_id: str) -> dict[str, Any]:
    r = {c: None for c in COLUMNS}
    r.update(shot_id=shot_id, rally_id=ri, shot_in_rally=k, missing={}, flags=[])
    return r


def _method(t_in: np.ndarray, t_out: np.ndarray, tb: float, sound: bool) -> tuple[str, float | None, float | None]:
    gb = float(tb - t_in.max()) if len(t_in) else None
    ga = float(t_out.min() - tb) if len(t_out) else None
    sb = gb is not None and gb <= ft.SIDE_S
    sa = ga is not None and ga <= ft.SIDE_S
    if sb and sa:
        return "cusp", gb, ga
    if sb or sa:
        return ("one_side+sound" if sound else "one_side"), gb, ga
    return ("sound+arc" if sound else "arc"), gb, ga


def rows_solved(sv: ft.Solved, rs: Any, ri: int, hits: list[dict[str, Any]], inputs: Any, sw: Any, sport: Any,
                surf: Any, clock: Any, sh: Any, cam: Any) -> list[dict[str, Any]]:
    m = sv.model
    ev = sv.events
    th = sv.theta
    H = inputs.size[1]
    tc = surf.tc_s
    hit_by_t = {round(h["t_vid"], 6): h for h in hits}
    hits_sorted = sorted(hits, key=lambda h: h["t_vid"])
    t_s = m.sample_t(ft.Overrides(kd=0, tc=0, d_clip=clock.d_clip, t_ro=clock.t_ro))
    rows = []
    k_shot = 0
    for i, e in enumerate(ev):
        if e.kind != "hit":
            continue
        o = m.off[i]
        row = _blank(ri, k_shot, f"{inputs.name}:r{ri}:s{k_shot}")
        k_shot += 1
        t_h = float(th[o])
        b, a = m.before.get(i, -1), m.after.get(i, -1)
        fl_def = b if b >= 0 else a
        Xh = sv.point(fl_def, t_h) if fl_def >= 0 else None
        row["t_hit_s"] = t_h
        row["t_hit_sd_s"] = float(math.sqrt(max(sv.P_total[o, o], 0.0)))
        end = ct.hit_end(float(Xh[1])) if Xh is not None and np.all(np.isfinite(Xh)) else None
        row["hit_end"] = end
        h = min(hits_sorted, key=lambda q: abs(q["t"] - t_h), default=None)
        if h is not None and abs(h["t"] - t_h) < 0.1:
            row["hitter"] = h["hitter"]
            if h.get("hitter_why"):
                row["missing"]["hitter"] = h["hitter_why"]
            for f in h.get("flags", []):
                row["flags"].append(f)
        else:
            row["hitter"] = "unknown"
            row["missing"]["hitter"] = "no hit matched in the watch step"
        first = i == 0
        is_serve = bool(first and Xh is not None and (Xh[1] < 1.5 or Xh[1] > ct.LENGTH_M - 1.5) and
                        Xh[2] > SERVE_MIN_H)
        row["is_serve"] = is_serve
        row["watch_used"] = e.watch is not None
        sounds = [e.onset is not None]
        nxt = ev[i + 1] if i + 1 < len(ev) else None
        if nxt is None or nxt.kind != "bounce":
            # no first bounce: into the net, out of the frame, or not seen
            reason = "no first bounce in the picture (the ball left the frame or was not seen)"
            fl_last = a
            if fl_last >= 0:
                tl = rs.t_last
                Xe = sv.point(fl_last, tl)
                if np.all(np.isfinite(Xe)) and abs(Xe[1] - ct.NET_Y_M) < 1.5 and nxt is None:
                    row["in_out"] = "net"
                    reason = "the ball stopped at the net"
            for c in BOUNCE_COLS:
                row["missing"][c] = reason
            if row["in_out"] is None:
                row["missing"]["in_out"] = reason
            if not is_serve:
                for c in SERVE_COLS:
                    row["missing"][c] = "not a serve"
            else:
                for c in SERVE_COLS:
                    row["missing"][c] = reason
            row["sound_used"] = any(sounds)
            row["sync_unc_ms"] = 1000.0 * math.sqrt(clock.cov[0, 0])
            row["label"], row["why_predicted"] = label_for(inputs, None, False)
            if row["label"] == core.PREDICTED:
                row["why_predicted"] = "no bounce"
            row["source"] = "no first bounce"
            rows.append(row)
            continue
        j = i + 1
        ob = m.off[j]
        bx, by, tbb = float(th[ob]), float(th[ob + 1]), float(th[ob + 2])
        vin = th[ob + 3:ob + 6]
        failed = False
        why_fail = []
        if not sv.converged:
            why_fail.append("no convergence")
        if vin[2] >= 0:
            why_fail.append("a ball rising into the court")
        if np.linalg.norm(vin) > sport.top_speed_mps:
            why_fail.append("a speed over the sport's top speed")
        if not ct.in_hull(np.array([[bx, by]]))[0]:
            why_fail.append("a point outside the court's hull plus 4 m")
        if why_fail and nxt.start is not None:
            failed = True
            bx, by, tbb = float(nxt.start.bxy[0]), float(nxt.start.bxy[1]), float(nxt.start.tb)
            row["flags"].append("solve_failed: " + ", ".join(why_fail))
        sel = slice(ob, ob + 3)
        Pt = sv.P_total[sel, sel]
        Ptr = sv.P_track[sel, sel]
        fin = [k for k, f in enumerate(m.flights) if f.ev == j and f.kind == "in"]
        fout = [k for k, f in enumerate(m.flights) if f.ev == j and f.kind == "out"]
        t_in = t_s[m.use & np.isin(m.fl_of, fin)]
        t_out = t_s[m.use & np.isin(m.fl_of, fout)]
        sound_b = nxt.onset is not None
        method, gb, ga = _method(t_in, t_out, tbb, sound_b)
        cov = uc.inflate(Pt[:2, :2], method)
        cov_tr = uc.inflate(Ptr[:2, :2], method)
        B = np.array([bx, by, sport.radius_m])
        uvb = cam.project(B[None, :])[0]
        vb = float(uvb[1]) if np.all(np.isfinite(uvb)) else H / 2.0
        t_vid = tbb - clock.d_clip - clock.t_ro * (vb / H - 0.5)
        frame = int(np.argmin(np.abs(sh.stamps - t_vid)))
        sx, sy = math.sqrt(max(cov[0, 0], 0)), math.sqrt(max(cov[1, 1], 0))
        row.update(t_bounce_s=tbb, t_bounce_sd_s=float(math.sqrt(max(Pt[2, 2], 0.0)) *
                                                      (uc.COVER_K if method == "cusp" else uc.COVER_K * uc.EXTRAP_K)),
                   t_bounce_video_s=float(t_vid), bounce_frame=frame, landing_x_m=bx, landing_y_m=by,
                   landing_sd_x_m=sx, landing_sd_y_m=sy, landing_unc_m=math.hypot(sx, sy),
                   landing_cov=cov.tolist(), landing_cov_track=cov_tr.tolist(), bounce_method=method,
                   gap_before_s=gb, gap_after_s=ga)
        if gb is None:
            row["missing"]["gap_before_s"] = "no sample before the touch-down"
        if ga is None:
            row["missing"]["gap_after_s"] = "no sample after the touch-down"
        hit_x = float(Xh[0]) if Xh is not None and np.all(np.isfinite(Xh)) else 0.0
        if end is None:
            end = "near" if by > ct.NET_Y_M else "far"
            row["hit_end"] = end
            row["flags"].append("hit_end from the landing half")
        area = ct.target_area(is_serve, end, hit_x)
        row.update(uc.call(np.array([bx, by]), cov, area))
        if is_serve:
            sb = ct.to_box(np.array([[bx, by]]), area.name)[0]
            row.update(landing_side_m=float(sb[0]), landing_depth_m=float(sb[1]), box=area.name)
        else:
            for c in SERVE_COLS:
                row["missing"][c] = "not a serve"
        row["sound_used"] = bool(any(sounds) or sound_b)
        row["sync_unc_ms"] = 1000.0 * math.sqrt(clock.cov[0, 0])
        for f in nxt.flags:
            row["flags"].append(f)
        if nxt.inserted:
            row["flags"].append("bounce_not_a_junction")
        row["label"], row["why_predicted"] = label_for(inputs, method, failed)
        row["source"] = SOURCES[method]
        rows.append(row)
    return rows


def rows_unsolved(rs: Any, ri: int, hits: list[dict[str, Any]], inputs: Any, sw: Any) -> list[dict[str, Any]]:
    rows = []
    k = 0
    for e in rs.events:
        if e.kind != "hit":
            continue
        row = _blank(ri, k, f"{inputs.name}:r{ri}:s{k}")
        k += 1
        row["t_hit_s"] = e.t
        row["hitter"] = "unknown"
        for c in COLUMNS:
            if row[c] is None and c not in ("t_hit_s",):
                row["missing"][c] = "the rally could not be solved (no bounce with start values)"
        row["label"], row["why_predicted"] = label_for(inputs, None, True)
        row["source"] = "unsolved"
        rows.append(row)
    return rows
