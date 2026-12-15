"""The serve table: one row per serve, joining the swing to its ball. Owner: aryan.

Per serve (the label page's marks, the calibration, the pose, the watch):

- landing_x_m, landing_y_m: the clicked first bounce mapped through the homography (court metres); landing_side_m and
  landing_depth_m are the same point in box coordinates (court.py). MEASURED (MOCK for a mock session).
- landing_sd_x_m, landing_sd_y_m (one sigma) and landing_unc_m (their root sum of squares) add three parts:
  the homography's own uncertainty (jittered refits), the bounce click (ASSUMED bounce_click_sd_px, mapped by the
  local metres-per-pixel), and the frame timing: the ball moves v / fps between frames, and the click is taken to
  be on the ground, where the ball meets the court, within half of that along the flight (SD v / (fps sqrt 12), v
  ASSUMED bounce_speed_mps). That holds only for a click where the ball meets the court. A click on the ball in the
  air (any frame but the bounce frame) or on its centre is NOT covered: the ground homography maps a ball in the air
  LONG, by about 7 x its height with the planned phone, which is 20 to 40 cm at 4K60 half a frame either side of the
  bounce. That error is one-way (long), not zero-mean. The damp-ball check (`python -m serve check`) measures
  whether all this is honest: a steady positive depth error there points first at clicks on the ball in the air.
- in_out: in or out from the landing against the box (lines are in); net from your call. call_agrees compares
  it with your call; close_call marks a landing within 2 sigma of a line.
- dist_to_target_m: from the landing to the called target's spot (court.TARGET_BOX, ASSUMED; with target zones,
  serve/targets.py, the zone's middle). The zones themselves go into `assumed.target_zones`.
- the six swing measures (swing.MEASURES), ball_speed_proxy_mps (the distance from the server's feet to the
  bounce over the time from contact to bounce: an average over the flight, not the speed off the racket; empty
  without pose, because the feet are then unknown) and sync_unc_ms.

An empty cell always has its reason in `missing`. Labels per column are in `labels`.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from serve import court as ct
from serve import labels as lb
from serve import swing as sw
from serve import watchjoin as wj
from serve.camera import Camera, from_homography
from serve.homography import Calibration

BOUNCE_CLICK_SD_PX = 2.0  # ASSUMED: a bounce click's error at 4K (the ball is about 9 px across in the far box)
BOUNCE_SPEED_MPS = 25.0  # ASSUMED: the ball's speed along the court at the bounce, for the frame-timing term
FLIGHT_GUESS_S = 0.6  # ASSUMED: contact to bounce, only to place a serve with no contact click on the watch clock
SERVER_SPOT = {"deuce": (0.8, -0.3), "ad": (-0.8, -0.3)}  # ASSUMED, only for the flight direction without pose
NO_FEET = "the server's feet are unknown (no pose, or no feet seen in it), so there is no distance to the bounce"

COLUMNS = ["serve_id", "t_s", "bounce_frame", "contact_frame", "target", "type", "damp", "call",
           "landing_x_m", "landing_y_m", "landing_side_m", "landing_depth_m", "landing_sd_x_m", "landing_sd_y_m",
           "landing_unc_m", "in_out", "call_agrees", "close_call", "dist_to_target_m", *sw.MEASURES,
           "ball_speed_proxy_mps", "sync_unc_ms"]


def _r(v: Any, nd: int = 4) -> Any:
    return None if v is None or not np.isfinite(v) else round(float(v), nd)


def landing(cal: Calibration, uv: list[float], fps: float, flight_dir: np.ndarray, click_sd_px: float,
            speed_mps: float) -> tuple[np.ndarray, np.ndarray]:
    """(court xy, 2x2 covariance) of a clicked bounce."""
    xy = cal.to_court(np.array([uv]))[0]
    cov = cal.point_cov(np.asarray(uv, float), click_sd_px)
    d = flight_dir / max(float(np.linalg.norm(flight_dir)), 1e-9)
    cov = cov + (speed_mps / (fps * np.sqrt(12.0))) ** 2 * np.outer(d, d)
    return xy, cov


def build(labels: dict[str, Any], cal: Calibration, pose: dict[str, dict[str, Any]] | None = None,
          join: wj.WatchJoin | None = None, *, mock: bool = False, click_sd_px: float = BOUNCE_CLICK_SD_PX,
          bounce_speed_mps: float = BOUNCE_SPEED_MPS,
          targets: dict[str, tuple[float, float]] | None = None, watch_why: str = "no watch export given",
          pose_why: str = "no pose given", target_zones: dict[str, dict[str, Any]] | None = None) -> dict[str, Any]:
    """The table (rows, columns, meta) from checked labels and a calibration."""
    meta = labels["meta"]
    fps, side, hand = float(meta["fps"]), meta["side"], meta["hand"]
    label = lb.data_label(mock or meta.get("label") == lb.MOCK)
    cam: Camera | None
    try:
        cam = from_homography(cal.H, *cal.size)
        cam_why = ""
    except ValueError as exc:
        cam, cam_why = None, str(exc)
    targets = targets or ct.TARGET_BOX
    rows = []
    for s in labels["serves"]:
        row: dict[str, Any] = {c: None for c in COLUMNS}
        missing: dict[str, str] = {}
        flags: list[str] = []
        b = s["bounce"]
        t_b = None if b is None else b["frame"] / fps
        t_c = None if s["contact_frame"] is None else s["contact_frame"] / fps
        row.update(serve_id=s["id"], bounce_frame=None if b is None else b["frame"], contact_frame=s["contact_frame"],
                   target=s["target"], type=s["type"], damp=s["damp"], call=s["call"],
                   t_s=_r(t_c if t_c is not None else t_b, 3))
        p = None if pose is None else pose.get(s["id"])

        # the watch
        impact_s = None
        if join is None:
            for k in sw.WATCH_MEASURES:
                missing[k] = watch_why
        else:
            guess = None if t_b is None else t_b - FLIGHT_GUESS_S
            vals, why = wj.numbers(join, t_c, guess)
            impact_s = vals["impact_video_s"]
            for k in sw.WATCH_MEASURES:
                row[k] = _r(vals[k], 3)
                if vals[k] is None:
                    missing[k] = why.get(k, "not found")
            if "shock_g_flag" in why:
                flags.append(why["shock_g_flag"])
            if impact_s is not None:
                row["sync_unc_ms"] = _r(join.unc_ms(impact_s), 2)
        contact_s = t_c if t_c is not None else impact_s

        # the video swing measures
        if cam is None:
            vals, why = {k: None for k in sw.POSE_MEASURES}, {k: cam_why for k in sw.POSE_MEASURES}
        elif p is None:
            vals, why = {k: None for k in sw.POSE_MEASURES}, {k: pose_why for k in sw.POSE_MEASURES}
        else:
            apex = None if s["apex"] is None else (s["apex"]["frame"] / fps, s["apex"]["xy"])
            vals, why = sw.pose_measures(p, cal, cam, fps, hand, contact_s, impact_s, apex)
        for k in sw.POSE_MEASURES:
            row[k] = _r(vals[k], 3)
            if vals[k] is None:
                missing[k] = why.get(k, "not found")

        # the ball
        g = sw.server_ground(p, cal, fps, contact_s) if p is not None else None
        g_basis = "pose"
        if g is None:
            g, g_basis = np.array(SERVER_SPOT[side], float), "ASSUMED server spot"
        if b is None:
            for k in ("landing_x_m", "landing_y_m", "landing_unc_m", "dist_to_target_m", "ball_speed_proxy_mps"):
                missing[k] = "no bounce clicked (called net)" if s["call"] == "net" else "no bounce clicked"
            row["in_out"] = "net" if s["call"] == "net" else None
        else:
            uv = b["xy"]
            xy0 = cal.to_court(np.array([uv]))[0]
            dist = float(np.linalg.norm(xy0 - g))
            speed_proxy = None
            if g_basis != "pose":  # never from the ASSUMED server spot
                missing["ball_speed_proxy_mps"] = NO_FEET
            elif contact_s is not None and t_b is not None and t_b > contact_s:
                speed_proxy = dist / (t_b - contact_s)
            else:
                missing["ball_speed_proxy_mps"] = "no contact time before the bounce"
            xy, cov = landing(cal, uv, fps, xy0 - g, click_sd_px, bounce_speed_mps)
            sd = np.sqrt(np.clip(np.diag(cov), 0, None))
            boxc = ct.to_box(xy, side)[0]
            inside = bool(ct.is_in(xy, side)[0])
            row.update(landing_x_m=_r(xy[0]), landing_y_m=_r(xy[1]), landing_side_m=_r(boxc[0]),
                       landing_depth_m=_r(boxc[1]), landing_sd_x_m=_r(sd[0]), landing_sd_y_m=_r(sd[1]),
                       landing_unc_m=_r(float(np.hypot(*sd))), ball_speed_proxy_mps=_r(speed_proxy, 2),
                       close_call=bool(ct.close_to_line(xy, sd, side)[0]))
            row["landing_cov"] = [[_r(cov[0, 0], 6), _r(cov[0, 1], 6)], [_r(cov[1, 0], 6), _r(cov[1, 1], 6)]]
            if s["call"] == "net":
                row["in_out"] = "net"
                flags.append("a bounce is clicked but the serve is called net")
            else:
                row["in_out"] = "in" if inside else "out"
                row["call_agrees"] = row["in_out"] == s["call"]
            if s["target"]:
                row["dist_to_target_m"] = _r(float(np.linalg.norm(xy - ct.target_xy(s["target"], side, targets))))
            else:
                missing["dist_to_target_m"] = "no target called"
        if join is None:
            missing["sync_unc_ms"] = watch_why
        elif row["sync_unc_ms"] is None:
            missing["sync_unc_ms"] = "no watch knock for this serve"
        row["missing"] = missing
        row["flags"] = flags
        rows.append(row)
    col_labels = {c: label for c in COLUMNS}
    col_labels.update(serve_id="ID", target="CALLED", type="CALLED", damp="CALLED", call="CALLED",
                      bounce_frame="CLICKED", contact_frame="CLICKED")
    n = len(rows)
    return lb.stamp({
        "kind": "serve_table", "session": meta.get("session"), "clip": meta.get("clip"), "side": side, "hand": hand,
        "fps": fps, "size": list(cal.size), "columns": COLUMNS, "column_labels": col_labels,
        "units": dict(sw.UNITS, landing_x_m="m", landing_y_m="m", ball_speed_proxy_mps="m/s", sync_unc_ms="ms"),
        "measures": list(sw.MEASURES), "rows": rows,
        "assumed": {"bounce_click_sd_px": click_sd_px, "bounce_speed_mps": bounce_speed_mps,
                    "targets_box_m": {k: list(v) for k, v in targets.items()}, "flight_guess_s": FLIGHT_GUESS_S,
                    **({"target_zones": target_zones} if target_zones else {}),
                    "server_plane": "ball and wrist taken to be in the vertical plane through the server's feet",
                    "principal_point": "the frame's centre (for the camera behind the homography)"},
        "calibration": {"n_points": len(cal.names), "rms_px": _r(float(np.sqrt(np.mean(cal.resid_px ** 2))), 3),
                        "click_sd_px": _r(cal.click_sd_px, 3), "click_sd_basis": cal.click_sd_basis},
        "camera": None if cam is None else {"f_px": _r(cam.f, 1), "position_m": [_r(v, 3) for v in cam.C]},
        "watch": None if join is None else {"basis": join.basis, "fit": join.fit_report, "source": join.rec.source,
                                            "mock": bool(join.rec.mock), "rate_hz": join.rec.rate_hz},
        "counts": {"serves": n, "with_landing": sum(r["landing_x_m"] is not None for r in rows),
                   **{f"with_{k}": sum(r[k] is not None for r in rows) for k in sw.MEASURES}},
        "notes": [lb.SHOCK_NOTE, lb.SPIN_NOTE,
                  "ball_speed_proxy_mps is an average over the flight from the server's feet to the bounce, not the "
                  "speed off the racket."],
    }, label)


def csv_rows(table: dict[str, Any]) -> list[dict[str, Any]]:
    return [{c: r.get(c) for c in table["columns"]} for r in table["rows"]]


def markdown(table: dict[str, Any]) -> str:
    """A short summary of the table."""
    c = table["counts"]
    lines = [f"# Serve table: {table.get('session') or 'session'} ({table['label']}, report only)", "",
             f"{c['serves']} serves, {c['with_landing']} with a clicked landing. Side {table['side']}, "
             f"{table['hand']}-handed. Labels: landing and swing numbers {table['label']}; targets, types and "
             "calls are as you called them.", "",
             "| measure | serves with it | most common reason when empty |", "|---|---|---|"]
    for k in table["measures"]:
        reasons = [r["missing"][k] for r in table["rows"] if k in r["missing"]]
        top = max(set(reasons), key=reasons.count) if reasons else ""
        lines.append(f"| {k} ({table['units'][k]}) | {c['with_' + k]} | {top} |")
    lines += ["", f"Calibration: {table['calibration']['n_points']} points, reprojection RMS "
              f"{table['calibration']['rms_px']} px, click SD {table['calibration']['click_sd_px']} px "
              f"({table['calibration']['click_sd_basis']}).", ""]
    if table["watch"]:
        lines.append(f"Watch joined by {table['watch']['basis']}.")
    lines += [f"- {n}" for n in table["notes"]]
    return "\n".join(lines) + "\n"
