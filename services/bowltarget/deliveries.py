"""The delivery table: one row per delivery, its pitching point on the pitch with an uncertainty. Owner: aryan.

Per delivery (the label page's marks, the calibration, the session's targets, and optional files):

- pitch_x_m, pitch_y_m: the clicked pitching point mapped through the homography (pitch metres, pitch.py's axes).
  length_m is pitch_y_m (from the batter's stumps); off_m is pitch_x_m turned to the off side of that block's
  batter (+ off, - leg). MEASURED (MOCK for a mock session).
- sd_x_m, sd_y_m (one sigma): three parts added, as serve's table adds them (services/serve/table.py): the
  homography's own uncertainty (jittered refits), the click (ASSUMED PITCH_CLICK_SD_PX, mapped by the local metres
  per pixel), and the frame timing: the ball moves v / fps between frames and the click is taken to be where the
  ball meets the pitch, within half of that along the ball's path (SD v / (fps sqrt 12)). v is the radar reading
  times PITCH_SPEED_SHARE when there is one, else the ASSUMED BALL_SPEED_AT_PITCH_MPS; the path runs from the
  bowler's ASSUMED release spot (pitch.release_xy) to the pitching point. A click on the ball in the air, or on its
  centre, is NOT covered: the ground mapping puts a ball in the air further from the camera than it is. From behind
  the bowler that reads too full (shorter length), from behind the batter too short. That error is one-way.
- pace_kph: a radar reading typed on the label page, or from a radar file (csv or json with delivery_id and
  pace_kph). MEASURED (MOCK for a mock session). Radar guns read near the release, not at the pitch.
- body and watch measures (stats.MEASURES) from an optional measures file (csv or json with delivery_id): MEASURED,
  or the file's own label (MOCK).

An empty cell always has its reason in `missing`.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from bowltarget import io
from bowltarget import labels as lb
from bowltarget import pitch as pt
from bowltarget.homography import Calibration
from bowltarget.stats import MEASURES
from bowltarget.targets import Plan

PITCH_CLICK_SD_PX = 1.5  # ASSUMED: a pitching-point click's error in pixels (the ball's foot, zoomed in)
BALL_SPEED_AT_PITCH_MPS = 28.0  # ASSUMED: the ball's speed along the pitch where it lands, without a radar reading
PITCH_SPEED_SHARE = 0.85  # ASSUMED: the ball keeps this share of its radar (release) speed by the time it pitches
COLUMNS = ["delivery_id", "block", "result", "frame", "t_s", "pitch_x_m", "pitch_y_m", "length_m", "off_m",
           "sd_x_m", "sd_y_m", "batter", "pace_kph", *[m for m in MEASURES if m != "pace_kph"]]


def _r(v: Any, nd: int = 4) -> Any:
    return None if v is None or not np.isfinite(v) else round(float(v), nd)


def _f(v: Any) -> float | None:
    if isinstance(v, bool) or v in (None, ""):
        return None
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def pitching_point(cal: Calibration, uv: list[float], fps: float, release: tuple[float, float], speed_mps: float,
                   click_sd_px: float = PITCH_CLICK_SD_PX) -> tuple[np.ndarray, np.ndarray]:
    """(pitch xy, 2x2 covariance) of a clicked pitching point."""
    xy = cal.to_pitch(np.array([uv]))[0]
    cov = cal.point_cov(np.asarray(uv, float), click_sd_px)
    d = xy - np.asarray(release, float)
    d = d / max(float(np.linalg.norm(d)), 1e-9)
    return xy, cov + (speed_mps / (fps * np.sqrt(12.0))) ** 2 * np.outer(d, d)


def build(labels: dict[str, Any], cal: Calibration | None, plan: Plan, *, radar: list[dict[str, Any]] | None = None,
          measures: list[dict[str, Any]] | None = None, measures_label: str | None = None, mock: bool = False,
          cal_why: str = "") -> dict[str, Any]:
    """The table (rows, columns, meta) from checked labels, a calibration (None: why in cal_why) and the plan."""
    meta = lb.check_meta(labels["meta"])
    fps = float(meta["fps"])
    mock = mock or meta.get("label") == lb.MOCK
    label = lb.MOCK if mock else lb.MEASURED
    m_label = lb.MOCK if mock or measures_label == lb.MOCK else lb.MEASURED
    release = pt.release_xy(plan.bowler_arm, plan.bowling_side)
    radar_by = {str(r["delivery_id"]): _f(r.get("pace_kph")) for r in radar or []}
    meas_by = {str(r["delivery_id"]): r for r in measures or []}
    rows = []
    for d in labels["deliveries"]:
        row: dict[str, Any] = {c: None for c in COLUMNS}
        missing: dict[str, str] = {}
        flags: list[str] = []
        t = plan.for_block(d["block"])
        batter = t.batter if t else plan.batter
        if t is None:
            flags.append(f"block {d['block']} has no target under bowling: targets:, so it is not judged")
        p = d["pitch"]
        row.update(delivery_id=d["id"], block=d["block"], result=d["result"], batter=batter,
                   frame=None if p is None else p["frame"], t_s=None if p is None else _r(p["frame"] / fps, 4))
        pace = d.get("pace_kph")
        if d["id"] in radar_by:
            if pace is not None and radar_by[d["id"]] is not None and abs(pace - radar_by[d["id"]]) > 0.05:
                flags.append(f"the radar file says {radar_by[d['id']]} km/h, the page {pace} km/h: the file's is kept")
            pace = radar_by[d["id"]] if radar_by[d["id"]] is not None else pace
        row["pace_kph"] = _r(pace, 1)
        if pace is None:
            missing["pace_kph"] = "no radar reading for this delivery"
        mrow = meas_by.get(d["id"])
        for m in MEASURES:
            if m == "pace_kph":
                continue
            v = None if mrow is None else _f(mrow.get(m))
            row[m] = _r(v, 4)
            if v is None:
                missing[m] = "no measures file given" if measures is None else (
                    "this delivery is not in the measures file" if mrow is None else "not in the measures file")
        if p is None:
            why = lb.RESULT_WORDS[d["result"]]
            for k in ("pitch_x_m", "pitch_y_m", "length_m", "off_m"):
                missing[k] = f"no pitching point: {why}"
        elif cal is None:
            for k in ("pitch_x_m", "pitch_y_m", "length_m", "off_m"):
                missing[k] = f"no pitch calibration ({cal_why})"
        else:
            speed = pace / 3.6 * PITCH_SPEED_SHARE if pace is not None else BALL_SPEED_AT_PITCH_MPS
            xy, cov = pitching_point(cal, p["xy"], fps, release, speed)
            sd = np.sqrt(np.clip(np.diag(cov), 0, None))
            row.update(pitch_x_m=_r(xy[0]), pitch_y_m=_r(xy[1]), length_m=_r(xy[1]),
                       off_m=_r(float(pt.off_m(xy[0], batter))), sd_x_m=_r(sd[0]), sd_y_m=_r(sd[1]))
            row["cov"] = [[_r(cov[0, 0], 6), _r(cov[0, 1], 6)], [_r(cov[1, 0], 6), _r(cov[1, 1], 6)]]
            if not (-0.5 <= xy[1] <= pt.PITCH_LENGTH_M and abs(xy[0]) <= 3.0):
                flags.append("the pitching point maps off the pitch: check the click and the crease corners")
        row["missing"], row["flags"] = missing, flags
        rows.append(row)
    labels_by = {c: label for c in COLUMNS}
    labels_by.update(delivery_id="ID", block="CALLED", result="CALLED", frame="CLICKED", t_s="CLICKED",
                     batter="ASSUMED", **{m: m_label for m in MEASURES if m != "pace_kph"})
    return io.stamp({
        "kind": "bowl_deliveries", "session": meta.get("session"), "clip": meta.get("clip"), "fps": fps,
        "size": meta["size"], "columns": COLUMNS, "column_labels": labels_by, "measures_label": m_label,
        "rows": rows, "bowler_arm": plan.bowler_arm, "bowling_side": plan.bowling_side, "batter": plan.batter,
        "assumed": {"pitch_click_sd_px": PITCH_CLICK_SD_PX, "ball_speed_at_pitch_mps": BALL_SPEED_AT_PITCH_MPS,
                    "pitch_speed_share": PITCH_SPEED_SHARE, "release_xy_m": list(release)},
        "calibration": None if cal is None else io.plain(cal.summary()), "calibration_why": cal_why,
        "counts": {"deliveries": len(rows), "with_pitch": sum(r["pitch_x_m"] is not None for r in rows),
                   "with_pace": sum(r["pace_kph"] is not None for r in rows)},
    }, label)


__all__ = ["BALL_SPEED_AT_PITCH_MPS", "COLUMNS", "PITCH_CLICK_SD_PX", "build", "pitching_point"]
