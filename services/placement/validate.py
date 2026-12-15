"""python -m placement.validate: every check with a known answer, one line each, PASS or FAIL. Owner: aryan.

--synthetic: the camera's geometry against exact answers and against OpenCV's own projection, the court and rules
against bounce, mapclick and measure (agreement.py, a child process), the 11 Dec reality check, and the search (its
top placements pass when judged again one by one, and keep passing with the aim 1 deg off). --real: placement reads
no recording; it runs the 11 Dec check, whose inputs were observed on a real frame, as REPORT lines. Exit 1 when any
check FAILs. --json PATH writes the table, labelled.
"""

from __future__ import annotations

import argparse
import math
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from placement import agreement, court, io, reality, search
from placement.camera import aim, camera, focal_from_hfov, vfov_deg
from placement.evaluate import Placement, evaluate


def _row(cid: str, what: str, value: Any, bar: str, ok: bool | None, label: str = "MOCK") -> dict[str, Any]:
    return {"id": cid, "what": what, "value": value, "bar": bar,
            "result": "REPORT" if ok is None else "PASS" if ok else "FAIL", "label": label}


def geometry() -> list[dict[str, Any]]:
    import cv2

    rows = []
    cam = camera(np.array([3.0, 1.5, 12.0]), 10.0, -12.0, 69.0)
    on_axis = cam.C + 5.0 * cam.R[2]
    e = float(np.max(np.abs(cam.project(on_axis)[0] - [cam.cx, cam.cy])))
    rows.append(_row("G1", "a point on the lens's axis lands on the frame's centre (px)", round(e, 9), "< 1e-9",
                     e < 1e-9))
    hf = math.radians(69.0) / 2
    vf = math.radians(vfov_deg(1920, 1080, 69.0)) / 2
    edges = [(np.sin(-hf), 0, np.cos(hf), 0, -0.5), (np.sin(hf), 0, np.cos(hf), 0, 1919.5),
             (0, np.sin(-vf), np.cos(vf), 1, -0.5), (0, np.sin(vf), np.cos(vf), 1, 1079.5)]
    err = 0.0
    for dx, dy, dz, axis, want in edges:
        X = cam.C + 4.0 * (dx * cam.R[0] + dy * cam.R[1] + dz * cam.R[2])
        err = max(err, abs(float(cam.project(X)[0][axis]) - want))
    rows.append(_row("G2", "rays at the field of view's edges land on the frame's outer pixel edges (px)",
                     round(err, 9), "< 1e-6", err < 1e-6))
    rng = np.random.default_rng(0)
    worst = 0.0
    for _ in range(20):
        c = camera(rng.uniform([0.3, 0.5, 8.0], [6.1, 2.2, 14.0]), float(rng.uniform(-40, 40)),
                   float(rng.uniform(-35, 10)), float(rng.uniform(55, 110)))
        X = rng.uniform([0, 0, 0], [court.W, 4.6, court.L], size=(30, 3))
        ok = c.depth(X) > 0.2
        rvec, _ = cv2.Rodrigues(c.R)
        K = np.array([[c.f, 0, c.cx], [0, c.f, c.cy], [0, 0, 1.0]])
        uv, _ = cv2.projectPoints(X[ok], rvec, -c.R @ c.C, K, None)
        worst = max(worst, float(np.max(np.abs(uv.reshape(-1, 2) - c.project(X[ok])))))
    rows.append(_row("G3", "projection equals OpenCV's projectPoints on 20 random cameras (px)", round(worst, 7),
                     "< 1e-6", worst < 1e-6))
    Rm = aim(23.0, -17.0)
    orth = float(np.max(np.abs(Rm @ Rm.T - np.eye(3))))
    fwd = aim(0.0, 0.0)[2]
    rows.append(_row("G4", "aim() is a rotation, and yaw 0 pitch 0 faces the front wall", round(orth, 12),
                     "< 1e-12 and forward = (0, 0, -1)", orth < 1e-12 and np.allclose(fwd, [0, 0, -1])))
    h, zc = 1.6, 9.0
    lvl = camera(np.array([3.2, h, zc]), 0.0, 0.0, 69.0)
    want = zc - h / math.tan(math.atan(539.5 / lvl.f))
    got = lvl.floor_seen_to_z() or float("nan")
    rows.append(_row("G5", "a level phone sees the floor to z = z_lens - h / tan(half vertical fov) (m)",
                     round(abs(got - want), 9), "< 1e-9", abs(got - want) < 1e-9))
    return rows


def agree(tops: list[Placement], dec11: Placement) -> list[dict[str, Any]]:
    res = agreement.compare(extra=tops + [dec11])
    rows = [_row("M1", "court points, lines and minimums equal bounce.court, bounce.floor and mapclick's",
                 res["constants_equal"], "equal", res["constants_equal"]),
            _row("M2", "front wall marks equal measure.pilot.KNOWN_WALL_POINTS", res["measure_wall_points_equal"],
                 "equal", res["measure_wall_points_equal"]),
            _row("M3", f"rules.py agrees with mapclick and measure on {res['n_subsets']} sets of marks",
                 len(res["rule_disagreements"]), "0 disagreements", not res["rule_disagreements"]),
            _row("M4", "projection and aim equal bounce.camera's (px or matrix entry)", res["projection_max_error"],
                 "< 1e-9", res["projection_max_error"] < 1e-9)]
    fits = res["fits"]
    good = fits[:-1]
    ok_top = all(f["bounce_label"] == "clicked floor map" and f["measure_wall_ok"] for f in good)
    lens_err = max((f["bounce_lens_error_m"] or 0.0) for f in good) if good else float("nan")
    rows.append(_row("M5", "bounce's own fit and measure's wall map accept the top placements' in-frame marks; "
                           "bounce's lens position error (m)", round(lens_err, 4), "accepted, < 0.01 m",
                     ok_top and lens_err < 0.01))
    last = fits[-1]
    rows.append(_row("M6", "bounce and measure refuse the 11 Dec fit's in-frame marks, as placement says",
                     f"bounce: {last['bounce_label'] or 'refused'}; measure wall: {last['measure_wall_ok']}",
                     "both refuse", last["bounce_label"] != "clicked floor map" and not last["measure_wall_ok"]))
    return rows


def dec11_rows(as_report: bool = False) -> tuple[list[dict[str, Any]], Placement]:
    out = reality.check()
    rows = []
    for f in out["fits"]:
        for c in f["checks"]:
            rows.append(_row(f"R-{f['hfov_deg']:.0f}-{c['id']}", f"{c['what']}; observed {c['observed']}",
                             c["model"], c["bar"], None if as_report else c["ok"], "PREDICTED"))
        rows.append(_row(f"R-{f['hfov_deg']:.0f}-fit", f"the fitted 1x placement at {f['hfov_deg']} deg "
                         "(from forehand wall, from front wall, height, yaw, pitch)",
                         [f["from_forehand_wall_m"], f["from_front_wall_m"], f["height_m"], f["yaw_deg"],
                          f["pitch_deg"]], "rms within 1 sd", None if as_report else f["rms_sd"] <= 1.0, "PREDICTED"))
        v = f["planner_verdict"]
        rows.append(_row(f"R-{f['hfov_deg']:.0f}-plan", "the planner on that placement: wall map, floor map, zone",
                         f"{v['wall_solvable']}, {v['floor_solvable']}, {v['zone_in_view']}",
                         "fails (as 11 Dec did)", None if as_report else not v["passes_all"], "PREDICTED"))
    p = out["fits"][0]["report"]["placement"]
    return rows, Placement("1x", p["hfov_deg"], p["x"], p["z"], p["height_m"], p["yaw_deg"], p["pitch_deg"])


def search_rows(grid: search.Grid) -> tuple[list[dict[str, Any]], list[Placement]]:
    plan = search.plan(grid)
    tops = [Placement(r["placement"]["lens"], r["placement"]["hfov_deg"], r["placement"]["x"], r["placement"]["z"],
                      r["placement"]["height_m"], r["placement"]["yaw_deg"], r["placement"]["pitch_deg"])
            for r in plan["top"]]
    again = [evaluate(p)["passes_all"] for p in tops]
    rows = [_row("S1", "the search finds placements that pass every requirement", plan["n_passing"], ">= 1",
                 plan["n_passing"] >= 1, "PREDICTED"),
            _row("S2", "each top placement passes when judged again on its own", f"{sum(again)} of {len(again)}",
                 "all", bool(again) and all(again), "PREDICTED")]
    wobble = []
    for p in tops:
        for dy, dp in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            wobble.append(evaluate(replace(p, yaw_deg=p.yaw_deg + dy, pitch_deg=p.pitch_deg + dp))["passes_all"])
    rows.append(_row("S3", "top placements still pass with the yaw or pitch 1 deg off", f"{sum(wobble)} of "
                     f"{len(wobble)}", "report", None, "PREDICTED"))
    for k, d in plan["by_lens"].items():
        rows.append(_row(f"S-{k}", f"{k}: spots passing, best ball px at the wall", f"{d['passing']} of "
                         f"{d['spots']}, {d['best_ball_px']} px", "report", None, "PREDICTED"))
    return rows, tops


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m placement.validate", description=__doc__.split("\n\n")[0])
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--synthetic", action="store_true")
    mode.add_argument("--real", action="store_true")
    ap.add_argument("--quick", action="store_true", help="the search on a coarse grid")
    ap.add_argument("--json", type=Path, default=None)
    a = ap.parse_args(argv)
    if a.real:
        rows, _ = dec11_rows(as_report=True)
    else:
        rows = geometry()
        r_rows, dec11 = dec11_rows()
        s_rows, tops = search_rows(search.small_grid() if a.quick else search.Grid())
        rows += agree(tops, dec11) + r_rows + s_rows
    for r in rows:
        print(f"{r['id']:<10} {r['result']:<6} {r['what']}: {r['value']} (bar: {r['bar']}) [{r['label']}]")
    fails = [r["id"] for r in rows if r["result"] == "FAIL"]
    print(f"{len(rows)} checks: {sum(r['result'] == 'PASS' for r in rows)} PASS, {len(fails)} FAIL, "
          f"{sum(r['result'] == 'REPORT' for r in rows)} REPORT")
    if a.json is not None:
        io.write_json(a.json, {"tool": io.TOOL, "report_only": True, "mode": "real" if a.real else "synthetic",
                               "rows": rows, "fails": fails})
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
