"""Checks placement's court and rules against bounce, mapclick and measure, in a child process. Owner: aryan.

placement copies bounce.court's points and mapclick's and bounce's minimum rules instead of importing them, so that
nothing new imports bounce or mapclick (their isolation tests). This module checks the copies against the real code
by running a short probe in a separate Python process (PROBE, plain text): bounce.court and bounce.floor,
mapclick.maps and mapclick.floormap, and measure.pilot are imported only there, never by placement itself. The
probe reads cases as JSON on stdin and prints its answers as JSON: the constants, each rule's verdict on sets of
marks, bounce's own camera fit (solve_clicks) and measure's wall map on a placement's in-frame marks, and bounce's
projection of given points.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

from placement import court, rules
from placement.camera import aim, focal_from_hfov
from placement.evaluate import Placement, evaluate

SERVICES = Path(__file__).resolve().parents[1]
TIMEOUT_S = 120

PROBE = "\n".join([
    "import json, sys",
    "import numpy as np",
    "from bounce import court as bc",
    "from bounce import floor as bf",
    "from bounce import camera as bcam",
    "from mapclick import maps as mm",
    "from mapclick import floormap as mf",
    "from measure import pilot as mp",
    "req = json.load(sys.stdin)",
    "out = {'points': {k: list(v) for k, v in bc.POINTS.items()},",
    "       'lines': {k: [list(a), list(b)] for k, (a, b) in bc.LINES.items()},",
    "       'consts': {'W': bc.W, 'L': bc.L, 'TIN_M': bc.TIN_M, 'SERVICE_M': bc.SERVICE_M, 'OUT_M': bc.OUT_M,",
    "                  'SHORT_Z': bc.SHORT_Z, 'BOX_BACK_Z': bc.BOX_BACK_Z, 'BOX_INNER_X': bc.BOX_INNER_X,",
    "                  'MIN_FLOOR_CLICKS': bf.MIN_FLOOR_CLICKS, 'MIN_CONSTRAINTS': mf.MIN_CONSTRAINTS,",
    "                  'BALL_R_M': bf.BALL_R_M},",
    "       'measure_wall': {k: list(v) for k, v in mp.KNOWN_WALL_POINTS.items()}}",
    "px = {k: list(v) for k, v in req['pixels'].items()}",
    "verdicts = []",
    "for names in req['subsets']:",
    "    pts = {n: px[n] for n in names}",
    "    try:",
    "        mp.wall_homography(pts)",
    "        measure_ok = True",
    "    except mp.PilotError:",
    "        measure_ok = False",
    "    verdicts.append([mm.wall_missing(pts) == '', measure_ok, mm.floor_missing(pts, {}) == ''])",
    "out['verdicts'] = verdicts",
    "fits = []",
    "for case in req['clicks']:",
    "    pts = {k: np.array(v, float) for k, v in case['points'].items()}",
    "    res = {}",
    "    try:",
    "        fm = bf.solve_clicks(pts, {}, case['width'], case['height'], fov_deg=case['hfov'],",
    "                             prov={'source': 'hand-clicked', 'clicked_by': 'aryan'})",
    "        res.update(label=fm.label, lens=[float(v) for v in fm.cam.C], f=float(fm.cam.f), rms=float(fm.rms_px))",
    "    except bf.FloorMapError as exc:",
    "        res['floor_error'] = str(exc)",
    "    wall = {k: list(v) for k, v in case['points'].items() if k in mp.KNOWN_WALL_POINTS}",
    "    try:",
    "        H, used = mp.wall_homography(wall)",
    "        res['wall_ok'] = True",
    "        errs = [mp.apply_h(H, [wall[n]])[0] - np.array(mp.KNOWN_WALL_POINTS[n]) for n in used]",
    "        res['wall_err_m'] = max(float(np.hypot(*e)) for e in errs)",
    "    except mp.PilotError as exc:",
    "        res['wall_ok'] = False",
    "        res['wall_error'] = str(exc)",
    "    fits.append(res)",
    "out['fits'] = fits",
    "conv = []",
    "for c in req['conventions']:",
    "    R = bcam.aim(c['yaw'], c['pitch'], 0.0)",
    "    cam = bcam.Camera(c['f'], (c['width'] - 1) / 2.0, (c['height'] - 1) / 2.0, R, np.array(c['C'], float),",
    "                      c['width'], c['height'])",
    "    conv.append({'R': R.tolist(), 'uv': np.nan_to_num(cam.project(np.array(c['X'], float)), nan=-1e9).tolist()})",
    "out['conventions'] = conv",
    "print(json.dumps(out))",
])


class ProbeError(ValueError):
    """The child process that runs bounce, mapclick and measure failed: its message is passed on."""


def run_probe(request: dict[str, Any]) -> dict[str, Any]:
    env = {**os.environ, "PYTHONPATH": str(SERVICES), "PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "1",
           "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    proc = subprocess.run([sys.executable, "-c", PROBE], input=json.dumps(request), capture_output=True, text=True,
                          cwd=str(SERVICES), env=env, timeout=TIMEOUT_S)
    if proc.returncode != 0:
        raise ProbeError(f"the agreement probe failed: {proc.stderr.strip()[-800:]}")
    return json.loads(proc.stdout)


def wide_view() -> Placement:
    """A placement that sees every front wall mark and most floor points, so any subset has real pixels."""
    return Placement("0.5x", 106.0, 3.2, court.L + 3.0, 2.2, 0.0, -14.0)


def clicks_of(pl: Placement) -> dict[str, Any]:
    """A placement's in-frame marks as clicks at their exact pixels (wall and floor)."""
    rep = evaluate(pl)
    pts = {n: m["px"] for g in ("wall", "floor") for n, m in rep[g]["marks"].items() if m["in_frame"]}
    return {"points": pts, "width": pl.width, "height": pl.height, "hfov": pl.hfov_deg, "rep": rep}


def subsets(seed: int = 0, n_random: int = 300) -> list[list[str]]:
    """Every subset of the six wall marks, plus seeded random subsets of all marks and the floor counts' edges."""
    wall = list(court.WALL_POINTS)
    out = [[w for k, w in enumerate(wall) if m >> k & 1] for m in range(64)]
    rng = np.random.default_rng(seed)
    names = list(court.POINTS)
    for _ in range(n_random):
        out.append([n for n in names if rng.random() < rng.uniform(0.1, 0.6)])
    floor = list(court.FLOOR_POINTS)
    for k in (3, 4, 5):
        out.append(floor[:k])
        out.append(floor[-k:] + ["tin_left", "service_left"])
    return out


def compare(seed: int = 0, n_random: int = 300, extra: list[Placement] | None = None) -> dict[str, Any]:
    """Run the probe and compare: constants, rule verdicts, bounce's fit and measure's wall map, projection."""
    wv = clicks_of(wide_view())
    pixels = {n: m["px"] for g in ("wall", "floor") for n, m in wv["rep"][g]["marks"].items() if m["px"] is not None}
    subs = [[n for n in s if n in pixels] for s in subsets(seed, n_random)]
    cases = [clicks_of(p) for p in (extra or [])]
    rng = np.random.default_rng(seed)
    conv_req, mine = [], []
    for _ in range(5):
        yaw, pitch = float(rng.uniform(-30, 30)), float(rng.uniform(-30, 10))
        C = [float(rng.uniform(0.5, 6.0)), float(rng.uniform(0.5, 2.2)), float(rng.uniform(8.0, 13.0))]
        X = (rng.uniform([0, 0, 0], [court.W, 4.6, court.L], size=(12, 3))).tolist()
        f = focal_from_hfov(1920, 1080, float(rng.uniform(55, 110)))
        conv_req.append({"yaw": yaw, "pitch": pitch, "C": C, "X": X, "f": f, "width": 1920, "height": 1080})
        R = aim(yaw, pitch)
        from placement.camera import Camera

        mine.append({"R": R, "uv": Camera(f, R, np.array(C), 1920, 1080).project(np.array(X))})
    req = {"pixels": pixels, "subsets": subs,
           "clicks": [{k: v for k, v in c.items() if k != "rep"} for c in cases], "conventions": conv_req}
    got = run_probe(req)
    pts_ok = set(got["points"]) == set(court.POINTS) and all(
        np.allclose(got["points"][k], court.POINTS[k], atol=1e-12) for k in court.POINTS)
    lines_ok = set(got["lines"]) == set(court.LINES) and all(
        np.allclose(got["lines"][k], court.LINES[k], atol=1e-12) for k in court.LINES)
    c = got["consts"]
    consts_ok = (abs(c["W"] - court.W) < 1e-12 and abs(c["L"] - court.L) < 1e-12 and abs(c["TIN_M"] - court.TIN_M)
                 < 1e-12 and abs(c["SERVICE_M"] - court.SERVICE_M) < 1e-12 and abs(c["OUT_M"] - court.OUT_M) < 1e-12
                 and abs(c["SHORT_Z"] - court.SHORT_Z) < 1e-12 and abs(c["BOX_BACK_Z"] - court.BOX_BACK_Z) < 1e-12
                 and abs(c["BOX_INNER_X"] - court.BOX_INNER_X) < 1e-12
                 and c["MIN_FLOOR_CLICKS"] == rules.MIN_FLOOR_POINTS and c["MIN_CONSTRAINTS"] == rules.MIN_CONSTRAINTS
                 and abs(c["BALL_R_M"] - court.BALL_D_M / 2) < 1e-12)
    measure_ok = set(got["measure_wall"]) == set(court.WALL_POINTS) and all(
        np.allclose(got["measure_wall"][k], court.WALL_POINTS[k][:2], atol=1e-12) for k in court.WALL_POINTS)
    disagree = []
    for names, (mc_wall, ms_wall, mc_floor) in zip(subs, got["verdicts"]):
        mine_w, mine_f = rules.wall_solvable(names), rules.floor_solvable(names)
        if not (mine_w == mc_wall == ms_wall and mine_f == mc_floor):
            disagree.append({"names": names, "placement": [mine_w, mine_f], "mapclick": [mc_wall, mc_floor],
                             "measure": ms_wall})
    pairs = list(zip(got["conventions"], mine))
    conv_err = max(max(float(np.max(np.abs(np.asarray(g["R"]) - m["R"]))) for g, m in pairs),
                   max(float(np.nanmax(np.abs(np.asarray(g["uv"]) - m["uv"]))) for g, m in pairs))
    fits = []
    for case, res in zip(cases, got["fits"]):
        rep = case["rep"]
        p = rep["placement"]
        lens = np.array([p["x"], p["height_m"], p["z"]])
        fits.append({"placement_says": {"wall": rep["wall"]["solvable"], "floor": rep["floor"]["solvable"]},
                     "bounce_label": res.get("label"), "bounce_error": res.get("floor_error"),
                     "measure_wall_ok": res["wall_ok"], "measure_wall_err_m": res.get("wall_err_m"),
                     "bounce_lens_error_m": None if "lens" not in res else round(float(np.linalg.norm(
                         np.array(res["lens"]) - lens)), 4),
                     "bounce_f_rel_error": None if "f" not in res else round(abs(res["f"] / focal_from_hfov(
                         p["width"], p["height"], p["hfov_deg"]) - 1.0), 5)})
    return {"constants_equal": bool(pts_ok and lines_ok and consts_ok), "measure_wall_points_equal": bool(measure_ok),
            "n_subsets": len(subs), "rule_disagreements": disagree, "projection_max_error": conv_err, "fits": fits}
