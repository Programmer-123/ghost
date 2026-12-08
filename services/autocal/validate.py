"""Every pass bar of autocal, measured and printed one line a check. Owner: aryan.

    python -m autocal.validate --synthetic [--seed-set K] [--json [PATH]]   rendered court views (MOCK)
    python -m autocal.validate --real SESSION_FOLDER [--json [PATH]]        a tape-measured session (read only)

A line reads: the check's id, PASS, FAIL, REPORT, NOT RUN or UNDECIDED, its label, what it checks, the value
measured, and the bar. REPORT has no bar. A PASS within 10% of its bar says MARGINAL.

Exit codes. --synthetic: 1 when any check FAILs, else 0. --real: 1 when a check FAILs; else 3 when nothing or too
little was compared (no session folder, no frames, no tape reference, fewer spots than the pre-registered
minimum), because nothing was decided; else 0. --real never exits 0 after comparing nothing. 2: a bad path.

Every simulated frame is turned grey before it is solved, because the real path reads frames through
measure/wall_point.py, which gives grey frames. The bars are the spec's (frontier-specs/12-autocal.md), read
strictly: a view the solver calls "not found" counts as an infinite error in A1 to A3's medians, so refusing cannot
help them. Seed set 0 is the pre-registered run; --seed-set 1 and up draw fresh phone spots, looks and noise from
the same registered world (autocal/synth.py).
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from autocal import court as ct
from autocal import io as aio
from autocal import place as pl
from autocal import solve as sv
from autocal import synth
from autocal.errors import AutocalError, UnsafePathError
from autocal.labels import MEASURED, MOCK, PREDICTED, fit_width, stamp

PASS, FAIL, REPORT, NOT_RUN, UNDECIDED = "PASS", "FAIL", "REPORT", "NOT RUN", "UNDECIDED"
BASE_SEED = 20261208  # seed set 0, fixed before any check was run
A1_SPOTS = 50
A5_TRIALS = 200
NO_SIDECAR_SPOTS = 15
REAL_MIN_SPOTS = 2  # the court test decides only with both pilot spots (A and B) compared
REAL_MIN_WALL_POINTS = 4
REAL_WALL_BAR_PX = 5.0  # pre-registered: median wall-point difference from the hand clicks
SERVICES = Path(__file__).resolve().parents[1]
MISMATCH = ("the renderer and the solver share the pinhole + k1 camera, but the frames carry what the solver is not "
            "told: lens k2 U(-0.005, 0.005) (no k2 term in the solver), a real focal length 2% sd off the sidecar's, "
            "the principal point 8 px sd off centre, paint U(-1.5, 1.5) cm off plan (solver assumes N(0, 1 cm)), "
            "worn lines, a blurred player, shake, blur, noise and JPEG")


@dataclass(frozen=True)
class Check:
    """One line of the table."""

    id: str
    what: str
    value: str
    bar: str
    status: str
    label: str = MOCK
    numbers: dict[str, Any] = field(default_factory=dict)
    lines: tuple[str, ...] = ()
    marginal: bool = False

    def line(self) -> list[str]:
        bar = f"   bar: {self.bar}" if self.bar else ""
        mark = "   MARGINAL: within 10% of the bar" if self.marginal and self.status == PASS else ""
        return fit_width([f"{self.id:<4} {self.status:<9} [{self.label}] {self.what}: {self.value}{bar}{mark}"],
                         indent=12)


def _verdict(ok: bool) -> str:
    return PASS if ok else FAIL


def _near_max(value: float, bar: float) -> bool:
    return 0.9 * bar < value <= bar


# ---- one simulated view ----------------------------------------------------------------------------------

def run_view(tr: synth.Trial, use_sidecar: bool = True) -> dict[str, Any]:
    """Solve one simulated view and compare with its truth. MOCK."""
    import cv2

    t0 = time.perf_counter()
    grey = cv2.cvtColor(tr.image, cv2.COLOR_BGR2GRAY)  # as the real path reads frames (measure/wall_point.py)
    sol = pl.place([grey], tr.told_fov_deg if use_sidecar else None)
    out: dict[str, Any] = {"found": sol.found, "why": sol.why, "kind": tr.kind, "lines_in_view": tr.lines_in_view,
                           "true_xyz": tr.cam.C.tolist(), "seconds": time.perf_counter() - t0}
    if sol.found and sol.cam is not None:
        e = sol.cam.C - tr.cam.C
        names = list(ct.FOUR_WALL_POINTS)
        px = np.array([sol.wall_px[n]["px"] for n in names])
        sd = np.array([sol.wall_px[n]["sd_px"] for n in names])
        werr = px - tr.wall_px
        out.update(xyz=sol.cam.C.tolist(), err=e.tolist(), sd=sol.position_sd_m.tolist(),
                   err_m=float(np.linalg.norm(e)), wall_err_px=np.linalg.norm(werr, axis=1)[tr.wall_in_frame].tolist(),
                   wall_z=(werr / sd)[tr.wall_in_frame].ravel().tolist(),
                   mirror=bool(abs(sol.cam.C[0] - (ct.W - tr.cam.C[0])) < 0.5 and abs(e[0]) >= 0.5))
    else:
        out.update(wall_err_px=[float("inf")] * int(tr.wall_in_frame.sum()))
    return out


def normal_runs(seed: int, n: int, say: Any = None, use_sidecar: bool = True) -> list[dict[str, Any]]:
    runs = []
    for i in range(n):
        runs.append(run_view(synth.normal_trial(seed + i), use_sidecar))
        if say:
            say(f"normal view {i + 1}/{n}")
    return runs


def hard_runs(seed: int, n: int, say: Any = None) -> list[dict[str, Any]]:
    runs = []
    for i in range(n):
        runs.append(run_view(synth.hard_trial(seed + i, i % len(synth.HARD_KINDS))))
        if say:
            say(f"hard view {i + 1}/{n}")
    return runs


# ---- the checks ------------------------------------------------------------------------------------------

def _errors_cm(runs: list[dict[str, Any]], comp: int | None) -> np.ndarray:
    out = []
    for r in runs:
        if not r["found"]:
            out.append(np.inf)
        elif comp is None:
            out.append(100 * r["err_m"])
        else:
            out.append(100 * abs(r["err"][comp]))
    return np.array(out)


def _found_line(runs: list[dict[str, Any]]) -> str:
    nf = sum(r["found"] for r in runs)
    return f"found in {nf} of {len(runs)} views; a 'not found' counts as an infinite error"


def check_a1(runs: list[dict[str, Any]]) -> Check:
    e = _errors_cm(runs, None)
    med = float(np.median(e))
    fin = e[np.isfinite(e)]
    extra = (f"over the found views: p90 {np.percentile(fin, 90):.1f} cm, worst {fin.max():.1f} cm"
             if len(fin) else "no view found")
    return Check("A1", f"phone position error, median over {len(runs)} random phone spots behind or beside the court",
                 f"{med:.1f} cm", "<= 10 cm (median)", _verdict(med <= 10.0),
                 numbers={"median_cm": med, "errors_cm": e.tolist()},
                 lines=(_found_line(runs), extra, "not by construction: " + MISMATCH), marginal=_near_max(med, 10.0))


def check_a2(runs: list[dict[str, Any]]) -> Check:
    e = _errors_cm(runs, 1)
    med = float(np.median(e))
    return Check("A2", "phone height error, median over the same spots", f"{med:.1f} cm", "<= 5 cm (median)",
                 _verdict(med <= 5.0), numbers={"median_cm": med, "errors_cm": e.tolist()},
                 lines=(_found_line(runs),), marginal=_near_max(med, 5.0))


def check_a3(runs: list[dict[str, Any]]) -> Check:
    e = np.array([v for r in runs for v in r["wall_err_px"]])
    med = float(np.median(e)) if len(e) else float("inf")
    fin = e[np.isfinite(e)]
    return Check("A3", "the four wall points (wall_px) at 1920 x 1080, median pixel error over the points in frame",
                 f"{med:.2f} px over {len(e)} points", "<= 3 px (median)", _verdict(med <= 3.0),
                 numbers={"median_px": med, "n_points": int(len(e))},
                 lines=(f"points of 'not found' views count as infinite; over the found: p90 "
                        f"{np.percentile(fin, 90):.2f} px, worst {fin.max():.2f} px" if len(fin) else "none found",),
                 marginal=_near_max(med, 3.0))


def check_a4(runs: list[dict[str, Any]]) -> Check:
    z = np.array([np.array(r["err"]) / np.array(r["sd"]) for r in runs if r["found"]])
    if len(z) < 10:
        return Check("A4", "the stated position uncertainty is honest", f"only {len(z)} views found",
                     "sd of z 0.7..1.4",
                     FAIL, lines=("too few found views to judge the uncertainty",))
    sd = float(np.std(z))
    per = np.std(z, axis=0)
    wz = np.array([v for r in runs if r["found"] for v in r["wall_z"]])
    ok = 0.7 <= sd <= 1.4
    marg = ok and (sd < 0.77 or sd > 1.26)
    return Check("A4", "the stated position uncertainty is honest: sd of the z-scores (error / stated sd) of x, "
                 "height and distance from the front wall, pooled over the found views",
                 f"{sd:.2f} ({len(z)} views, {z.size} z-scores)", "0.7 <= sd <= 1.4", _verdict(ok),
                 numbers={"sd": sd, "per_component": per.tolist(),
                          "wall_px_z_sd": float(np.std(wz)) if len(wz) else None},
                 lines=(f"per component: across {per[0]:.2f}, height {per[1]:.2f}, from the front wall {per[2]:.2f}; "
                        f"largest |z| {np.abs(z).max():.1f}",
                        f"the stated sd includes a scale of {sv.DEFAULT.uncertainty_scale:.1f} set on 40 development "
                        f"views (seeds 992000..992039) before this run; without it the sd of z would be "
                        f"{sv.DEFAULT.uncertainty_scale * sd:.2f}",
                        f"REPORT (no bar): the wall points' z-scores have sd {np.std(wz):.2f} over {len(wz)} "
                        "coordinates" if len(wz) else "no wall points"),
                 marginal=marg)


def check_a5(runs: list[dict[str, Any]]) -> Check:
    wrong = [r for r in runs if r["found"] and r["err_m"] > 0.5]
    rows = []
    for k in synth.HARD_KINDS:
        rk = [r for r in runs if r["kind"] == k]
        fk = [r for r in rk if r["found"]]
        bad = [r for r in fk if r["err_m"] > 0.5]
        mir = [r for r in bad if r.get("mirror")]
        liv = int(np.median([r["lines_in_view"] for r in rk])) if rk else 0
        rows.append(f"{k}: {len(rk)} views, median {liv} court lines in view; found {len(fk)} ({len(fk) - len(bad)} "
                    f"within 50 cm, {len(bad)} worse, {len(mir)} of them the left/right twin)")
    worst = max((r["err_m"] for r in runs if r["found"]), default=0.0)
    return Check("A5", f"says 'not found' rather than a wrong answer on {len(runs)} hard views: answers worse than "
                 "50 cm reported as found", f"{len(wrong)} of {len(runs)}", "0", _verdict(len(wrong) == 0),
                 numbers={"wrong": len(wrong), "trials": len(runs), "found": sum(r["found"] for r in runs),
                          "worst_found_error_m": worst},
                 lines=tuple(rows) + (f"worst error among the found hard views: {100 * worst:.1f} cm",
                                      "kinds 3 and 4 aim mostly outside the search's range (yaw -48..48, pitch "
                                      "-36..12 deg), so many refusals there come from that range, not from the found "
                                      "rule; kinds 1, 2, 5 and 6 are the real test"))


def check_a6(timeout_s: float = 300.0) -> Check:
    """Run the package's tests on one thread and time them."""
    env = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
           "PYTHONDONTWRITEBYTECODE": "1"}
    t0 = time.perf_counter()
    try:
        out = subprocess.run([sys.executable, "-m", "pytest", "autocal/tests", "-q", "-p", "no:cacheprovider"],
                             cwd=SERVICES, env=env, capture_output=True, text=True, timeout=timeout_s)
    except subprocess.TimeoutExpired:
        return Check("A6", "the package's tests on one thread", f"over {timeout_s:.0f} s", "<= 25 s", FAIL)
    secs = time.perf_counter() - t0
    tail = (out.stdout.strip().splitlines() or ["no output"])[-1]
    passed = out.returncode == 0
    m = re.search(r"(\d+) passed", tail)
    return Check("A6", "the package's tests run on one thread (wall time of the pytest process)",
                 f"{secs:.1f} s, {m.group(1) if m else '?'} passed", "<= 25 s and all pass",
                 _verdict(passed and secs <= 25.0), label=MOCK, numbers={"seconds": secs, "tail": tail},
                 lines=(f"pytest: {tail}",), marginal=passed and _near_max(secs, 25.0))


def report_no_sidecar(runs: list[dict[str, Any]]) -> Check:
    e = _errors_cm(runs, None)
    return Check("A1n", "REPORT: phone position error with no sidecar (nominal field of view, 15% prior)",
                 f"median {np.median(e):.1f} cm over {len(runs)} spots", "", REPORT,
                 numbers={"median_cm": float(np.median(e)), "errors_cm": e.tolist()}, lines=(_found_line(runs),))


def report_time(runs: list[dict[str, Any]]) -> Check:
    s = np.array([r["seconds"] for r in runs])
    return Check("T", "REPORT: seconds per solve on one thread (line finder and solve, one 1920 x 1080 frame)",
                 f"median {np.median(s):.1f} s, worst {s.max():.1f} s", "", REPORT, numbers={"seconds": s.tolist()})


@dataclass(frozen=True)
class Sizes:
    spots: int = A1_SPOTS
    hard: int = A5_TRIALS
    no_sidecar: int = NO_SIDECAR_SPOTS
    seed: int = BASE_SEED
    tests: bool = True


def seed_set(k: int, sizes: Sizes = Sizes()) -> Sizes:
    if k < 0:
        raise ValueError("--seed-set must be 0 or more")
    return Sizes(sizes.spots, sizes.hard, sizes.no_sidecar, BASE_SEED + 1009 * k, sizes.tests)


def synthetic_checks(sizes: Sizes = Sizes(), say: Any = None, progress: Any = None) -> list[Check]:
    say = say or (lambda _c: None)
    checks: list[Check] = []

    def add(*new: Check) -> None:
        for c in new:
            checks.append(c)
            say(c)

    normal = normal_runs(sizes.seed, sizes.spots, progress)
    add(check_a1(normal), check_a2(normal), check_a3(normal), check_a4(normal))
    hard = hard_runs(sizes.seed + 500, sizes.hard, progress)
    add(check_a5(hard))
    if sizes.tests:
        add(check_a6())
    if sizes.no_sidecar:
        add(report_no_sidecar(normal_runs(sizes.seed + 900, sizes.no_sidecar, progress, use_sidecar=False)))
    add(report_time(normal + hard))
    return checks


# ---- --real ----------------------------------------------------------------------------------------------

def _spot_refs(sess: dict[str, Any]) -> dict[str, np.ndarray]:
    """Tape-measured lens positions by spot: A from session.yaml phone, B from pilot.spot_b (court xyz)."""
    geo, raw = sess["geometry"], sess["raw"]
    refs = {str((raw.get("phone") or {}).get("spot") or "A").upper(): np.asarray(geo.phone, float)}
    sb = (raw.get("pilot") or {}).get("spot_b") if isinstance(raw.get("pilot"), dict) else None
    if isinstance(sb, dict):
        try:
            refs["B"] = ct.from_phone_block(sb, geo.hand)
        except (KeyError, TypeError, ValueError):
            pass
    return refs


def _clip_for(sess: dict[str, Any], spot: str) -> Path | None:
    from measure.pilot import spot_of

    raw = sess["raw"]
    recs = (raw.get("pilot") or {}).get("recordings") if isinstance(raw.get("pilot"), dict) else None
    if not isinstance(recs, dict):  # no pilot list: the session's own clips were all filmed from its phone spot
        own = str((raw.get("phone") or {}).get("spot") or "A").upper()
        d = sess["phone_dir"]
        clips = sorted(p for p in d.iterdir() if p.suffix in aio.VIDEO_SUFFIXES) if d.is_dir() else []
        return clips[0] if spot == own and clips else None
    for n, name in sorted(recs.items(), key=lambda kv: int(kv[0])):
        if spot_of(int(n), raw) == spot:
            clip = aio.find_clip(sess["phone_dir"], str(name))
            if clip is not None:
                return clip
    return None


def real_checks(folder: str | None, say: Any = None, solver: Any = None) -> tuple[list[Check], int]:
    """(checks, exit code) against a tape-measured session. Read only."""
    say = say or (lambda _c: None)
    solver = solver or (lambda frames, fov: pl.place(frames, fov))
    command = f"python -m autocal.validate --real {folder or '../data/raw/sessions/<name>'}"

    def not_run(why: str, m: int = 0, w: int = 0) -> tuple[list[Check], int]:
        checks = [Check("R1", "phone position against the tape (session.yaml)", f"NOT RUN: 0 of {m} spots compared",
                        f"each spot within 2 x sqrt(tape_unc^2 + sd^2), at least {REAL_MIN_SPOTS} spots", NOT_RUN,
                        PREDICTED, lines=(why, "nothing was compared, so nothing passed", f"run: {command}")),
                  Check("R2", "wall points against the hand clicks (pilot_eye.yaml wall_px)",
                        f"NOT RUN: 0 of {w} clicked points compared",
                        f"median <= {REAL_WALL_BAR_PX:.0f} px, at least {REAL_MIN_WALL_POINTS} points", NOT_RUN,
                        PREDICTED, lines=(why,))]
        for c in checks:
            say(c)
        return checks, 3

    if not folder:
        return not_run("no session folder was given: there is no court session in this container yet")
    try:
        sess = aio.read_session(folder)
    except UnsafePathError:
        raise
    except (AutocalError, OSError, ValueError) as exc:
        return not_run(f"the session could not be read: {exc}")
    label = MOCK if sess["raw"].get("mock") else PREDICTED
    refs = _spot_refs(sess)
    eye = sess["eye"].get("wall_px") if isinstance(sess["eye"].get("wall_px"), dict) else {}
    eye = {str(k).upper(): v for k, v in eye.items()}
    m = len(refs)
    n_clicks = sum(sum(1 for k in (eye.get(s) or {}) if k in ct.WALL_XYZ) for s in refs)
    compared, why_not, wall_d = [], [], []
    tape_unc = float(sess["geometry"].tape_unc_m)
    for spot, ref in refs.items():
        clip = _clip_for(sess, spot)
        if clip is None:
            why_not.append(f"spot {spot}: no clip of a recording from this spot in {sess['phone_dir']}")
            continue
        try:
            fov, _src = aio.sidecar_fov(clip)
            sol = solver(aio.read_frames(clip), fov)
        except AutocalError as exc:
            why_not.append(f"spot {spot}: {exc}")
            continue
        if not sol.found:
            why_not.append(f"spot {spot}: {sol.why}")
            continue
        d = sol.cam.C - ref
        sd = sol.position_sd_m
        lim = 2.0 * float(np.sqrt(tape_unc ** 2 + float(np.sum(sd ** 2))))
        compared.append({"spot": spot, "clip": clip.name, "diff_cm": (100 * d).tolist(),
                         "diff_3d_cm": float(100 * np.linalg.norm(d)), "limit_cm": 100 * lim,
                         "ok": bool(np.linalg.norm(d) <= lim)})
        clicks = eye.get(spot) or {}
        names = tuple(k for k in clicks if k in ct.WALL_XYZ and isinstance(clicks[k], (list, tuple)))
        for nm in names:
            p = (np.array(sol.wall_px[nm]["px"]) if nm in sol.wall_px
                 else sol.cam.project(ct.wall_points((nm,)))[0])
            wall_d.append({"spot": spot, "point": nm, "diff_px": float(np.linalg.norm(p - np.array(clicks[nm])))})
    n = len(compared)
    if n == 0:
        return not_run("; ".join(why_not) or "no spot could be compared", m, n_clicks)
    lines = [f"spot {c['spot']} ({c['clip']}): {label} minus the {MEASURED} tape: across {c['diff_cm'][0]:+.1f}, "
             f"height {c['diff_cm'][1]:+.1f}, from the front wall {c['diff_cm'][2]:+.1f} cm; "
             f"3D {c['diff_3d_cm']:.1f} cm "
             f"(limit {c['limit_cm']:.1f} cm)" for c in compared] + why_not
    if n < REAL_MIN_SPOTS:
        r1 = Check("R1", "phone position against the tape (session.yaml)", f"UNDECIDED: {n} of {m} spots compared",
                   f"at least {REAL_MIN_SPOTS} spots", UNDECIDED, label, {"compared": compared}, tuple(lines))
    else:
        ok = all(c["ok"] for c in compared)
        r1 = Check("R1", "phone position against the tape (session.yaml)", f"{n} of {m} spots within their limit"
                   if ok else f"{sum(c['ok'] for c in compared)} of {n} spots within their limit",
                   "each spot within 2 x sqrt(tape_unc^2 + sd^2)", _verdict(ok), label, {"compared": compared},
                   tuple(lines))
    k = len(wall_d)
    if k == 0:
        r2 = Check("R2", "wall points against the hand clicks (pilot_eye.yaml wall_px)",
                   f"NOT RUN: 0 of {n_clicks} clicked points compared", f"median <= {REAL_WALL_BAR_PX:.0f} px",
                   NOT_RUN, label, lines=("no hand-clicked wall points for a compared spot",))
    else:
        med = float(np.median([w["diff_px"] for w in wall_d]))
        wl = tuple(f"spot {w['spot']} {w['point']}: {w['diff_px']:.1f} px from the {MEASURED} hand click"
                   for w in wall_d)
        if k < REAL_MIN_WALL_POINTS:
            r2 = Check("R2", "wall points against the hand clicks (pilot_eye.yaml wall_px)",
                       f"UNDECIDED: {k} of {n_clicks} clicked points compared", f"at least {REAL_MIN_WALL_POINTS}",
                       UNDECIDED, label, {"points": wall_d}, wl)
        else:
            r2 = Check("R2", "wall points against the hand clicks (pilot_eye.yaml wall_px)",
                       f"median {med:.1f} px over {k} of {n_clicks} points", f"median <= {REAL_WALL_BAR_PX:.0f} px",
                       _verdict(med <= REAL_WALL_BAR_PX), label, {"points": wall_d}, wl)
    checks = [r1, r2]
    for c in checks:
        say(c)
    return checks, exit_code(checks, real=True)


def exit_code(checks: list[Check], real: bool) -> int:
    if any(c.status == FAIL for c in checks):
        return 1
    if real and any(c.status in (NOT_RUN, UNDECIDED) for c in checks):
        return 3
    return 0


def summary(checks: list[Check]) -> str:
    count = {k: sum(c.status == k for c in checks) for k in (PASS, FAIL, REPORT, NOT_RUN, UNDECIDED)}
    words = ", ".join(f"{n} {k}" for k, n in count.items() if n or k in (PASS, FAIL))
    failed = [c.id for c in checks if c.status == FAIL]
    marginal = [c.id for c in checks if c.marginal and c.status == PASS]
    return words + (f"; FAILED: {', '.join(failed)}" if failed else "") + (
        f"; MARGINAL: {', '.join(marginal)}" if marginal else "")


def as_report(checks: list[Check], mode: str, seconds: float, code: int, seed_set_k: int | None) -> dict[str, Any]:
    label = MOCK if mode == "synthetic" else PREDICTED
    return stamp({"what": f"autocal pass bars ({mode})", "mode": mode, "seconds": round(seconds, 1), "exit_code": code,
                  "seed_set": seed_set_k, "summary": summary(checks),
                  "checks": [{"id": c.id, "what": c.what, "value": c.value, "bar": c.bar, "status": c.status,
                              "label": c.label, "marginal": c.marginal, "numbers": c.numbers, "lines": list(c.lines)}
                             for c in checks]}, label)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m autocal.validate",
                                     description="Measure every pass bar of autocal. Report only.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--synthetic", action="store_true", help="rendered court views with a known answer (MOCK)")
    mode.add_argument("--real", nargs="?", const="", metavar="SESSION_FOLDER",
                      help="compare with a tape-measured session folder (read only)")
    parser.add_argument("--seed-set", type=int, default=0, help="--synthetic: 0 pre-registered; 1 and up fresh seeds")
    parser.add_argument("--json", nargs="?", const="", default=None, metavar="PATH",
                        help=f"also write the table as JSON (default folder {aio.DEFAULT_OUT_DIR})")
    parser.add_argument("--quick", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.seed_set < 0:
        parser.error("--seed-set must be 0 or more")
    start = time.perf_counter()

    def say(check: Check) -> None:
        for text in check.line():
            print(text, flush=True)
        for text in fit_width(["       " + extra for extra in check.lines]):
            print(text, flush=True)

    name = "synthetic" if args.synthetic else "real"
    if args.json is not None and args.json:
        try:
            aio.check_out(args.json)
        except UnsafePathError as exc:
            print(f"autocal.validate: {exc}", file=sys.stderr)
            return 2
    head = (f"every number is MOCK (rendered court views); seed set {args.seed_set}"
            + (" (pre-registered)" if args.seed_set == 0 else " (fresh seeds)") if args.synthetic
            else f"autocal's numbers are PREDICTED; the tape and the hand clicks are the {MEASURED} reference")
    for text in fit_width([f"autocal.validate --{name}: {head}; report only"]):
        print(text)
    print("id   status    [label] what: value   bar")
    if args.synthetic:
        sizes = seed_set(args.seed_set)
        if args.quick:
            sizes = Sizes(6, 12, 0, sizes.seed, False)
        checks = synthetic_checks(sizes, say=say)
        code = exit_code(checks, real=False)
    else:
        try:
            checks, code = real_checks(args.real or None, say=say)
        except UnsafePathError as exc:
            print(f"autocal.validate: {exc}", file=sys.stderr)
            return 2
    seconds = time.perf_counter() - start
    print(f"{summary(checks)} in {seconds:.0f} s; exit {code}")
    if args.json is not None:
        target = args.json or str(aio.DEFAULT_OUT_DIR / (f"validate_{name}" + (
            f"_seed{args.seed_set}" if args.synthetic else "") + ".json"))
        try:
            print(f"table written to {aio.write_json(target, as_report(checks, name, seconds, code,
                                                                         args.seed_set if args.synthetic else None))}")
        except AutocalError as exc:
            print(f"autocal.validate: {exc}", file=sys.stderr)
            return 2
    return code


if __name__ == "__main__":
    raise SystemExit(main())
