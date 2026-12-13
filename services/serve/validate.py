"""Every serve check with a known answer (MOCK), and the no-ground-truth checks on real clicks. Owner: aryan.

    python -m serve.validate --synthetic [--json PATH]
    python -m serve.validate --real --labels LOG [--json PATH]

One line per check: id, what it checks, the value, the bar, PASS, FAIL or REPORT (no bar). Exit 1 if any FAILs.
--synthetic runs in well under a minute on one thread. Bars are fixed here, before any session; a FAIL is reported,
never tuned away.
"""

from __future__ import annotations

import argparse
import math
import sys
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from serve import camera as cm
from serve import court as ct
from serve import homography as hg
from serve import io, marks
from serve import labels as lb
from serve import reports as rp
from serve import swing as sw
from serve import table as tb
from serve import watchjoin as wj
from serve.errors import NotEnoughDataError, ServeError


@dataclass
class Check:
    id: str
    what: str
    value: Any
    bar: str
    verdict: str
    label: str = lb.MOCK


def _v(ok: bool) -> str:
    return lb.PASS if ok else lb.FAIL


def exact_court(cam: cm.Camera) -> dict[str, list[float] | None]:
    uv = cam.project(np.array([[x, y, 0.0] for x, y in ct.POINTS.values()]))
    return {k: (p.tolist() if np.isfinite(p).all() and 0 <= p[0] < cam.width and 0 <= p[1] < cam.height else None)
            for k, p in zip(ct.POINTS, uv)}


def homography_checks() -> list[Check]:
    cam = cm.mock_camera()
    cal = hg.calibrate(exact_court(cam), (cam.width, cam.height))
    rng = np.random.default_rng(1)
    pts = np.column_stack([rng.uniform(-5.485, 5.485, 400), rng.uniform(0.0, ct.LENGTH_M, 400)])
    uv = cam.project(np.c_[pts, np.zeros(len(pts))])
    ok = (uv[:, 0] >= 0) & (uv[:, 0] < cam.width) & (uv[:, 1] >= 0) & (uv[:, 1] < cam.height)
    err = float(np.linalg.norm(cal.to_court(uv[ok]) - pts[ok], axis=1).max())
    c2 = cm.from_homography(cal.H, cam.width, cam.height)
    f_err = abs(c2.f - cam.f) / cam.f
    c_err = float(np.linalg.norm(c2.C - cam.C))
    pp = hg.per_pixel(cal)
    out = [Check("H1", "exact clicks: worst court error over 400 points in view", round(err, 6), "< 0.01 m",
                 _v(err < 0.01)),
           Check("H2", "camera from the homography: focal length error", round(f_err, 6), "< 1%", _v(f_err < 0.01)),
           Check("H3", "camera from the homography: lens position error (m)", round(c_err, 4), "< 0.05 m",
                 _v(c_err < 0.05)),
           Check("H4", "far deuce box, planned setup (4K, 2.8 m up, 5.5 m back): depth per pixel (m)",
                 round(pp["depth_m_per_px"], 4), "none (doc estimate 0.04 to 0.06)", lb.REPORT, lb.PREDICTED),
           Check("H5", "the same: side per pixel (m)", round(pp["side_m_per_px"], 4), "none", lb.REPORT,
                 lb.PREDICTED)]
    for label, (w, h, fps) in {"4K60": (3840, 2160, 60.0), "4K120": (3840, 2160, 120.0),
                               "1080p240": (1920, 1080, 240.0)}.items():
        c = cm.mock_camera(width=w, height=h)
        cl = hg.calibrate(exact_court(c), (w, h))
        mid = cl.to_pixels(np.array([[-2.0575, 15.085]]))[0]
        J = hg.jacobian(cl.H_inv, mid)
        click = (tb.BOUNCE_CLICK_SD_PX * (w / 3840.0)) ** 2 * (J @ J.T)  # the same angular click error
        frame = (tb.BOUNCE_SPEED_MPS / (fps * math.sqrt(12))) ** 2
        sd_depth = math.sqrt(click[1, 1] + frame)
        out.append(Check(f"H6-{label}", f"{label}: landing depth SD from click and frame timing (m)",
                         round(sd_depth, 3), "none", lb.REPORT, lb.PREDICTED))
    return out


SEEDS = tuple(range(8))  # W1 and the L1 checks run over these fixed MOCK seeds; W1's bar applies to the worst


def _labels_and_cal(s: Any) -> tuple[dict[str, Any], hg.Calibration]:
    from serve import mock

    lab = marks.replay(mock.log_records(s))
    lab["meta"] = marks.check_meta(lab["meta"])
    return lab, hg.calibrate(lab["court_points"], lab["meta"]["size"])


def _landings(T: dict[str, Any], truth: dict[str, dict[str, Any]]) -> dict[str, list[float]]:
    """Per clicked landing against the MOCK truth: the error (m), the depth error (court y, + = long), and the
    squared Mahalanobis distance under the table's landing_cov."""
    out: dict[str, list[float]] = {"err": [], "depth": [], "m2": []}
    for r in T["rows"]:
        if r["landing_x_m"] is None:
            continue
        e = np.array([r["landing_x_m"], r["landing_y_m"]]) - np.array(truth[r["serve_id"]]["landing_xy_m"])
        out["err"].append(float(np.linalg.norm(e)))
        out["depth"].append(float(e[1]))
        out["m2"].append(float(e @ np.linalg.solve(np.array(r["landing_cov"]), e)))
    return out


def session_checks(seed: int = 3, seeds: tuple[int, ...] = SEEDS) -> list[Check]:
    """W1 (worst over the seeds), the landing uncertainty L1 (pooled over the seeds, bounce clicks drawn from the
    table's own error model), the same for clicks on the nearest frame (REPORT), and W2 and the S checks on one
    whole session (seed)."""
    from serve import mock

    clock: list[float] = []
    model = {"err": [], "depth": [], "m2": []}
    near = {"err": [], "depth": [], "m2": []}
    T_full, truth_full = None, None
    for sd in seeds:
        s = mock.make(seed=sd, bounce_click="model")
        lab, cal = _labels_and_cal(s)
        contacts = [x["contact_frame"] / s.meta["fps"] for x in lab["serves"] if x["contact_frame"] is not None]
        join = wj.join_from_contacts(s.watch, contacts)
        mid = float(np.mean([x["t_contact_s"] for x in s.truth]))
        true_w = mock.WATCH_OFFSET_S + (1 + mock.WATCH_DRIFT_PPM * 1e-6) * mid
        clock.append(abs(float(join.fit.to_watch(mid)) - true_w) * 1000)
        truth = {x["serve_id"]: x for x in s.truth}
        if sd == seed:
            T_full, truth_full = tb.build(lab, cal, s.pose, join, mock=True), truth
            got = _landings(T_full, truth)
        else:
            got = _landings(tb.build(lab, cal, s.pose, None, mock=True), truth)
        for k in model:
            model[k] += got[k]
        sn = mock.make(seed=sd, bounce_click="nearest")
        lab_n, cal_n = _labels_and_cal(sn)
        got = _landings(tb.build(lab_n, cal_n, sn.pose, None, mock=True), {x["serve_id"]: x for x in sn.truth})
        for k in near:
            near[k] += got[k]
    if T_full is None or truth_full is None:
        raise ValueError(f"seed {seed} must be one of the seeds {seeds}")
    worst = max(clock)
    span = f"seeds {seeds[0]} to {seeds[-1]}"
    cover = float(np.mean(np.array(model["m2"]) <= rp.CHI2_95_2D))
    m2 = float(np.mean(model["m2"]))
    lo, hi = rp.MAHAL2_BAR
    cover_n = float(np.mean(np.array(near["m2"]) <= rp.CHI2_95_2D))
    n_rows = len(T_full["rows"])
    n_knock = sum(r["shock_g"] is not None for r in T_full["rows"])
    out = [Check("W1", f"watch clock from contact frames: worst error at the session's middle, {span} (ms)",
                 round(worst, 2), "< 5 ms", _v(worst < 5)),
           Check("W1s", f"the same, per seed ({span}, ms)", ", ".join(f"{c:.2f}" for c in clock), "none", lb.REPORT),
           Check("W2", "racket knocks found on the watch (serves)", f"{n_knock} of {n_rows}", "all",
                 _v(n_knock == n_rows)),
           Check("L1", f"true landing inside the table's 95% landing ellipse, clicks as the table models them "
                 f"({len(model['m2'])} landings, {span}, share)", round(cover, 3), ">= 0.90", _v(cover >= 0.90)),
           Check("L1b", "the same: mean Mahalanobis^2 (honest about 2; low = landing_unc_m too large)", round(m2, 3),
                 f"{lo} to {hi}", _v(lo <= m2 <= hi)),
           Check("L1n", "clicks on the ball on the nearest frame (in the air): share in the 95% ellipse / mean "
                 "Mahalanobis^2", f"{cover_n:.3f} / {float(np.mean(near['m2'])):.3f}", "none", lb.REPORT),
           Check("L2", "median landing error, 4K60, clicks as the table models them (m)",
                 round(float(np.median(model["err"])), 3), "none", lb.REPORT, lb.PREDICTED),
           Check("L2n", "median landing error, 4K60, clicks on the ball on the nearest frame (m)",
                 round(float(np.median(near["err"])), 3), "none", lb.REPORT, lb.PREDICTED),
           Check("L4", "mean depth error, 4K60, clicks on the ball on the nearest frame (m, + = long)",
                 round(float(np.mean(near["depth"])), 3), "none", lb.REPORT, lb.PREDICTED)]
    T, truth = T_full, truth_full
    bars = {"toss_side_m": 0.05, "toss_height_m": 0.05, "contact_height_m": 0.05, "toss_to_impact_s": 0.02}
    for k in sw.MEASURES:
        e = np.array([r[k] - truth[r["serve_id"]][k] for r in T["rows"] if r[k] is not None])
        if k in bars:
            out.append(Check(f"S-{k}", f"{k}: median error against the MOCK truth", round(float(np.median(e)), 4),
                             f"|x| < {bars[k]}", _v(abs(float(np.median(e))) < bars[k])))
        elif k == "peak_arm_speed_dps":
            rel = float(np.median(e / np.array([truth[r["serve_id"]][k] for r in T["rows"] if r[k] is not None])))
            out.append(Check(f"S-{k}", f"{k}: median relative error against the MOCK truth", round(rel, 4),
                             "|x| < 0.03", _v(abs(rel) < 0.03)))
        else:
            out.append(Check(f"S-{k}", f"{k}: median error against the MOCK truth (100 Hz sampling: coarse)",
                             round(float(np.median(e)), 3), "none", lb.REPORT))
    return out


def landing_bar_rate(n_sessions: int = 20, bounce_click: str = "model", fps: float = 60.0) -> Check:
    """How often a MOCK session's 20 damp-ball landings meet 18 of 20 within 20 cm (4K at fps)."""
    from serve import mock

    passes = 0
    for seed in range(n_sessions):
        s = mock.make(n_first=20, n_second=0, n_flat=0, n_damp=20, gap_s=4.0, seed=100 + seed,
                      bounce_click=bounce_click, fps=fps)
        lab, cal = _labels_and_cal(s)
        T = tb.build(lab, cal, None, None, mock=True)
        rep = rp.landing_check(T, s.tape)
        passes += rep["verdict"] == lb.PASS
    how = "clicks as the table models them" if bounce_click == "model" else "clicks on the ball on the nearest frame"
    cid = ("L3" if bounce_click == "model" else "L3n") + ("" if fps == 60.0 else f"-{fps:.0f}")
    return Check(cid, f"MOCK sessions meeting 18 of 20 within 20 cm ({n_sessions} sessions, 4K{fps:.0f}, {how})",
                 round(passes / n_sessions, 3), "none", lb.REPORT, lb.PREDICTED)


def miss_checks() -> list[Check]:
    from serve import mock

    big = {"measures": list(sw.MEASURES), "rows": mock.quick_rows(1500, seed=7)}
    sep = {m: rp.separation(big["rows"], m, n_boot=500) for m in sw.MEASURES}
    planted = sep[mock.PLANT_MEASURE]
    nulls = [abs(sep[m]["d"]) for m in sw.MEASURES if m != mock.PLANT_MEASURE and m in mock.SWING]
    out = [Check("M1", "1500 MOCK first serves: the planted measure's d is negative and its interval excludes 0",
                 planted["d"], "d < -0.3 and upper end < 0", _v(planted["d"] < -0.3 and planted["d_95"][1] < 0)),
           Check("M2", "1500 MOCK first serves: largest |d| among the unrelated measures", round(max(nulls), 3),
                 "< 0.2", _v(max(nulls) < 0.2)),
           Check("M3", "pass rule on fixed inputs (0.6,0.55 PASS; 0.6,-0.6 FAIL; 0.6,0.4 FAIL; one day REPORT)",
                 [rp.pass_rule([0.6, 0.55]), rp.pass_rule([0.6, -0.6]), rp.pass_rule([0.6, 0.4]), rp.pass_rule([0.6])],
                 "PASS, FAIL, FAIL, REPORT", _v([rp.pass_rule([0.6, 0.55]), rp.pass_rule([0.6, -0.6]),
                                                 rp.pass_rule([0.6, 0.4]), rp.pass_rule([0.6])]
                                                == [lb.PASS, lb.FAIL, lb.FAIL, lb.REPORT])),
           Check("M4", "detectable d, 80 serves at 60% in (alpha 0.05 two-sided, power 0.8)",
                 round(rp.detectable_d(48, 32), 3), "none (doc estimate about 0.65)", lb.REPORT, lb.PREDICTED)]
    hits, false = 0, 0
    reps = 100
    for k in range(reps):
        days = [{"measures": list(sw.MEASURES), "rows": mock.quick_rows(80, seed=1000 + 2 * k + d,
                                                                        types=("first",))} for d in (0, 1)]
        res = rp.miss_finder(days, n_boot=50)
        v = {m["measure"]: m["verdict"] for m in res["measures"]}
        hits += v[mock.PLANT_MEASURE] == lb.PASS
        false += sum(v[m] == lb.PASS for m in sw.MEASURES if m != mock.PLANT_MEASURE)
    out.append(Check("M5", f"two MOCK days of 80 first serves: the planted link passes the rule ({reps} pairs)",
                     round(hits / reps, 3), "none", lb.REPORT, lb.PREDICTED))
    out.append(Check("M6", f"the same: an unrelated measure passes (false alarms per measure, {reps} pairs)",
                     round(false / (reps * 5), 3), "none", lb.REPORT, lb.PREDICTED))
    return out


def page_and_guard_checks() -> list[Check]:
    from serve import labelpage as lp

    with tempfile.TemporaryDirectory() as d:
        sc = lp.self_check(Path(d))
        refused = []
        for bad in (io.REPO / "data" / "raw" / "x.json", io.REPO / "data" / "processed" / "trials" / "x.json"):
            try:
                io.write_json(bad, lb.stamp({}, lb.MOCK))
                refused.append(False)
            except io.UnsafePathError:
                refused.append(True)
        p = Path(d) / "once.json"
        io.write_json(p, lb.stamp({}, lb.MOCK))
        try:
            io.write_json(p, lb.stamp({}, lb.MOCK))
            refused.append(False)
        except io.BadInputError:
            refused.append(True)
    probs = lp.page_problems()
    return [Check("P1", "label page round trip on MOCK frames (" + ", ".join(sc) + ")",
                  f"{sum(sc.values())} of {len(sc)}", "all", _v(all(sc.values()))),
            Check("P2", "label page static checks (offline, every key, colours, labels)", len(probs), "0 problems",
                  _v(not probs)),
            Check("G1", "writes refused under data/raw and data/processed/trials, and over an existing file",
                  f"{sum(refused)} of {len(refused)}", "all", _v(all(refused)))]


def synthetic() -> list[Check]:
    rates = [landing_bar_rate(bounce_click=b, fps=f) for f in (60.0, 120.0) for b in ("model", "nearest")]
    return homography_checks() + session_checks() + rates + miss_checks() + page_and_guard_checks()


def real(labels_path: str) -> list[Check]:
    from serve.cli import _enough, calibration_report, load_labels

    lab = load_labels(labels_path)
    points = marks.check_points(lab["court_points"], lab["meta"]["size"])
    _enough(points)
    cal = hg.calibrate(points, lab["meta"]["size"])
    data = lb.data_label(lab["meta"].get("label") == lb.MOCK)
    rep = calibration_report(cal, lab["meta"]["side"], data)
    loo = rep["leave_one_out_m"]
    cam = rep["camera"]
    pred = lb.MOCK if data == lb.MOCK else lb.PREDICTED
    return [Check("R1", "court corners clicked", rep["n_points"], "none (8 or more is better)", lb.REPORT, data),
            Check("R2", "reprojection RMS (px)", rep["reprojection_px"]["rms"], "none", lb.REPORT, data),
            Check("R3", "leave-one-out RMS (m)", None if loo is None else loo["rms"], "none", lb.REPORT, data),
            Check("R4", "far box depth per pixel (m)", rep["far_box_per_pixel_PREDICTED"]["depth_m_per_px"], "none",
                  lb.REPORT, pred),
            Check("R5", "camera height from the homography (m): tape-measure it", cam.get("height_m"), "none",
                  lb.REPORT, pred),
            Check("R6", "serves labelled", len(lab["serves"]), "none", lb.REPORT, data)]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--synthetic", action="store_true")
    g.add_argument("--real", action="store_true")
    ap.add_argument("--labels", help="for --real: the label page's click log or snapshot")
    ap.add_argument("--json", help="also write the table as JSON (a new file)")
    a = ap.parse_args(argv)
    if a.real and not a.labels:
        print("--real needs --labels")
        return 2
    try:
        checks = synthetic() if a.synthetic else real(a.labels)
        for c in checks:
            print(f"{c.id:<26} {c.what:<100.100} {str(c.value):>20} | bar {c.bar:<30} {c.verdict} [{c.label}]")
        if a.json:
            label = lb.MOCK if a.synthetic or any(c.label == lb.MOCK for c in checks) else lb.MEASURED
            io.write_json(a.json, lb.stamp({"kind": "serve_validate", "checks": [asdict(c) for c in checks]}, label))
    except NotEnoughDataError as exc:
        print(f"Not enough data: {exc}", file=sys.stderr)
        return 3
    except (ServeError, ValueError, OSError) as exc:
        print(f"Cannot do that: {exc}", file=sys.stderr)
        return 2
    failed = [c.id for c in checks if c.verdict == lb.FAIL]
    print(f"{len(checks)} checks, {len(failed)} failed" + (f": {', '.join(failed)}" if failed else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
