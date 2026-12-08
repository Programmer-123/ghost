"""Check bodymesh's pass bars M1 to M5 on MOCK swings, or run the pre-registered comparison on court data. Owner: aryan.

    python -m bodymesh.validate --synthetic [--seed-set K] [--json [PATH]]
    python -m bodymesh.validate --smoke                       a few clips; prints SMOKE, never PASS or FAIL
    python -m bodymesh.validate --real [--session NAME ...] [--outputs-dir DIR] [--json [PATH]]

One line per check: id, what it checks, the value, the bar, and PASS, FAIL, REPORT or NOT RUN. A PASS within 10%
of its bar says MARGINAL (how that reads for each kind of bar is in MARGINAL_RULE). --synthetic exits 1 if any
check fails. --real exits 0 when the registered comparison R1 passes, 1 when it fails, 3 when it could not run
(it never exits 0 after comparing nothing) and 2 on a damaged or missing input. Every --synthetic number is MOCK;
on court data the refined joints are PREDICTED and MediaPipe's are MEASURED. Everything is report only. Seed set
0 is the pre-registered run; set 1 re-runs every simulation on fresh seeds. Development seeds (tune.py) are
never used here. docs/frontier/BODYMESH.md copies the numbers this prints.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats as st

from bodymesh import io as bio
from bodymesh.compare import (NUMBERS, angle_table, bone_spread, hip_centred, interp_mesh, jitter, joint_errors,
                               numbers)
from bodymesh.core import (ASSUMED, BONE_NAMES, JOINTS, MEASURED, MOCK, PREDICTED, REPORT_ONLY, REPORT_ONLY_LINE,
                           BodymeshError, to_swing_frame)
from bodymesh.refine import SETTINGS, Clip, Settings, fix_swaps, forearm_rates, refine
from bodymesh.sim import BRIEF_MP, MISMATCH_CORRELATED, MISMATCH_HIDDEN_DEPTH, SWAPPED_2D, WORLD, World, make_clip
from physics.skeleton import R_WR

MARGINAL_RULE = ("MARGINAL = a PASS within 10% of its bar: for 'at least 20% below' a reduction under 22%; for "
                 "'at most 1%' a value above 0.9%; for 'at most 2%' a rate above 1.8%; for 'at least 95%' a miss rate "
                 "within 10% of the 5% allowed (caught under 95.5%); for 'at most 5 deg' a value above 4.5 deg")
SMOKE_SEED0 = 900_000  # --smoke's own seeds: never a verdict seed (sets use 1,000,000 k + 0..59) nor a dev seed
MIN_R1_HITS = 20  # the court comparison gives a verdict only with this many hits that have a watch window
AFTER_REVIEW = "(added after the review)"
CONVERGED = {"iterations": 150, "lm_tries": 25}  # the after-review row's solve, as the review's probe ran it


@dataclass(frozen=True)
class Plan:
    """How much simulation each check gets. PLAN is the pre-registered one."""

    seed0: int = 0
    clips: int = 60  # held-out MOCK swings for M1 to M4 (main world)
    report_clips: int = 30  # the same first seeds again for each REPORT world (X1, X2, no watch)
    smoke: bool = False
    run_tests: bool = True  # M5c times the package tests in a fresh interpreter


PLAN = Plan()


def seed_set(k: int, plan: Plan = PLAN) -> Plan:
    if k < 0:
        raise BodymeshError("--seed-set must be 0 or more")
    return replace(plan, seed0=1_000_000 * k)


@dataclass
class Check:
    id: str
    what: str
    value: str
    bar: str
    result: str  # PASS, PASS (MARGINAL), FAIL, REPORT, NOT RUN or SMOKE
    label: str = MOCK
    details: dict[str, Any] = field(default_factory=dict)

    def line(self) -> str:
        return f"{self.id:<5} {self.what:<84} {self.value:>34}  {self.bar:>16}  {self.result} [{self.label}]"


def _verdict(ok: bool, marginal: bool, smoke: bool) -> str:
    if smoke:
        return "SMOKE"
    return ("PASS (MARGINAL)" if marginal else "PASS") if ok else "FAIL"


def _ci(k: int, n: int) -> str:
    if n == 0:
        return "no cases"
    ci = st.binomtest(int(k), int(n)).proportion_ci(0.95)
    return f"95% {100 * ci.low:.1f} to {100 * ci.high:.1f}%"


# ---- one simulated clip --------------------------------------------------------------------------------------------

def run_clip(seed: int, world: World, settings: Settings = SETTINGS, full: bool = True) -> dict[str, Any]:
    """Refine one MOCK clip and score it against the truth. full: also the numbers, angles and jitter."""
    s = make_clip(seed, world)
    r = refine(s.clip, settings)
    mf = s.clip.mesh_frames
    tm = s.clip.times[mf]
    truth_sw = to_swing_frame(s.truth)
    e_ref = joint_errors(r.X, s.truth)
    out: dict[str, Any] = {
        "seed": seed,
        "err_ref": e_ref.ravel(),
        "err_ref_mesh": e_ref[mf].ravel(),
        "err_mesh": joint_errors(s.clip.mesh, s.truth[mf]).ravel(),
        "err_mesh_fixed": joint_errors(fix_swaps(s.clip.mesh, r.swaps), s.truth[mf]).ravel(),
        "err_mp": np.linalg.norm(s.mp - truth_sw, axis=2).ravel(),
        "planted": s.planted, "flags": r.swaps,
        "bones_ref": bone_spread(r.X), "bones_mp": bone_spread(s.mp), "bones_mesh": bone_spread(s.clip.mesh),
        "steps": r.info["pass2"]["steps"], "stop": r.info["pass2"]["stop"],
    }
    d_ref = hip_centred(r.X) - hip_centred(s.truth)
    d_mp = s.mp - truth_sw
    out["axes_ref"] = (np.linalg.norm(d_ref[..., :2], axis=-1).ravel(), np.abs(d_ref[..., 2]).ravel())
    out["axes_mp"] = (np.linalg.norm(d_mp[..., :2], axis=-1).ravel(), np.abs(d_mp[..., 2]).ravel())
    mi = interp_mesh(s.clip.mesh, tm, s.clip.times)
    out["err_mesh_interp"] = joint_errors(mi, s.truth).ravel()
    c = s.contact
    at, ar, am, ai = angle_table(s.truth), angle_table(r.X), angle_table(s.mp), angle_table(mi)
    out["elbow_ref"] = float(ar["right elbow"][c] - at["right elbow"][c])
    out["elbow_mp"] = float(am["right elbow"][c] - at["right elbow"][c])
    out["elbow_mesh"] = float(ai["right elbow"][c] - at["right elbow"][c])
    if full:
        out["angles_ref"] = {k: float(np.nanmedian(np.abs(ar[k] - at[k]))) for k in at}
        out["angles_mp"] = {k: float(np.nanmedian(np.abs(am[k] - at[k]))) for k in at}
        out["jitter"] = {"truth": jitter(s.truth, R_WR), "refined": jitter(r.X, R_WR), "mp": jitter(s.mp, R_WR)}
        n_t = numbers(truth_sw, s.clip.times, c)
        n_r = numbers(to_swing_frame(r.X), s.clip.times, c)
        n_m = numbers(s.mp, s.clip.times, c)
        n_i = numbers(to_swing_frame(mi), s.clip.times, c)
        out["numbers"] = {k: {"truth": n_t[k], "refined": n_r[k], "mp": n_m[k], "mesh": n_i[k]} for k in NUMBERS}
    return out


def _pool(runs: list[dict[str, Any]], key: str) -> np.ndarray:
    v = np.concatenate([r[key] for r in runs])
    return v[np.isfinite(v)]


def _m1(runs: list[dict[str, Any]]) -> dict[str, float]:
    ref, ref_m = float(np.median(_pool(runs, "err_ref"))), float(np.median(_pool(runs, "err_ref_mesh")))
    mesh, mp = float(np.median(_pool(runs, "err_mesh"))), float(np.median(_pool(runs, "err_mp")))
    return {"refined_all_m": ref, "refined_mesh_frames_m": ref_m, "mesh_m": mesh, "mp_m": mp,
            "below_mesh": 1.0 - ref_m / mesh, "below_mp": 1.0 - ref / mp,
            "mesh_fixed_m": float(np.median(_pool(runs, "err_mesh_fixed"))),
            "mesh_interp_m": float(np.median(_pool(runs, "err_mesh_interp")))}


def _swaps(runs: list[dict[str, Any]]) -> dict[str, int]:
    sw = caught = clean = false = 0
    for r in runs:
        p, f = r["planted"], r["flags"]
        for m in range(len(p)):
            if p[m].any():
                sw += 1
                caught += int((p[m] == f[m]).all())
            else:
                clean += 1
                false += int(f[m].any())
    return {"swapped": sw, "caught": caught, "clean": clean, "false": false}


# ---- the synthetic checks ------------------------------------------------------------------------------------------

def planted_rows(world: World = WORLD, settings: Settings = SETTINGS) -> list[Check]:
    from fusion.synth import SynthConfig  # the watch defaults fusion.synth plants (sim.make_clip uses them)
    w = world
    a = "(ASSUMED)"
    g = SynthConfig()
    return [
        Check("S0", f"clip and camera {a}: frames kept around contact; rate; hips off the lens axis; lens above hips",
              f"{w.window_s[0] * 1000:+.0f} to {w.window_s[1] * 1000:+.0f} ms; {w.rate_hz:g} fps; "
              f"<= {w.side_m:g} m; {w.camera_above_hips_m:g} m", "", "REPORT", ASSUMED),
        Check("S1", f"mesh stand-in {a}: every Nth frame; noise per axis; depth squeeze; root too far",
              f"{w.mesh_every}; {w.mesh_sd * 100:.1f} cm; x{w.mesh_depth_scale:g}; +{w.mesh_root_bias:.0%}", "",
              "REPORT", ASSUMED, {"world": asdict(w)}),
        Check("S1b", f"  mesh swaps {a}: share of mesh frames; split both groups / arms / legs",
              f"{w.mesh_swap_rate:.0%}; {w.swap_split[0]:g}/{w.swap_split[1]:g}/{w.swap_split[2]:g}", "", "REPORT",
              ASSUMED),
        Check("S2", f"2D joints {a}: noise per axis; thrown points; missing; focal; distance",
              f"{w.uv_sd_px:g} px; {w.uv_outliers:.0%} by {w.uv_outlier_px:g} px; {w.uv_missing:.0%}; "
              f"{w.focal_px:g} px; {w.distance_m[0]:g}-{w.distance_m[1]:g} m", "", "REPORT", ASSUMED),
        Check("S3", f"MediaPipe-style 3D {a}: across; depth (Markov per 1/240 s); whole-body swaps; missing",
              f"{w.mp_sd_plane * 100:.2f} cm; {w.mp_sd_depth * 100:.2f} cm ({w.mp_rho:g}); {w.mp_swap_rate:.0%}; "
              f"{w.mp_missing:.0%}", "", "REPORT", ASSUMED),
        Check("S4", f"watch {a}: fusion.synth defaults (gyro noise, rate, bias, mounting error, clock offset)",
              f"{g.gyro_noise_dps:g} deg/s; {g.gyro_hz:g} Hz; <= {g.gyro_bias_dps:g} deg/s; "
              f"<= {g.mount_max_deg:g} deg; <= {g.offset_max_s * 1000:g} ms", "", "REPORT", ASSUMED),
        Check("S5", "smoother settings (dev seeds, tune.py): sd 2D; mesh sd across/depth; acc arm/body; bone sd",
              f"{settings.sd_2d_px:g} px; {settings.mesh_sd_plane:g}/{settings.mesh_sd_depth:g} m; "
              f"{settings.acc_sd_arm:g}/{settings.acc_sd_body:g}; {settings.bone_sd * 1000:g} mm", "", "REPORT", "",
              {"settings": asdict(settings)}),
        Check("S5b", "  Huber 2D and mesh; Huber smooth; swap threshold; watch sd",
              f"{settings.huber:g}; {settings.smooth_huber:g}; {settings.swap_tau * 100:g} cm; "
              f"{settings.watch_sd:g} rad/s", "", "REPORT", ""),
    ]


def synthetic_checks(plan: Plan = PLAN, settings: Settings = SETTINGS, log: Any = print) -> list[Check]:
    sm = plan.smoke
    checks = planted_rows(WORLD, settings)
    seeds = range(plan.seed0, plan.seed0 + plan.clips)
    t0 = time.perf_counter()
    runs = [run_clip(s, WORLD, settings) for s in seeds]
    log(f"  main world: {len(runs)} clips ({time.perf_counter() - t0:.0f} s)")
    m = _m1(runs)
    mm = lambda x: f"{x * 1000:.1f} mm"  # noqa: E731
    ok_a, ok_b = m["below_mesh"] >= 0.20, m["below_mp"] >= 0.20
    checks += [
        Check("M1a", "refined vs raw mesh joints on the mesh frames: median 3D error (hip-centred)",
              f"{mm(m['refined_mesh_frames_m'])} vs {mm(m['mesh_m'])}: {m['below_mesh']:.1%} below",
              ">= 20% below", _verdict(ok_a, ok_a and m["below_mesh"] < 0.22, sm), MOCK, m),
        Check("M1b", "refined (every frame) vs MediaPipe-style 3D (every frame; its sizes ASSUMED): median 3D error",
              f"{mm(m['refined_all_m'])} vs {mm(m['mp_m'])}: {m['below_mp']:.1%} below", ">= 20% below",
              _verdict(ok_b, ok_b and m["below_mp"] < 0.22, sm), MOCK),
        Check("M1c", "  raw mesh with the swap test's corrections only (mesh frames)", mm(m["mesh_fixed_m"]), "",
              "REPORT"),
        Check("M1d", "  raw mesh carried to every frame by straight lines", mm(m["mesh_interp_m"]), "", "REPORT"),
    ]
    brief = []
    for s in seeds:
        sc = make_clip(s, BRIEF_MP)
        brief.append(np.linalg.norm(sc.mp - to_swing_frame(sc.truth), axis=2).ravel())
    b = np.concatenate(brief)
    b = float(np.median(b[np.isfinite(b)]))
    wob = float(np.median([np.nanmedian(r["bones_mp"]) for r in runs]))
    checks += [
        Check("M1e", "  MediaPipe-style at fusion's brief sizes (1.5 / 6 cm, ASSUMED), same clips: its error; refined "
                     "below",
              f"{mm(b)}; {1 - m['refined_all_m'] / b:.1%} below", "", "REPORT"),
        Check("M1f", "  MediaPipe-style (sizes ASSUMED) median bone wobble here (repo: 5.06%, FUSION.md R1a, MEASURED "
                     "there on broadcast-rate professional video)",
              f"{wob:.2%}", "", "REPORT"),
    ]
    ax = {k: [np.nanmedian(np.concatenate([r[k][i] for r in runs])) for i in (0, 1)] for k in ("axes_ref", "axes_mp")}
    checks.append(Check("M1h", "  (added after the results were seen) M1b split: median error across the image; along "
                               "the lens: refined | MP-style",
                        f"{mm(ax['axes_ref'][0])}; {mm(ax['axes_ref'][1])} | {mm(ax['axes_mp'][0])}; "
                        f"{mm(ax['axes_mp'][1])}", "", "REPORT"))
    # REPORT worlds, registered before any validate result: no watch, X1, X2 (first report_clips seeds)
    rseeds = range(plan.seed0, plan.seed0 + plan.report_clips)
    sub = _m1(runs[: plan.report_clips])
    for cid, name, world, st_ in (("M1g", "without the watch term", WORLD, replace(settings, use_watch=False)),
                                  ("X1", MISMATCH_CORRELATED.name + " (rho 0.9 between mesh frames, ASSUMED)",
                                   MISMATCH_CORRELATED, settings),
                                  ("X2", MISMATCH_HIDDEN_DEPTH.name + " (4 cm sd per joint, fixed, ASSUMED)",
                                   MISMATCH_HIDDEN_DEPTH, settings)):
        t1 = time.perf_counter()
        rr = [run_clip(s, world, st_, full=False) for s in rseeds]
        x = _m1(rr)
        log(f"  {cid}: {len(rr)} clips ({time.perf_counter() - t1:.0f} s)")
        checks.append(Check(cid, f"  M1 {name}: below mesh; below MediaPipe-style (main world, same clips: "
                                 f"{sub['below_mesh']:.0%}; {sub['below_mp']:.0%})",
                            f"{x['below_mesh']:.1%}; {x['below_mp']:.1%}", "", "REPORT", MOCK,
                            {"world": world.name, **x}))
    checks += after_review_m1(plan, settings, rseeds, sub, log)
    # M2
    worst = np.array([np.nanmax(r["bones_ref"]) for r in runs])
    ok2 = float(np.max(worst)) <= 0.01
    checks += [
        Check("M2", "each bone's length sd / mean across the swing, worst bone of any clip",
              f"{np.max(worst):.3%} (median clip {np.median(worst):.3%})", "<= 1%",
              _verdict(ok2, ok2 and np.max(worst) > 0.009, sm)),
        Check("M2c", "  (added after the results were seen) clips over 1%; the worst clip's seed and bone",
              f"{int(np.sum(worst > 0.01))} of {len(worst)}; seed {runs[int(np.argmax(worst))]['seed']}, "
              f"{BONE_NAMES[int(np.nanargmax(runs[int(np.argmax(worst))]['bones_ref']))]}", "", "REPORT", MOCK,
              {"worst_by_clip": worst.tolist()}),
        Check("M2b", "  the same for the raw mesh frames; MediaPipe-style (medians of the worst bone)",
              f"{np.median([np.nanmax(r['bones_mesh']) for r in runs]):.2%}; "
              f"{np.median([np.nanmax(r['bones_mp']) for r in runs]):.2%}", "", "REPORT"),
    ]
    # M3
    sw = _swaps(runs)
    rate = sw["caught"] / sw["swapped"] if sw["swapped"] else float("nan")
    false = sw["false"] / sw["clean"] if sw["clean"] else float("nan")
    ok3a = sw["swapped"] > 0 and rate >= 0.95
    ok3b = sw["clean"] > 0 and false <= 0.02
    checks += [
        Check("M3a", "planted left-right swaps caught (the swapped groups exactly), share of swapped mesh frames",
              f"{sw['caught']} of {sw['swapped']} = {rate:.1%} ({_ci(sw['caught'], sw['swapped'])})", ">= 95%",
              _verdict(ok3a, ok3a and rate < 0.955, sm), MOCK, sw),
        Check("M3b", "false swaps, share of clean mesh frames",
              f"{sw['false']} of {sw['clean']} = {false:.2%} ({_ci(sw['false'], sw['clean'])})", "<= 2%",
              _verdict(ok3b, ok3b and false > 0.018, sm)),
    ]
    missed = [(r["seed"], m_) for r in runs for m_ in range(len(r["planted"]))
              if r["planted"][m_].any() and not (r["planted"][m_] == r["flags"][m_]).all()]
    if missed:
        checks.append(Check("M3c", "  the missed swapped frames (seed, mesh frame), the cause of any M3a shortfall",
                            "; ".join(f"{a}:{b}" for a, b in missed[:6]) + (" ..." if len(missed) > 6 else ""), "",
                            "REPORT", MOCK, {"missed": missed}))
    # M4
    e4 = np.abs([r["elbow_ref"] for r in runs])
    med4 = float(np.median(e4))
    ok4 = med4 <= 5.0
    checks += [
        Check("M4", "elbow angle at contact: median |refined - truth|", f"{med4:.2f} deg (90%: "
              f"{np.percentile(e4, 90):.1f})", "<= 5 deg", _verdict(ok4, ok4 and med4 > 4.5, sm)),
        Check("M4b", "  the same for the raw mesh carried by straight lines; MediaPipe-style",
              f"{np.median(np.abs([r['elbow_mesh'] for r in runs])):.2f}; "
              f"{np.nanmedian(np.abs([r['elbow_mp'] for r in runs])):.2f} deg", "", "REPORT"),
    ]
    # angles, jitter, numbers: REPORT
    ang_r = np.median([np.median(list(r["angles_ref"].values())) for r in runs])
    ang_m = np.median([np.nanmedian(list(r["angles_mp"].values())) for r in runs])
    jit = {k: float(np.median([r["jitter"][k] for r in runs])) for k in ("truth", "refined", "mp")}
    checks += [
        Check("C1", "joint angles (8: elbows, shoulders, wrists, knees), median |error| over frames: refined; MP-style",
              f"{ang_r:.2f}; {ang_m:.2f} deg", "", "REPORT"),
        Check("C2", "hitting wrist jitter (mean squared third difference): truth; refined; MP-style",
              f"{jit['truth']:.2e}; {jit['refined']:.2e}; {jit['mp']:.2e} m^2", "", "REPORT"),
    ]
    for i, k in enumerate(NUMBERS):
        e = {src: np.abs([r["numbers"][k][src] - r["numbers"][k]["truth"] for r in runs]) for src in
             ("refined", "mp", "mesh")}
        med = {src: float(np.nanmedian(v)) if np.isfinite(v).any() else float("nan") for src, v in e.items()}
        n_ok = int(np.isfinite(e["refined"]).sum())
        note = " (the MOCK hand is rigid with the forearm)" if k.startswith("wrist") else ""
        checks.append(Check(f"N{i + 1}", f"  {k}: median |error| refined; MP-style; raw mesh by lines{note}",
                            f"{med['refined']:.3g}; {med['mp']:.3g}; {med['mesh']:.3g} ({n_ok} clips)", "", "REPORT",
                            MOCK, {"medians": med}))
    stops = [r["stop"] for r in runs]
    checks.append(Check("C3", f"final solve's stop {AFTER_REVIEW}: converged; stalled (no step accepted in "
                              f"{settings.lm_tries} damping tries); at the {settings.iterations}-step limit",
                        "; ".join(f"{stops.count(k) / len(stops):.0%}" for k in ("converged", "stalled", "step_limit")),
                        "", "REPORT", MOCK, {k: stops.count(k) for k in ("converged", "stalled", "step_limit")}))
    checks += after_review_solve(plan, settings, seeds, runs, med4, m, worst, log)
    return checks


def after_review_m1(plan: Plan, settings: Settings, rseeds: range, sub: dict[str, float], log: Any) -> list[Check]:
    """REPORT rows added after the review, on the REPORT worlds' clips: M1b with the 2D noise scaled like the
    baseline's, X3 (the 2D joints swap), and the registered court test R1 run on MOCK clips."""
    mm = lambda x: f"{x * 1000:.1f} mm"  # noqa: E731
    k = WORLD.mp_sd_plane / BRIEF_MP.mp_sd_plane
    out = []
    t1 = time.perf_counter()
    w2 = replace(WORLD, name="2D noise scaled by k", uv_sd_px=WORLD.uv_sd_px * k)
    x = _m1([run_clip(s, w2, settings, full=False) for s in rseeds])
    log(f"  M1k: {len(rseeds)} clips ({time.perf_counter() - t1:.0f} s)")
    out.append(Check("M1k", f"  {AFTER_REVIEW} M1b with the 2D noise also scaled by the baseline's k = {k:.3f} "
                            f"({w2.uv_sd_px:.2f} px, ASSUMED): refined vs MP-style (main world, same clips: "
                            f"{sub['below_mp']:.1%})",
                     f"{mm(x['refined_all_m'])} vs {mm(x['mp_m'])}: {x['below_mp']:.1%} below", "", "REPORT", MOCK,
                     {"k": k, "uv_sd_px": w2.uv_sd_px, **x}))
    t1 = time.perf_counter()
    rr = [run_clip(s, SWAPPED_2D, settings, full=False) for s in rseeds]
    x, sw = _m1(rr), _swaps(rr)
    log(f"  X3: {len(rr)} clips ({time.perf_counter() - t1:.0f} s)")
    out.append(Check("X3", f"  {AFTER_REVIEW} M1 {SWAPPED_2D.name} ({SWAPPED_2D.uv_swap_rate:.0%} of frames, whole "
                           f"body, ASSUMED): below mesh; below MP-style; planted mesh swaps caught; false swaps",
                     f"{x['below_mesh']:.1%}; {x['below_mp']:.1%}; {sw['caught']} of {sw['swapped']}; {sw['false']} "
                     f"of {sw['clean']}", "", "REPORT", MOCK, {"world": SWAPPED_2D.name, **x, **sw}))
    t1 = time.perf_counter()
    e = {"refined": [], "mp": [], "truth": []}
    for seed in rseeds:
        s = make_clip(seed, WORLD)
        r0 = refine(replace(s.clip, watch=None), replace(settings, use_watch=False))
        for key, X in (("refined", r0.X), ("mp", s.mp), ("truth", s.truth)):
            g = _gyro_errors(X, s.clip.times, s.clip.watch, s.clip.hand)
            e[key].append(float(np.median(g)) if len(g) else float("nan"))
    med = {key: float(np.nanmedian(v)) for key, v in e.items()}
    log(f"  R1m: {len(rseeds)} clips ({time.perf_counter() - t1:.0f} s)")
    out.append(Check("R1m", f"  {AFTER_REVIEW} the registered court test R1 on MOCK clips (refit without the watch, "
                            "nominal axis): median |error| refined; MP-style; truth; R1 = refined / MP-style",
                     f"{med['refined']:.2f}; {med['mp']:.2f}; {med['truth']:.2f} rad/s; R1 "
                     f"{med['refined'] / med['mp']:.3f}", "", "REPORT", MOCK, {"medians_rad_s": med}))
    return out


def after_review_solve(plan: Plan, settings: Settings, seeds: range, runs: list[dict[str, Any]], med4: float,
                       m: dict[str, float], worst: np.ndarray, log: Any) -> list[Check]:
    """REPORT rows added after the review: M2, M4 and M1b with the final solve allowed to converge (the registered
    verdicts above keep the 12-step solve), and N3 for the MediaPipe-style baseline with its swaps off."""
    t1 = time.perf_counter()
    st_c = replace(settings, **CONVERGED)
    rc = [run_clip(s, WORLD, st_c, full=False) for s in seeds]
    mc = _m1(rc)
    worst_c = np.array([np.nanmax(r["bones_ref"]) for r in rc])
    e4c = float(np.median(np.abs([r["elbow_ref"] for r in rc])))
    stops = [r["stop"] for r in rc]
    log(f"  M2v: {len(rc)} clips ({time.perf_counter() - t1:.0f} s)")
    out = [Check("M2v", f"  {AFTER_REVIEW} final solve allowed to converge ({CONVERGED['iterations']} steps, "
                        f"{CONVERGED['lm_tries']} damping tries), same clips: M2 worst bone; M4; M1b below MP-style "
                        f"(registered: {np.max(worst):.3%}; {med4:.2f} deg; {m['below_mp']:.1%})",
                 f"{np.max(worst_c):.3%}; {e4c:.2f} deg; {mc['below_mp']:.1%} ({stops.count('converged')} of "
                 f"{len(stops)} converged)", "", "REPORT", MOCK,
                 {"m2_worst": float(np.max(worst_c)), "m2_over_1pct": int(np.sum(worst_c > 0.01)), "m4_deg": e4c,
                  "m1": mc, "stops": {k: stops.count(k) for k in ("converged", "stalled", "step_limit")},
                  "steps_median": float(np.median([r["steps"] for r in rc]))})]
    nosw = replace(WORLD, name="MP-style without swaps", mp_swap_rate=0.0)
    err, err_sw = [], []
    for seed in seeds:
        for w, acc in ((nosw, err), (WORLD, err_sw)):
            s = make_clip(seed, w)
            t = numbers(to_swing_frame(s.truth), s.clip.times, s.contact)["shoulder_turn_deg"]
            acc.append(abs(numbers(s.mp, s.clip.times, s.contact)["shoulder_turn_deg"] - t))
    n3 = float(np.nanmedian([abs(r["numbers"]["shoulder_turn_deg"]["refined"] - r["numbers"]["shoulder_turn_deg"]
                                 ["truth"]) for r in runs]))
    out.append(Check("N3s", f"  {AFTER_REVIEW} shoulder_turn_deg median |error|: MP-style with its whole-body swaps "
                            f"off; with them (S3); refined",
                     f"{np.nanmedian(err):.3g}; {np.nanmedian(err_sw):.3g}; {n3:.3g} deg ({len(err)} clips)", "",
                     "REPORT", MOCK))
    return out


def m5_checks(plan: Plan) -> list[Check]:
    """M5: importing bodymesh imports no torch; no weights, outputs or model files in the package; test time."""
    pkg = Path(__file__).resolve().parent
    code = ("import sys, importlib, pkgutil, bodymesh\n"
            "for m in pkgutil.walk_packages(bodymesh.__path__, 'bodymesh.'):\n"
            "    importlib.import_module(m.name)\n"
            "bad = sorted(k for k in sys.modules if k.split('.')[0] in ('torch', 'smplx', 'sam_3d_body', 'hmr4d'))\n"
            "print(','.join(bad) or 'none')")
    res = subprocess.run([sys.executable, "-c", code], cwd=pkg.parent, capture_output=True, text=True, timeout=120)
    out = res.stdout.strip()
    found = out.splitlines()[-1] if res.returncode == 0 and out else f"error {res.stderr[-80:]}"
    ok_a = found == "none"
    allowed = {".py", ".md"}
    extra = sorted(str(p.relative_to(pkg)) for p in pkg.rglob("*") if p.is_file() and p.suffix not in allowed
                   and "__pycache__" not in p.parts)
    ok_b = not extra
    checks = [Check("M5a", "importing bodymesh and every module in it imports no torch or body-model package",
                    found, "none", _verdict(ok_a, False, plan.smoke), ""),
              Check("M5b", "files in services/bodymesh that are not .py or .md (weights, outputs, data)",
                    ", ".join(extra[:4]) or "none", "none", _verdict(ok_b, False, plan.smoke), "")]
    if plan.run_tests:
        t0 = time.perf_counter()
        env_code = ("import os, sys; os.environ.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', "
                    "MKL_NUM_THREADS='1'); import pytest; sys.exit(pytest.main(['bodymesh', '-q', '-p', "
                    "'no:cacheprovider']))")
        res = subprocess.run([sys.executable, "-c", env_code], cwd=pkg.parent, capture_output=True, text=True,
                             timeout=600)
        took = time.perf_counter() - t0
        last = (res.stdout.strip().splitlines() or ["no output"])[-1]
        ok_c = res.returncode == 0 and took <= 25.0
        checks.append(Check("M5c", "package tests on one thread, in a fresh interpreter: result and wall time",
                            f"{re.sub(r' in [0-9.]+s.*$', '', last)[:40]}; {took:.1f} s", "pass, <= 25 s",
                            _verdict(ok_c, ok_c and took > 22.5, False),
                            "", {"pytest_last_line": last}))
    return checks


# ---- --real: the pre-registered court comparison -------------------------------------------------------------------

def clip_from_files(swing: Any, uv: np.ndarray, out: Any) -> tuple[Clip, int]:
    """(the smoother's input, how many model frames were dropped) for one real hit. A model frame is used when a
    swing frame lies within half its neighbour gap of it."""
    t = swing.times
    idx, keep = [], []
    for m, tm in enumerate(out.times):
        k = int(np.argmin(np.abs(t - tm)))
        gap = float(np.min(np.abs(np.diff(t)[max(0, k - 1): k + 1]))) if len(t) > 1 else 0.0
        if abs(t[k] - tm) <= 0.5 * gap + 1e-9 and (not idx or k > idx[-1]):
            idx.append(k)
            keep.append(m)
    if len(idx) < 2:
        raise BodymeshError(f"hit {out.hit_id}: fewer than 2 model frames match the swing file's frame times")
    clip = Clip(times=t, uv=uv, mesh_frames=np.array(idx), mesh=out.joints[keep], intrinsics=out.intrinsics,
                hand=swing.hand or "R", watch=None, label=PREDICTED)
    return clip, len(out.times) - len(keep)


def _gyro_errors(X: np.ndarray, times: np.ndarray, watch: Any, hand: str) -> np.ndarray:
    """|forearm turn rate from joints X - the gyro's turn rate across the nominal forearm axis| at gyro samples."""
    from fusion.config import nominal_mounting

    a = nominal_mounting(hand)[0, :]
    g = np.asarray(watch.gyro, float)
    tw = np.asarray(watch.t, float)
    keep = (tw > times[0]) & (tw < times[-1]) & (np.abs(g) < np.radians(watch.range_dps) * 0.98).all(axis=1)
    perp = np.linalg.norm(g - np.outer(g @ a, a), axis=1)[keep]
    tm, rc = forearm_rates(X, times, hand)
    ok = np.isfinite(rc)
    if ok.sum() < 2:
        return np.array([])
    return np.abs(np.interp(tw[keep], tm[ok], rc[ok]) - perp)


def real_checks(sessions: list[str] | None, sessions_dir: Path | None, outputs_dir: Path | None,
                settings: Settings = SETTINGS, raw_dir: Path | None = None,
                counts: dict[str, int] | None = None) -> tuple[list[Check], int, dict[str, Any]]:
    """(checks, exit code, details). Exit 0 R1 PASS, 1 R1 FAIL, 3 NOT RUN. Input errors raise BodymeshError
    (a damaged file anywhere, fusion's own errors and YAML errors included), so they exit 2, never 1. counts, when
    given, is filled with how many clips were found and how many have model outputs, for the exit-2 message."""
    import yaml

    for flag, folder in (("--sessions-dir", sessions_dir), ("--outputs-dir", outputs_dir), ("--raw-dir", raw_dir)):
        if folder is not None and not Path(folder).is_dir():
            raise BodymeshError(f"{flag} {folder} is not a folder")
    names = list(sessions) if sessions else bio.data_sessions(sessions_dir)
    entries = []
    for name in names:
        entries += [(name, *e) for e in bio.session_clips(name, sessions_dir, outputs_dir)]
    total, have = len(entries), sum(1 for e in entries if e[3] is not None)
    if counts is not None:
        counts.update(total=total, have=have)
    try:
        return _real_rows(entries, total, have, sessions_dir, raw_dir, settings)
    except BodymeshError:
        raise
    except (ValueError, KeyError, TypeError, yaml.YAMLError) as err:  # fusion's FusionError is a ValueError
        raise BodymeshError(f"a court-data input could not be read ({type(err).__name__}: {err})") from err


def _real_rows(entries: list[tuple[str, str, Path, Path | None]], total: int, have: int, sessions_dir: Path | None,
               raw_dir: Path | None, settings: Settings) -> tuple[list[Check], int, dict[str, Any]]:
    from fusion.io import watch_window_or_reason

    command = "python -m bodymesh.validate --real --json"
    head = f"{have} of {total} clips have model outputs"
    if have == 0:
        msg = (f"NOT RUN: {head}. No body mesh model output exists until the Mac runner is run after Thursday "
               f"(python -m bodymesh.run_model --session S --model sam3d_body), so nothing was compared and nothing "
               f"passed. Then run: {command}")
        return [Check("R0", "clips with model outputs; clips that entered the comparison",
                      f"{head}; 0 entered", "", "NOT RUN", "", {"message": msg})], 3, {"message": msg}
    rows: list[dict[str, Any]] = []
    dropped = 0
    sources: dict[str, int] = {}
    for name, hit_id, swing_path, out_path in entries:
        if out_path is None:
            continue
        out = bio.read_contract(out_path)
        swing, uv = bio.read_swing(swing_path)
        if out.hit_id != hit_id or out.session != name:
            raise BodymeshError(f"{out_path}: it says session {out.session!r}, hit {out.hit_id!r}; the file name says "
                                f"{name!r}, {hit_id!r}")
        clip, lost = clip_from_files(swing, uv, out)
        dropped += lost
        sources[out.intrinsics_source] = sources.get(out.intrinsics_source, 0) + 1
        hit_rows = bio.read_hit_rows(name, sessions_dir)
        watch, why = None, "no hit table row"
        if hit_id in hit_rows:
            why = bio.watch_paths(name, hit_rows[hit_id].get("clip"), sessions_dir, raw_dir)
            if not why:  # fusion opens the sync file and the raw folder itself: both were checked just now
                watch, why = watch_window_or_reason(name, hit_rows[hit_id], times=clip.times,
                                                    processed=bio.sessions_root(sessions_dir),
                                                    raw=bio.raw_sessions_root(raw_dir))
        clip = replace(clip, watch=watch)
        r = refine(clip, settings)
        mp = swing.joints[:, list(JOINTS)]
        Xs = to_swing_frame(r.X)
        c = (int(np.argmin(np.abs(clip.times - swing.t_contact))) if swing.t_contact is not None
             else len(clip.times) // 2)
        lo, hi = swing.full_rate or (0, len(clip.times) - 1)
        row = {"session": name, "hit_id": hit_id, "bones_ref": bone_spread(r.X), "bones_mp": bone_spread(mp),
               "jitter_ref": jitter(r.X[lo:hi + 1], R_WR), "jitter_mp": jitter(mp[lo:hi + 1], R_WR),
               "angles": {k: float(np.nanmedian(np.abs(v - angle_table(mp)[k]))) for k, v in angle_table(Xs).items()},
               "numbers_ref": numbers(Xs, clip.times, c, clip.hand),
               "numbers_mp": numbers(mp, clip.times, c, clip.hand),
               "swaps": int(r.swaps.sum()), "watch": why or "used"}
        if watch is not None:
            r0 = refine(replace(clip, watch=None), replace(settings, use_watch=False))
            e_ref, e_mp = _gyro_errors(r0.X, clip.times, watch, clip.hand), _gyro_errors(mp, clip.times, watch,
                                                                                        clip.hand)
            if len(e_ref) and len(e_mp):
                row["gyro_ref"], row["gyro_mp"] = float(np.median(e_ref)), float(np.median(e_mp))
        rows.append(row)
    entered = len(rows)
    if entered == 0:
        msg = f"NOT RUN: {head}, but none entered the comparison. Nothing was compared, so nothing passed."
        return [Check("R0", "clips with model outputs; clips that entered the comparison", f"{head}; 0 entered", "",
                      "NOT RUN", "", {"message": msg})], 3, {"message": msg}
    src = ", ".join(f"{k} {v}" for k, v in sorted(sources.items()))
    checks = [Check("R0", "clips with model outputs; clips that entered; where their intrinsics came from",
                    f"{head}; {entered} entered; intrinsics {src}", "", "REPORT", "",
                    {"model_frames_dropped": dropped, "intrinsics_source": sources})]
    med = lambda key: float(np.median([np.nanmax(x[key]) for x in rows]))  # noqa: E731
    checks += [
        Check("R2", "worst bone's length sd / mean, median over hits: refined [PREDICTED]; MediaPipe [MEASURED]",
              f"{med('bones_ref'):.3%}; {med('bones_mp'):.2%}", "", "REPORT", f"{PREDICTED} / {MEASURED}"),
        Check("R3", "hitting wrist jitter on the full-rate frames, median: refined; MediaPipe",
              f"{np.nanmedian([x['jitter_ref'] for x in rows]):.2e}; "
              f"{np.nanmedian([x['jitter_mp'] for x in rows]):.2e}",
              "", "REPORT", f"{PREDICTED} / {MEASURED}"),
        Check("R4", "joint angles, median |refined - MediaPipe| over frames, median of the 8 angles and of hits",
              f"{np.nanmedian([np.nanmedian(list(x['angles'].values())) for x in rows]):.2f} deg", "", "REPORT",
              PREDICTED),
    ]
    for i, k in enumerate(NUMBERS):
        d = np.array([x["numbers_ref"][k] - x["numbers_mp"][k] for x in rows])
        checks.append(Check(f"R5.{i + 1}", f"  {k}: median refined - MediaPipe (both from the repo's functions)",
                            f"{np.nanmedian(d):.3g} ({int(np.isfinite(d).sum())} hits)" if np.isfinite(d).any() else
                            "none", "", "REPORT", f"{PREDICTED} / {MEASURED}"))
    r1, code = r1_check([x for x in rows if "gyro_ref" in x], f"{head}; {entered} entered")
    checks.insert(1, r1)
    return checks, code, {"rows": rows}


def r1_check(g: list[dict[str, Any]], head: str) -> tuple[Check, int]:
    """The registered court test from the hits that had a watch window (each with gyro_ref and gyro_mp): (the R1
    row, exit code). Fewer than MIN_R1_HITS hits: NOT RUN, exit 3, and no effect size anywhere (the hit count
    only). Otherwise PASS (exit 0) when the ratio is at most 0.8, else FAIL (exit 1)."""
    what = "R1 forearm turn rate against the held-out gyro: refined error / MediaPipe error (median over hits)"
    bar = "<= 0.8, >= 20 hits"
    if len(g) < MIN_R1_HITS:
        msg = (f"NOT RUN: {head}; {len(g)} had a watch window and R1 needs {MIN_R1_HITS}. Nothing was compared, so "
               "no ratio is given.")
        return Check("R1", what, f"{len(g)} hits with a watch", bar, "NOT RUN", "",
                     {"message": msg, "not_a_result": {"hits": len(g)}}), 3
    ratio = float(np.median([x["gyro_ref"] for x in g])) / max(float(np.median([x["gyro_mp"] for x in g])), 1e-9)
    res = "PASS" if ratio <= 0.8 else "FAIL"
    return Check("R1", what, f"{ratio:.3f} over {len(g)} hits", bar, res, PREDICTED,
                 {"message": f"{head}; {len(g)} with a watch. R1 {res}."}), 0 if res == "PASS" else 1


# ---- the command ---------------------------------------------------------------------------------------------------

def _progress(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m bodymesh.validate", description="Check bodymesh's bars (report only).")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--synthetic", action="store_true", help="the MOCK simulations (M1 to M5)")
    mode.add_argument("--smoke", action="store_true", help="a few MOCK clips: prints SMOKE only, never PASS or FAIL")
    mode.add_argument("--real", action="store_true", help="the pre-registered comparison on court data")
    ap.add_argument("--seed-set", type=int, default=0, help="--synthetic: 0 is pre-registered; 1 and up re-run")
    ap.add_argument("--session", action="append", default=[], help="--real: a data session (default: every one)")
    ap.add_argument("--sessions-dir", type=Path, help="--real: where the session folders are")
    ap.add_argument("--outputs-dir", type=Path, help="--real: where the model outputs are")
    ap.add_argument("--raw-dir", type=Path, help="--real: where the raw session folders are (fusion's watch reader)")
    ap.add_argument("--json", nargs="?", const="", default=None, metavar="PATH",
                    help=f"write the table as JSON (default a new file in {bio.DEFAULT_OUT})")
    args = ap.parse_args(argv)
    started = time.perf_counter()
    mode_name = "synthetic" if args.synthetic else "smoke" if args.smoke else "real"
    target = None
    counts: dict[str, int] = {}
    try:
        if args.json is not None:  # the write guard runs before any work
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            name = (f"validate-synthetic-set{args.seed_set}-{stamp}.json" if args.synthetic else
                    f"validate-{mode_name}-{stamp}.json")
            target = bio.DEFAULT_OUT / name if args.json == "" else Path(args.json)
            bio.check_out_path(target)
        plan = None
        if args.real:
            checks, code, details = real_checks(args.session, args.sessions_dir, args.outputs_dir,
                                                raw_dir=args.raw_dir, counts=counts)
            label = "court comparison NOT RUN: nothing was compared" if code == 3 else (
                "refined joints PREDICTED, MediaPipe joints MEASURED")
        else:
            plan = seed_set(args.seed_set)
            if args.smoke:
                plan = replace(plan, seed0=SMOKE_SEED0, clips=2, report_clips=1, smoke=True, run_tests=False)
            checks = synthetic_checks(plan, log=_progress) + m5_checks(plan)
            details = {}
            code = 0 if args.smoke else (1 if any(c.result == "FAIL" for c in checks) else 0)
            label = ("SMOKE: a few clips, no verdict; every number is MOCK" if args.smoke else
                     f"every number is MOCK; seed set {args.seed_set}" +
                     (" (pre-registered)" if args.seed_set == 0 else " (a re-run on fresh seeds)"))
    except BodymeshError as exc:
        print(f"Can't validate: {exc}\n{REPORT_ONLY_LINE}", file=sys.stderr)
        if args.real:
            print(f"{counts['have']} of {counts['total']} clips have model outputs; nothing was compared"
                  if counts else "clips not counted: the input error came first")
        print("0 PASS, 0 FAIL; exit 2 (input error)")
        return 2
    runtime = time.perf_counter() - started
    print(f"bodymesh validate --{mode_name}: {label}; report only")
    print(f"{'id':<5} {'what':<84} {'value':>34}  {'bar':>16}  result [label]")
    for c in checks:
        print(c.line())
    for c in checks:
        if c.details.get("message"):
            print(c.details["message"])
    if not args.real:
        print(MARGINAL_RULE)
    n = {k: sum(c.result.startswith(k) for c in checks) for k in ("PASS", "FAIL", "REPORT", "NOT RUN", "SMOKE")}
    marg = sum(c.result == "PASS (MARGINAL)" for c in checks)
    print(f"{n['PASS']} PASS ({marg} MARGINAL), {n['FAIL']} FAIL, {n['REPORT']} REPORT, {n['NOT RUN']} NOT RUN"
          + (f", {n['SMOKE']} SMOKE" if n["SMOKE"] else "") + f" in {runtime:.0f} s; exit {code}")
    if target is not None:
        payload = {"report": "bodymesh validate", "report_only": REPORT_ONLY, "mode": mode_name, "exit_code": code,
                   "runtime_s": round(runtime, 1), "plan": None if plan is None else asdict(plan),
                   "checks": [{"id": c.id, "what": c.what.strip(), "value": c.value, "bar": c.bar, "result": c.result,
                               "label": c.label, "details": c.details} for c in checks],
                   "details": details}
        try:
            print(f"wrote {bio.write_json_new(target, payload)}")
        except (BodymeshError, OSError) as exc:
            print(f"Can't write the JSON: {exc}", file=sys.stderr)
            return 2
    return code


if __name__ == "__main__":
    raise SystemExit(main())
