"""The checks behind `python -m twoview.validate --synthetic`: every pass bar, run on the MOCK simulator. Owner: aryan.

Each function runs seeded trials and returns rows (id, what it checks, value, bar, PASS or FAIL or
REPORT). The tests call the same functions with fewer trials. A bar written "within X" is judged on
the median, as the spec writes for T1, T3, T4 and T7, and the 95th percentile is printed beside it.
Nothing here is tuned to pass: a row that misses its bar says FAIL.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field, replace

import numpy as np

from twoview.body import HOOP_NAMES, R_WRIST, Swing, SwingSpec, make_swing
from twoview.calibrate import CalibPrior, SIDECAR_PRIOR, TAPE_SD_M, calibrate, visible_landmarks
from twoview.camera import Camera, Device, look_at
from twoview.clock import path_cov, sound_tie, travel_times
from twoview.court import landmark_array
from twoview.design import Scene, aim_point, propagate, truth_pose_start
from twoview.errors import TwoViewError
from twoview.flight import fit_ball
from twoview.handoff import Points3D, from_fits, to_court_frame, to_swing_frame
from twoview.montecarlo import WALL_TARGET, predicted_tie_sd, run_trials, spread, tie_for
from twoview.noise import TWO_PX
from twoview.pipeline import QUANTITIES, solve_joints, solve_swing, track_views
from twoview.rigid import fit_rigid, so3_exp
from twoview.simulate import Clock, SimSetup, film, sound_events
from twoview.triangulate import crossing_angle_deg, fit_track

RECOMMENDED = (2.4, 1.0, 0.3)  # court xyz of the second camera in most checks: the placement tool's first choice
PLACEMENTS = (("front wall 2.4 m from the backhand wall, lens 1.0 m (recommended)", (2.4, 1.0, 0.3)),
              ("front corner on the backhand side, lens 1.0 m", (0.3, 1.0, 0.3)),
              ("front wall, middle, lens 1.5 m", (3.2, 1.5, 0.3)),
              ("backhand side wall behind the player, lens 0.5 m", (0.3, 0.5, 7.0)),
              ("front wall 1.6 m from the backhand wall, lens 0.5 m", (1.6, 0.5, 0.3)))
CLOCK_AFTER_MOTION_S = 0.0007  # the clock doubt left once the wrist's motion has refined it (see T3)
EDGE = (0.3, 1.0, 6.5)  # a second camera whose sight line crosses the phone's at 51 degrees: the edge of T4's range


@dataclass
class Row:
    """One line of the checks table."""

    id: str
    what: str
    value: str
    bar: str
    status: str  # PASS, FAIL or REPORT
    numbers: dict[str, float] = field(default_factory=dict)
    label: str = "MOCK"


def _judge(ok: bool) -> str:
    return "PASS" if ok else "FAIL"


def _med(x: np.ndarray) -> float:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(np.median(x)) if len(x) else float("nan")


def _p95(x: np.ndarray) -> float:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(np.percentile(x, 95)) if len(x) else float("nan")


def rig(position: tuple[float, float, float] = RECOMMENDED, wrist_speed: float = 10.0, t_contact: float = 20.0,
        readout_s: float | None = None, fps_b: float = 240.0, **planted: float) -> tuple[Scene, Swing, Camera, Camera]:
    """The default court set-up with a MOCK swing: the phone behind, the second camera at `position`."""
    scene = Scene(fps_b=fps_b)
    swing = make_swing(SwingSpec(contact=scene.contact, t_contact=t_contact, wrist_speed=wrist_speed, **planted))
    cam_a = scene.camera_a()
    cam_b = scene.camera_b(np.asarray(position, float), aim_point(swing, scene.setup.window))
    if readout_s is not None:
        cam_a, cam_b = replace(cam_a, readout_s=readout_s), replace(cam_b, readout_s=readout_s)
    return scene, swing, cam_a, cam_b


def _clock(rng: np.random.Generator) -> Clock:
    return Clock(a=float(rng.uniform(-100.0, 100.0)), b=1.0 + float(rng.uniform(-30e-6, 30e-6)))


# ---------------------------------------------------------------- T1: calibration

def calib_trials(cam: Camera, n_pts: int, n: int, seed: int, focal_rel_sd: float,
                 tape_sd: float | None) -> dict[str, np.ndarray]:
    """Calibrate n MOCK cameras like `cam` from n_pts random clickable landmarks clicked to 2 px.

    Each trial's true focal length, principal point and distortion are drawn from the priors the estimator
    is told, and with a tape reading the reading is the truth plus its own error.
    """
    out = {k: np.full(n, np.nan) for k in ("pos_cm", "focal_pct", "gap_cm", "rms_px", "along_m", "focal_rel")}
    z = np.full((n, 4), np.nan)
    too_few = refused = 0  # draws that cannot be scored: too few landmarks in view, or the calibration said no
    dev = Device("start", width=max(cam.width, cam.height), height=min(cam.width, cam.height),
                 fov_deg=float(np.degrees(2 * np.arctan(0.5 * max(cam.width, cam.height) / cam.f))))
    prior = CalibPrior(focal_rel_sd=focal_rel_sd)
    for i in range(n):
        rng = np.random.default_rng([seed, i])
        truth = replace(cam, f=cam.f * (1 + focal_rel_sd * float(np.clip(rng.standard_normal(), -2.5, 2.5))),
                        cx=cam.cx + 25.0 * rng.standard_normal(), cy=cam.cy + 25.0 * rng.standard_normal(),
                        k1=0.02 * rng.standard_normal(), k2=0.02 * rng.standard_normal())
        seen = visible_landmarks(truth)
        if len(seen) < n_pts:
            too_few += 1
            continue
        pick = [str(s) for s in rng.choice(seen, n_pts, replace=False)]
        uv = truth.project(landmark_array(pick)[1]) + 2.0 * rng.standard_normal((n_pts, 2))
        tape = None if tape_sd is None else (truth.C + tape_sd * rng.standard_normal(3), tape_sd)
        start = look_at(truth.C + 0.3 * rng.standard_normal(3), truth.C + 4 * truth.R[2] + 0.3 * rng.standard_normal(3),
                        dev, portrait=cam.height > cam.width)
        try:
            cal = calibrate(dict(zip(pick, map(tuple, uv))), cam.width, cam.height, cam.f, prior, start=start,
                            position_prior=tape)
        except TwoViewError:
            refused += 1
            continue
        d = cal.cam.C - truth.C
        out["pos_cm"][i], out["focal_pct"][i] = 100 * np.linalg.norm(d), 100 * abs(cal.cam.f / truth.f - 1)
        out["rms_px"][i] = cal.rms_px
        out["along_m"][i], out["focal_rel"][i] = float(d @ truth.R[2]), cal.cam.f / truth.f - 1  # along the lens axis
        out["gap_cm"][i] = np.nan if cal.lines_only_gap_cm is None else cal.lines_only_gap_cm
        z[i] = np.append(d / cal.position_sd_m, (cal.cam.f - truth.f) / cal.focal_sd_px)
    out["z"] = z
    out["too_few"], out["refused"] = np.array(too_few), np.array(refused)
    return out


def check_calibration(n: int = 120, seed: int = 1) -> list[Row]:
    _, _, cam_a, cam_b = rig()
    rows = []
    cases = (("T1", "phone view, 10 court points clicked to 2 px, lines alone", cam_a, 10, 0.15, None, True),
             ("T1.b", "second camera, 10 points, lines alone", cam_b, 10, 0.15, None, True),
             ("T1.c", "second camera, 10 points + sidecar focal (3%) + tape position (3 cm)", cam_b, 10,
              SIDECAR_PRIOR.focal_rel_sd, TAPE_SD_M, True),
             ("T1.d", "phone view, 6 points alone", cam_a, 6, 0.15, None, False),
             ("T1.e", "phone view, 6 points + the two priors", cam_a, 6, SIDECAR_PRIOR.focal_rel_sd, TAPE_SD_M, False),
             ("T1.f", "second camera, 6 points alone", cam_b, 6, 0.15, None, False),
             ("T1.g", "second camera, 6 points + the two priors", cam_b, 6, SIDECAR_PRIOR.focal_rel_sd, TAPE_SD_M,
              False))
    for k, (cid, what, cam, n_pts, frel, tape, judged) in enumerate(cases):
        r = calib_trials(cam, n_pts, n if judged else max(n // 2, 10), seed + k, frel, tape)
        pos, foc, zsd = _med(r["pos_cm"]), _med(r["focal_pct"]), float(np.nanstd(r["z"]))
        done = int(np.isfinite(r["pos_cm"]).sum())
        value = (f"position {pos:.1f} cm (95%: {_p95(r['pos_cm']):.1f}), focal {foc:.2f}% (95%: "
                 f"{_p95(r['focal_pct']):.2f}), sd of z {zsd:.2f}, {done} calibrations")
        if tape is not None:
            value += f", lines alone are {_med(r['gap_cm']):.1f} cm from the tape reading (median)"
        numbers = {}
        if tape is None and judged:  # where the lines-alone error lies: back along the lens axis looks like zooming in
            ok_rows = np.isfinite(r["pos_cm"])
            along, total = r["along_m"][ok_rows], r["pos_cm"][ok_rows] / 100
            share = float(np.sum(along ** 2) / np.sum(total ** 2))
            corr = float(np.corrcoef(along, r["focal_rel"][ok_rows])[0, 1])
            value += (f"; {100 * share:.0f}% of the squared position error lies along the lens axis (correlation with "
                      f"the focal error {corr:+.2f})")
            numbers = {"along_axis_share": share, "along_axis_focal_correlation": corr}
        if int(r["too_few"]):
            value += f"; {int(r['too_few'])} draws left out before calibrating: fewer than {n_pts} landmarks in view"
        if int(r["refused"]):
            value += f"; {int(r['refused'])} refused by the calibration"
        ok = pos <= 5.0 and foc <= 1.5 and 0.8 <= zsd <= 1.3
        rows.append(Row(cid, "calibration: " + what, value,
                        "position <= 5 cm, focal <= 1.5% (medians), sd of z in [0.8, 1.3]" if judged else "none",
                        _judge(ok) if judged else "REPORT",
                        {"position_cm": pos, "focal_pct": foc, "z_sd": zsd, "n": done,
                         "left_out_too_few_landmarks": int(r["too_few"]), "refused": int(r["refused"])} | numbers))
    return rows


# ---------------------------------------------------------------- T2, T11: the sound tie

def check_sound_tie(n: int = 300, seed: int = 2) -> list[Row]:
    scene, _, cam_a, cam_b = rig()
    spot = np.asarray(scene.contact, float)
    worst, mid, drift, z = (np.full(n, np.nan) for _ in range(4))
    for i in range(n):
        rng = np.random.default_rng([seed, i])
        clock_b = _clock(rng)
        ev = sound_events(rng, clock_b, cam_a.C, cam_b.C, spot, WALL_TARGET, each_sd_m=0.22, shared_sd_m=0.45)
        tie = tie_for(ev, cam_a.C, cam_b.C)
        ts = np.array([ev["t_a"].min(), tie.t_mid, ev["t_a"].max()])
        err = tie.to_b(ts) - clock_b.to_own(ts)
        worst[i], mid[i], drift[i] = np.max(np.abs(err)), err[1], (tie.b - clock_b.b) * 1e6
        z[i] = err[1] / tie.sd_at(tie.t_mid)
    value = (f"worst clock error over the block {1e3 * _med(worst):.2f} ms (95%: {1e3 * _p95(worst):.2f}); spread: "
             f"offset sd {1e3 * np.std(mid):.2f} ms, drift sd {np.std(drift):.1f} ppm, sd of z {np.std(z):.2f}")
    return [Row("T2", "sound tie: planted offset and drift, sources known to 0.5 m (3 claps, 10 hits and wall "
                "impacts over 38 s)", value, "within 3 ms (median)", _judge(_med(worst) <= 0.003),
                {"worst_ms_median": 1e3 * _med(worst), "worst_ms_p95": 1e3 * _p95(worst),
                 "offset_sd_ms": 1e3 * float(np.std(mid)), "drift_sd_ppm": float(np.std(drift)),
                 "z_sd": float(np.std(z))})]


def check_claps(n: int = 300, seed: int = 11) -> list[Row]:
    scene, _, cam_a, cam_b = rig()
    spot = np.asarray(scene.contact, float)
    t = np.array([5.0, 6.0, 7.0, 65.0, 66.0, 67.0])
    nominal = np.tile(spot, (6, 1))
    off, drift = np.full(n, np.nan), np.full(n, np.nan)
    for i in range(n):
        rng = np.random.default_rng([seed, i])
        clock_b = _clock(rng)
        true = nominal + 0.05 * rng.standard_normal((6, 3))
        t_a = t + travel_times(true, cam_a.C) + 1e-4 * rng.standard_normal(6)
        t_b = clock_b.to_own(t + travel_times(true, cam_b.C)) + 1e-4 * rng.standard_normal(6)
        tie = sound_tie(t_a, t_b, travel_times(nominal, cam_a.C), travel_times(nominal, cam_b.C),
                        extra_cov=path_cov(nominal, cam_a.C, cam_b.C, 0.05))
        off[i] = tie.to_b(tie.t_mid) - clock_b.to_own(tie.t_mid)
        drift[i] = (tie.b - clock_b.b) * 1e6
    value = (f"offset {1e3 * _med(np.abs(off)):.3f} ms (95%: {1e3 * _p95(np.abs(off)):.3f}), drift "
             f"{_med(np.abs(drift)):.2f} ppm (95%: {_p95(np.abs(drift)):.2f})")
    ok = _med(np.abs(off)) <= 0.0003 and _med(np.abs(drift)) <= 5.0
    return [
        Row("T11", "sound tie from 6 claps in two groups 60 s apart, positions known to 5 cm (pure function on onset "
            "lists)", value, "offset within 0.3 ms, drift within 5 ppm (medians)", _judge(ok),
            {"offset_ms_median": 1e3 * _med(np.abs(off)), "drift_ppm_median": _med(np.abs(drift))}),
        Row("T12", "pairing clips by UTC with a 2 s wall-clock error", "not built: superseded by "
            "`python -m secondcam.hometest` (the lead's update)", "none", "REPORT", {}, "NOT BUILT"),
        Row("T13", "an unpaired clip is reported, exit code 0", "not built: superseded by "
            "`python -m secondcam.hometest` (the lead's update)", "none", "REPORT", {}, "NOT BUILT"),
    ]


# ---------------------------------------------------------------- T3, T4, T5: the wrist path and the clock

def wrist_trials(swing: Swing, cam_a: Camera, cam_b: Camera, n: int, seed: int, tie_sd: float = 0.002,
                 fit_readout: float | None = None) -> dict[str, np.ndarray]:
    """n MOCK swings filmed with 2 px noise: wrist error at contact (m), its z score, and the clock offset's error."""
    cfg = SimSetup(joint_noise=TWO_PX)
    tc = swing.tc
    truth = swing.joint_pos(R_WRIST, tc)[0]
    err, z, d_err = np.full((n, 3), np.nan), np.full((n, 3), np.nan), np.full(n, np.nan)
    for i in range(n):
        rng = np.random.default_rng([seed, i])
        clock_b = _clock(rng)
        e = float(rng.normal(0.0, tie_sd))  # the sound tie puts B's clock this late
        raw_a, _ = film(swing, cam_a, Clock(), cfg, rng, racket=False, ball=False)
        raw_b, _ = film(swing, cam_b, clock_b, cfg, rng, racket=False, ball=False)
        views = track_views(raw_a, raw_b, [str(R_WRIST)], (clock_b.a + e, clock_b.b), readout_a=fit_readout,
                            readout_b=fit_readout)
        try:
            fit = fit_track(views, tc + cfg.window[0], tc + cfg.window[1], TWO_PX, delta_prior=(0.0, tie_sd))
        except (TwoViewError, np.linalg.LinAlgError):
            continue
        at = np.array([tc])
        err[i] = fit.position(at)[0] - truth
        z[i] = err[i] / np.sqrt(np.diag(fit.position_cov(at)[0]))
        d_err[i] = fit.delta + e / clock_b.b
    return {"err": err, "z": z, "delta_err": d_err}


def check_wrist(n: int = 240, seed: int = 3) -> list[Row]:
    speeds = (8.0, 10.0, 13.0)
    runs, cross = [], 0.0
    for k, v in enumerate(speeds):
        _, swing, cam_a, cam_b = rig(wrist_speed=v)
        cross = crossing_angle_deg(cam_a, cam_b, swing.joint_pos(R_WRIST, swing.tc)[0])
        runs.append(wrist_trials(swing, cam_a, cam_b, n // len(speeds), seed + k))
    med = [1e3 * _med(np.abs(r["delta_err"])) for r in runs]
    rows = [Row("T3", "motion refinement of the clock offset (sound tie sd 2 ms, 2 px, 240 + 240 fps), wrist at 8, 10 "
                "and 13 m/s", " / ".join(f"{m:.2f}" for m in med) + " ms (medians); 95%: "
                + " / ".join(f"{1e3 * _p95(np.abs(r['delta_err'])):.2f}" for r in runs) + " ms",
                "<= 0.5 ms (median) at every speed", _judge(max(med) <= 0.5),
                {f"median_ms_at_{v:.0f}": m for v, m in zip(speeds, med)})]
    err = np.concatenate([r["err"] for r in runs])
    z = np.concatenate([r["z"] for r in runs])
    dist = 100 * np.linalg.norm(err, axis=1)
    zsd = np.nanstd(z, axis=0)
    rows.append(Row("T4", f"wrist position at contact, 2 px, 240 + 240 fps, sight lines crossing at {cross:.0f} deg",
                    f"{_med(dist):.2f} cm (95%: {_p95(dist):.2f}); sd of z across, up, along the court: "
                    + ", ".join(f"{s:.2f}" for s in zsd), "<= 1.5 cm (median), sd of z in [0.8, 1.3]",
                    _judge(_med(dist) <= 1.5 and bool(np.all((zsd >= 0.8) & (zsd <= 1.3)))),
                    {"median_cm": _med(dist), "p95_cm": _p95(dist), "z_sd_x": zsd[0], "z_sd_y": zsd[1],
                     "z_sd_z": zsd[2]}))
    _, swing, cam_a, cam_b = rig(EDGE)
    cross = crossing_angle_deg(cam_a, cam_b, swing.joint_pos(R_WRIST, swing.tc)[0])
    r = wrist_trials(swing, cam_a, cam_b, n, seed + 20)
    dist, zsd = 100 * np.linalg.norm(r["err"], axis=1), np.nanstd(r["z"], axis=0)
    rows.append(Row("T4.50", f"the same where the sight lines cross at {cross:.0f} deg, the edge of the bar's range "
                    "(second camera on the backhand side wall, 6.5 m from the front wall; wrist 10 m/s)",
                    f"{_med(dist):.2f} cm (95%: {_p95(dist):.2f}); sd of z: " + ", ".join(f"{q:.2f}" for q in zsd),
                    "<= 1.5 cm (median), sd of z in [0.8, 1.3]",
                    _judge(_med(dist) <= 1.5 and bool(np.all((zsd >= 0.8) & (zsd <= 1.3)))),
                    {"median_cm": _med(dist), "p95_cm": _p95(dist), "z_sd_x": zsd[0], "z_sd_y": zsd[1],
                     "z_sd_z": zsd[2], "crossing_deg": cross}))
    for fps in (120.0, 60.0):
        _, swing, cam_a, cam_b = rig(fps_b=fps)
        r = wrist_trials(swing, cam_a, cam_b, max(n // 3, 10), seed + 10)
        dist = 100 * np.linalg.norm(r["err"], axis=1)
        zsd = np.nanstd(r["z"], axis=0)
        rows.append(Row(f"T4.{fps:.0f}", f"the same with the second camera at {fps:.0f} fps (wrist 10 m/s)",
                        f"{_med(dist):.2f} cm (95%: {_p95(dist):.2f}); sd of z: " + ", ".join(f"{s:.2f}" for s in zsd)
                        + f"; clock {1e3 * _med(np.abs(r['delta_err'])):.2f} ms (median)", "none", "REPORT",
                        {"median_cm": _med(dist), "p95_cm": _p95(dist), "z_sd_z": zsd[2],
                         "clock_ms_median": 1e3 * _med(np.abs(r["delta_err"]))}))
    return rows


def check_rolling_shutter(n: int = 100, seed: int = 5) -> list[Row]:
    _, swing, a0, b0 = rig(readout_s=0.0)
    a5, b5 = replace(a0, readout_s=0.005), replace(b0, readout_s=0.005)

    def rms(r: dict[str, np.ndarray]) -> float:
        d = np.linalg.norm(r["err"], axis=1)
        return float(100 * np.sqrt(np.nanmean(d ** 2)))

    glob = rms(wrist_trials(swing, a0, b0, n, seed))
    ignore = rms(wrist_trials(swing, a5, b5, n, seed, fit_readout=0.0))
    model = rms(wrist_trials(swing, a5, b5, n, seed))
    removed = (ignore - model) / max(ignore - glob, 1e-9)
    return [Row("T5", "rolling shutter, 5 ms readout: share of the extra wrist error that modelling it removes",
                f"{100 * removed:.0f}% (rms wrist error: no rolling shutter {glob:.2f} cm, ignored {ignore:.2f} cm, "
                f"modelled {model:.2f} cm)", ">= 80%", _judge(removed >= 0.8),
                {"removed_share": removed, "rms_cm_global": glob, "rms_cm_ignored": ignore, "rms_cm_modelled": model})]


# ---------------------------------------------------------------- T6: the placement tool against Monte Carlo

def placement_ratios(position: tuple[float, float, float], n: int, seed: int,
                     fps_b: float = 240.0) -> dict[str, object]:
    """Predicted sd over Monte Carlo sd of each headline number, for one second-camera position."""
    scene, swing, cam_a, cam_b = rig(position, fps_b=fps_b)
    tie_sd = predicted_tie_sd(cam_a, cam_b, np.asarray(scene.contact, float), swing.tc)
    _, pred = propagate(swing, cam_a, cam_b, scene.setup, tie_sd)
    mc = run_trials(swing, cam_a, cam_b, scene.setup, n, seed)
    got = {k: spread(mc["err"][k]) for k in QUANTITIES}
    return {"ratio": {k: pred[k] / got[k] for k in QUANTITIES}, "predicted": {k: pred[k] for k in QUANTITIES},
            "monte_carlo": got, "z_sd": {k: spread(mc["z"][k]) for k in QUANTITIES}, "failed": mc["failed"],
            "clock_ratio": pred["delta_s"] / spread(mc["delta_err_s"]), "ms_per_trial": mc["ms_per_trial"]}


def check_placement(n: int = 150, seed: int = 7, placements: tuple = PLACEMENTS) -> list[Row]:
    rows, worst = [], 0.0
    names = ("hand-z", "tilt", "l/r", "elev", "dir")
    for k, (name, pos) in enumerate(placements):
        r = placement_ratios(pos, n, seed)
        ratios = [r["ratio"][q] for q in QUANTITIES]
        worst = max(worst, max(abs(x - 1.0) for x in ratios))
        zs = [r["z_sd"][q] for q in QUANTITIES]
        value = ("predicted / Monte Carlo sd: " + ", ".join(f"{nm} {x:.2f}" for nm, x in zip(names, ratios))
                 + f"; sd of z {min(zs):.2f} to {max(zs):.2f}; clock {r['clock_ratio']:.2f}; {r['failed']} failed fits")
        nums = {f"ratio_{q}": x for q, x in zip(QUANTITIES, ratios)}
        nums.update({f"predicted_{q}": r["predicted"][q] for q in QUANTITIES})
        nums.update({f"monte_carlo_{q}": r["monte_carlo"][q] for q in QUANTITIES})
        rows.append(Row(f"T6.{k + 1}", f"placement tool against {n} simulated swings: {name}", value,
                        "every ratio in [0.75, 1.25]", _judge(all(0.75 <= x <= 1.25 for x in ratios)), nums))
    rows.append(Row("T6", f"placement tool: worst disagreement with Monte Carlo over {len(placements)} placements",
                    f"{100 * worst:.0f}%", "<= 25%", _judge(worst <= 0.25), {"worst": worst}))
    return rows


# ---------------------------------------------------------------- T7: the ball

def ball_trials(swing: Swing, cam_a: Camera, cam_b: Camera, n: int, seed: int, views: str = "both",
                contact_sd: float = 0.02) -> dict[str, np.ndarray]:
    """n MOCK flights with 2 px noise and 30% of detections missing: launch angle errors (deg) and stated sd."""
    cfg = SimSetup(ball_noise=TWO_PX, p_miss_ball=0.30)
    tr = swing.truth()
    out = {k: np.full(n, np.nan) for k in ("elev", "dir", "elev_sd", "dir_sd")}
    for i in range(n):
        rng = np.random.default_rng([seed, i])
        clock_b = _clock(rng)
        e = float(rng.normal(0.0, CLOCK_AFTER_MOTION_S))
        raw_a, _ = film(swing, cam_a, Clock(), cfg, rng, joints=(), racket=False)
        raw_b, _ = film(swing, cam_b, clock_b, cfg, rng, joints=(), racket=False)
        vs = track_views(raw_a if views != "b" else None, raw_b if views != "a" else None, ["ball"],
                         (clock_b.a + e, clock_b.b))
        prior = None
        if views != "both":
            prior = (np.asarray(swing.spec.contact, float) + contact_sd * rng.standard_normal(3), contact_sd)
        try:
            fit = fit_ball(vs, swing.tc, TWO_PX, delta_prior=None if views == "a" else (0.0, CLOCK_AFTER_MOTION_S),
                           contact_prior=prior)
        except (TwoViewError, np.linalg.LinAlgError):
            continue
        b = fit.launch()
        out["elev"][i], out["dir"][i] = b["elev_deg"] - tr["launch_elev_deg"], b["dir_deg"] - tr["launch_dir_deg"]
        out["elev_sd"][i], out["dir_sd"][i] = b["elev_sd_deg"], b["dir_sd_deg"]
    return out


def check_ball(n: int = 200, seed: int = 8) -> list[Row]:
    _, swing, cam_a, cam_b = rig()
    r = ball_trials(swing, cam_a, cam_b, n, seed)
    el, di = _med(np.abs(r["elev"])), _med(np.abs(r["dir"]))
    rows = [Row("T7", "ball launch from two views, 2 px, 30% of detections missing",
                f"elevation {el:.3f} deg (95%: {_p95(np.abs(r['elev'])):.3f}), direction {di:.3f} deg (95%: "
                f"{_p95(np.abs(r['dir'])):.3f}); sd of z {np.nanstd(r['elev'] / r['elev_sd']):.2f}, "
                f"{np.nanstd(r['dir'] / r['dir_sd']):.2f}", "elevation and direction within 0.5 deg (medians)",
                _judge(el <= 0.5 and di <= 0.5), {"elev_deg_median": el, "dir_deg_median": di})]
    for which, name in (("a", "the phone alone"), ("b", "the second camera alone")):
        r = ball_trials(swing, cam_a, cam_b, max(n // 2, 10), seed + 1, which)
        rows.append(Row(f"T7.{which}", f"ball launch from {name} plus a contact point known to 2 cm (flagged weaker)",
                        f"sd of error: elevation {np.nanstd(r['elev']):.2f} deg, direction {np.nanstd(r['dir']):.2f} "
                        f"deg (stated: {_med(r['elev_sd']):.2f}, {_med(r['dir_sd']):.2f})", "none", "REPORT",
                        {"elev_sd_deg": float(np.nanstd(r["elev"])), "dir_sd_deg": float(np.nanstd(r["dir"]))}))
    return rows


# ---------------------------------------------------------------- T8: the racket face

def face_trials(swing: Swing, cam_a: Camera, cam_b: Camera, n: int, seed: int,
                views: str = "both") -> dict[str, np.ndarray]:
    """n MOCK swings: error of the racket face's tilt and left or right angle at contact (deg), and the stated sd.

    From one camera the fit starts near the truth (5 degrees and 2 cm off): four points on a plane seen by one
    lens also fit a mirror-image pose, and telling the two apart is not what this measures.
    """
    cfg = SimSetup()
    tc, tr = swing.tc, swing.truth()
    t0, t1 = tc + cfg.hoop_window[0], tc + cfg.hoop_window[1]
    near = truth_pose_start(swing, cfg)
    out = {k: np.full(n, np.nan) for k in ("tilt", "lr", "tilt_sd", "lr_sd")}
    for i in range(n):
        rng = np.random.default_rng([seed, i])
        clock_b = _clock(rng)
        e = float(rng.normal(0.0, CLOCK_AFTER_MOTION_S))
        raw_a, _ = film(swing, cam_a, Clock(), cfg, rng, joints=(), ball=False)
        raw_b, _ = film(swing, cam_b, clock_b, cfg, rng, joints=(), ball=False)
        vs = track_views(raw_a if views != "b" else None, raw_b if views != "a" else None, HOOP_NAMES,
                         (clock_b.a + e, clock_b.b))
        start = None
        if views != "both":
            start = (near[0] + 0.02 * rng.standard_normal(3), near[1],
                     near[2] @ so3_exp(np.radians(5.0) * rng.standard_normal((1, 3)))[0])
        try:
            fit = fit_rigid(vs, swing.model_points, t0, t1, cfg.hoop_noise, start=start,
                            delta_prior=None if views == "a" else (0.0, CLOCK_AFTER_MOTION_S))
        except (TwoViewError, np.linalg.LinAlgError):
            continue
        f = fit.face(tc)
        out["tilt"][i], out["lr"][i] = f["tilt_deg"] - tr["face_tilt_deg"], f["lr_deg"] - tr["face_lr_deg"]
        out["tilt_sd"][i], out["lr_sd"][i] = f["tilt_sd_deg"], f["lr_sd_deg"]
    return out


def check_face(n: int = 400, seed: int = 9) -> list[Row]:
    rows, worst, vals = [], 0.0, []
    for k, (tilt, lr) in enumerate(((6.0, 2.0), (-8.0, 12.0))):
        _, swing, cam_a, cam_b = rig(face_tilt_deg=tilt, face_lr_deg=lr)
        r = face_trials(swing, cam_a, cam_b, n, seed + k)
        bias = (_med(r["tilt"]), _med(r["lr"]))
        worst = max(worst, abs(bias[0]), abs(bias[1]))
        vals.append(f"planted {tilt:+.0f}, {lr:+.0f} deg: median error {bias[0]:+.2f}, {bias[1]:+.2f} deg")
    rows.append(Row("T8", "racket face from the hoop's four points, both cameras: planted tilt and left or right "
                    "angle recovered", "; ".join(vals), "median error within 0.5 deg (this build's reading of "
                    "\"recovered\")", _judge(worst <= 0.5), {"worst_median_error_deg": worst}))
    _, swing, cam_a, cam_b = rig()
    for which, name in (("a", "back camera (phone) alone"), ("b", "front-side camera alone"), ("both", "both")):
        m = max(n // 5, 6)
        r = face_trials(swing, cam_a, cam_b, m, seed + 5, which)
        done = int(np.isfinite(r["tilt"]).sum())
        rows.append(Row(f"T8.{which}", f"racket face, sd of one swing's error: {name}",
                        f"tilt {np.nanstd(r['tilt']):.2f} deg, left or right {np.nanstd(r['lr']):.2f} deg (stated: "
                        f"{_med(r['tilt_sd']):.2f}, {_med(r['lr_sd']):.2f}); {done} of {m} fits", "none", "REPORT",
                        {"tilt_sd_deg": float(np.nanstd(r["tilt"])), "lr_sd_deg": float(np.nanstd(r["lr"])),
                         "stated_tilt_sd_deg": _med(r["tilt_sd"]), "stated_lr_sd_deg": _med(r["lr_sd"]), "fits": done}))
    return rows


# ---------------------------------------------------------------- T9, T10: the hand-off and the speed

def check_handoff(seed: int = 12) -> list[Row]:
    _, swing, _, _ = rig()
    rng = np.random.default_rng(seed)
    times = np.linspace(swing.tc - 0.25, swing.tc + 0.15, 40)
    joints = swing.state(times)["joints"]
    A = rng.standard_normal((40 * 33, 3, 3)) * 0.01
    pts = Points3D(times=np.repeat(times, 33), joints=np.tile(np.arange(33), 40), xyz=joints.reshape(-1, 3),
                   cov=A @ A.transpose(0, 2, 1) + 1e-6 * np.eye(3))
    back = to_court_frame(to_swing_frame(pts))
    dx, dc = float(np.max(np.abs(back.xyz - pts.xyz))), float(np.max(np.abs(back.cov - pts.cov)))
    return [Row("T9", "Points3D to the swing files' frame and back (33 joints, 40 times)",
                f"largest change {dx:.1e} m in position, {dc:.1e} m^2 in covariance", "<= 1e-12", _judge(
                    dx <= 1e-12 and dc <= 1e-12), {"max_position_change_m": dx, "max_cov_change_m2": dc})]


def all_joints(seed: int = 13) -> tuple[float, dict[int, object], list[str], Swing]:
    """Solve one MOCK swing from two views with every joint: seconds taken, the fits, the notes, the swing."""
    scene, swing, cam_a, cam_b = rig()
    cfg, rng = scene.setup, np.random.default_rng(seed)
    clock_b = _clock(rng)
    raw_a, _ = film(swing, cam_a, Clock(), cfg, rng, joints=tuple(range(33)))
    raw_b, _ = film(swing, cam_b, clock_b, cfg, rng, joints=tuple(range(33)))
    tie = (clock_b.a + 0.0012, clock_b.b)
    t0 = time.perf_counter()
    sol = solve_swing(raw_a, raw_b, tie, 0.002, swing.tc, cfg)
    fits, notes = solve_joints(raw_a, raw_b, tie, sol.wrist.delta, swing.tc, cfg)
    from_fits(fits, np.linspace(swing.tc - 0.25, swing.tc + 0.15, 97))
    return time.perf_counter() - t0, fits, notes + sol.notes, swing


def check_speed(repeats: int = 3) -> list[Row]:
    runs = [all_joints() for _ in range(repeats)]
    secs = float(np.median([r[0] for r in runs]))
    _, fits, notes, swing = runs[0]
    at = np.array([swing.tc])
    truth = swing.state(at)["joints"][0]
    err = [100 * np.linalg.norm(f.position(at)[0] - truth[j]) for j, f in fits.items()]
    return [Row("T10", "one swing, two views, all joints, the racket and the ball, on one thread",
                f"{secs:.2f} s (median of {repeats}); {len(fits)} of 33 joints solved, median error at contact "
                f"{_med(np.array(err)):.2f} cm; {len(notes)} left out (seen by one camera only)", "<= 5 s",
                _judge(secs <= 5.0), {"seconds": secs, "joints_solved": len(fits)})]


CHECKS = {"T1": check_calibration, "T2": check_sound_tie, "T3": check_wrist, "T4": check_wrist,
          "T5": check_rolling_shutter, "T6": check_placement, "T7": check_ball, "T8": check_face, "T9": check_handoff,
          "T10": check_speed, "T11": check_claps}
