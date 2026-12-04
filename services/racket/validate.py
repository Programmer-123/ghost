"""The racket checks: every pass bar on MOCK swings, and the pre-registered checks on real clicks. Owner: aryan.

    python -m racket.validate --synthetic [--quick] [--json PATH]
    python -m racket.validate --real --session NAME [--json PATH]

One line per check: its id, what it checks, the value measured, the bar, and PASS, FAIL or REPORT. Exit code 1
if any check FAILs. Every number from --synthetic is MOCK (simulated swings, ASSUMED noise levels); nothing here
is MEASURED. --quick runs smaller versions of the same checks (the tests use them); its numbers are noisier and
it is not the record.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
import time
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from racket import ball as ballmod
from racket import contact, io, observe, render, sim, so3, swing, tape
from racket.camera import DEFAULT_FOCAL_PX, Camera
from racket.model import POINT_NAMES, RacketModel, face_angles, hitting_normal
from racket.pose import PoseError, solve_pose

DEG = np.pi / 180.0
LABEL = "MOCK"


@dataclass
class Check:
    id: str
    what: str
    value: str
    bar: str
    status: str  # PASS, FAIL or REPORT
    numbers: dict = field(default_factory=dict)
    label: str = LABEL

    def line(self) -> str:
        return f"{self.id:<4s} {self.status:<6s} {self.what}: {self.value}   [bar: {self.bar}]"

    def as_dict(self) -> dict:
        return {"id": self.id, "what": self.what, "value": self.value, "bar": self.bar, "status": self.status,
                "numbers": self.numbers, "label": self.label, "report_only": True}


def _status(ok: bool) -> str:
    return "PASS" if ok else "FAIL"


# ---- R1: observability ----------------------------------------------------------------------------------------

def check_r1(n: int = 600) -> list[Check]:
    r = observe.check_r1(n=n)
    flat = observe.flat_on(9.5, DEFAULT_FOCAL_PX, 1.0)
    scene = observe.flat_on(observe.SCENE_RANGE_M, DEFAULT_FOCAL_PX, 1.0)
    ok = 0.8 <= r["min"] and r["max"] <= 1.2
    return [
        Check("R1", "Monte Carlo sd / Cramer-Rao sd of face_open and face_side at 30, 45, 60 deg off the normal",
              f"{r['min']:.2f} to {r['max']:.2f} (n = {n} frames each)", "every ratio in 0.80 to 1.20", _status(ok), r),
        Check("R1b", "flat-on: first-order change of the outline with face tilt",
              f"{flat['first_order_sensitivity']:.1e}",
              "at most 1e-6", _status(flat["first_order_sensitivity"] <= 1e-6),
              {"flat_on_9p5m": flat, "flat_on_scene": scene}),
        Check("R1c", "flat-on single-frame Cramer-Rao sd (perspective only, 6 points, 1 px)",
              f"9.5 m: open {flat['sd_open_deg']:.0f}, side {flat['sd_side_deg']:.0f} deg; "
              f"{observe.SCENE_RANGE_M:.2f} m: open {scene['sd_open_deg']:.0f}, side {scene['sd_side_deg']:.0f} deg",
              "REPORT", "REPORT", {"flat_on_9p5m": flat, "flat_on_scene": scene}),
    ]


# ---- R2: one frame, one camera --------------------------------------------------------------------------------

R2_NAMES = ("butt", "throat", "hoop_left", "hoop_right", "tip")
R2_TRUE_WITHIN_DEG = 10.0  # a returned solution "is the true one" when it is within this of the truth


def check_r2(n: int = 400, seed: int = 2) -> list[Check]:
    model = RacketModel()
    pts = model.array(R2_NAMES)
    rng = np.random.default_rng(seed)
    near, pick, among, picked_true = [], [], 0, 0
    for _ in range(n):
        cam, R, t = observe.view_scene(45.0, rng.uniform(0.0, 360.0), 6.0, model=model)
        R = R @ so3.rot_z(rng.uniform(-0.5, 0.5))  # turn the racket in its own plane: the view stays 45 deg off
        t = observe.sim.HITTING_SPOT - R @ model.point("string_centre")
        uv = cam.project(pts @ R.T + t) + rng.normal(0.0, 1.0, (len(pts), 2))
        try:
            first, second = solve_pose(cam, pts, uv)
        except PoseError:
            near.append(180.0)
            pick.append(180.0)
            continue
        e = [float(so3.angle_between(R, s.R)) / DEG for s in (first, second)]
        near.append(min(e))
        pick.append(e[0])
        among += min(e) <= R2_TRUE_WITHIN_DEG
        picked_true += e[0] <= R2_TRUE_WITHIN_DEG
    med = float(np.median(near))
    share = among / n
    nums = {"median_err_true_solution_deg": med, "true_among_both": share, "n": n,
            "median_err_lowest_cost_deg": float(np.median(pick)), "lowest_cost_is_true": picked_true / n}
    return [
        Check("R2", "one frame at 45 deg, 5 points at 1 px, 6 m: orientation error of the true solution (median)",
              f"{med:.2f} deg", "at most 3 deg", _status(med <= 3.0), nums),
        Check("R2b", f"both mirror solutions returned; the true one (within {R2_TRUE_WITHIN_DEG:g} deg) among them",
              f"{100 * share:.1f}% of {n}", "at least 99%", _status(share >= 0.99), nums),
        Check("R2c", "the lower-cost solution alone: how often it is the true one, and its median error",
              f"{100 * picked_true / n:.0f}%, {np.median(pick):.1f} deg", "REPORT", "REPORT", nums),
    ]


# ---- the swing-level runs shared by R3 to R6, R8 and R10 ------------------------------------------------------

@dataclass
class Runs:
    A: sim.SimSession
    B: sim.SimSession
    res: dict


def swing_runs(n_a: int = 30, n_b: int = 16, seed: int = 21) -> Runs:
    """Session A: no clipping, back camera and a second camera. Session B: the gyro clips before contact."""
    A = sim.make_session(seed, n_a, replace(sim.SimConfig(), second_camera=True))
    B = sim.make_session(seed + 1, n_b, replace(sim.SimConfig(), second_camera=True, clip=True))
    da, db = [s.data for s in A.swings], [s.data for s in B.swings]
    res = {
        "A_watch": swing.estimate_session(da, A.model, swing.Config(use_gyro=True, use_points3d=False)),
        "A_cam": swing.estimate_session(da, A.model, swing.Config(use_gyro=False, use_points3d=False)),
        "A_two": swing.estimate_session(da, A.model, swing.Config(use_gyro=False, use_points3d=True)),
        "B_watch": swing.estimate_session(db, B.model, swing.Config(use_gyro=True, use_points3d=False)),
        "B_two": swing.estimate_session(db, B.model, swing.Config(use_gyro=True, use_points3d=True)),
    }
    return Runs(A=A, B=B, res=res)


def face_stats(res: swing.SessionResult, ses: sim.SimSession) -> dict:
    err = np.array([o.face - s.truth.face for o, s in zip(res.readoffs, ses.swings)])
    err[:, 1] = (err[:, 1] + 180.0) % 360.0 - 180.0
    sd = np.array([o.face_sd for o in res.readoffs])
    z = err / sd
    return {"median_abs_open_deg": float(np.median(np.abs(err[:, 0]))),
            "median_abs_side_deg": float(np.median(np.abs(err[:, 1]))),
            "median_sd_open_deg": float(np.median(sd[:, 0])), "median_sd_side_deg": float(np.median(sd[:, 1])),
            "sd_z_open": float(np.std(z[:, 0])), "sd_z_side": float(np.std(z[:, 1])),
            "sd_z_both": float(np.std(z)), "n": len(err), "seconds": float(res.seconds),
            "converged": bool(res.converged), "worst_abs_open_deg": float(np.max(np.abs(err[:, 0])))}


def check_r3(runs: Runs) -> list[Check]:
    cam, wat = face_stats(runs.res["A_cam"], runs.A), face_stats(runs.res["A_watch"], runs.A)
    clipped = [s.truth.clipped_ms for s in runs.A.swings]
    ratio = wat["median_abs_open_deg"] / max(cam["median_abs_open_deg"], 1e-9)
    joint = {k: bool(runs.res[k].joint_converged) for k in ("A_cam", "A_watch")}
    nums = {"camera": cam, "camera_watch": wat, "max_clipped_ms": float(max(clipped)), "joint_converged": joint}
    flags = (f"converged: camera {cam['converged']}, watch {wat['converged']}; joint solve: camera "
             f"{joint['A_cam']}, watch {joint['A_watch']}")
    return [
        Check("R3", "hand-over: median |face_open error| at contact, back camera + watch over back camera alone",
              f"{ratio:.2f} ({wat['median_abs_open_deg']:.2f} / {cam['median_abs_open_deg']:.2f} deg, "
              f"{wat['n']} swings; {flags})", "at most 0.5", _status(ratio <= 0.5), nums),
        Check("R3b", "back camera + watch: sd of z = error / stated sd, face_open",
              f"{wat['sd_z_open']:.2f} (face_side {wat['sd_z_side']:.2f})", "0.8 to 1.3",
              _status(0.8 <= wat["sd_z_open"] <= 1.3), nums),
        Check("R3c", "errors (median |error|): camera alone; camera + watch; camera alone's sd of z",
              f"open {cam['median_abs_open_deg']:.2f} / {wat['median_abs_open_deg']:.2f} deg, side "
              f"{cam['median_abs_side_deg']:.2f} / {wat['median_abs_side_deg']:.2f} deg; camera alone sd of z, "
              f"face_open {cam['sd_z_open']:.2f}", "REPORT", "REPORT", nums),
    ]


def check_r4(runs: Runs) -> list[Check]:
    wat, two = face_stats(runs.res["B_watch"], runs.B), face_stats(runs.res["B_two"], runs.B)
    truth_clip = np.array([s.truth.clipped_ms for s in runs.B.swings])
    flagged = np.array([o.clipped for o in runs.res["B_watch"].readoffs])
    frac = np.array([o.clipped_fraction_50ms for o in runs.res["B_watch"].readoffs])
    should = truth_clip > 0
    flag_ok = bool(np.all(flagged[should])) and bool(should.any())
    sd_clear = face_stats(runs.res["A_watch"], runs.A)["median_sd_open_deg"]
    nums = {"watch": wat, "watch_second_camera": two, "truth_clipped_ms": truth_clip.tolist(),
            "flagged": flagged.tolist(), "clipped_fraction_50ms": frac.tolist(), "sd_open_unclipped_deg": sd_clear}
    return [
        Check("R4", "clipped gyro before contact: every clipped swing flagged",
              f"{int(flagged[should].sum())} of {int(should.sum())} flagged (clipped for a median "
              f"{np.median(truth_clip[should]) if should.any() else 0:.0f} ms of the last 50)",
              "all", _status(flag_ok), nums),
        Check("R4b", "clipped: sd of z for face_open (stated sd grows to stay calibrated)",
              f"{wat['sd_z_open']:.2f} (stated sd {wat['median_sd_open_deg']:.2f} deg, unclipped {sd_clear:.2f})",
              "0.8 to 1.4", _status(0.8 <= wat["sd_z_open"] <= 1.4), nums),
        Check("R4c", "clipped: median |face_open error| without and with a second camera",
              f"{wat['median_abs_open_deg']:.2f} / {two['median_abs_open_deg']:.2f} deg (sd z with second camera "
              f"{two['sd_z_open']:.2f})", "REPORT", "REPORT", nums),
    ]


def check_r5(runs: Runs) -> list[Check]:
    res = runs.res["A_watch"]
    tc = sim.truth_consts(runs.A.truth, res.consts.M0)
    m_err = float(so3.angle_between(res.consts.M(), tc["M"])) / DEG
    g_err = float(so3.angle_between(res.consts.G, tc["G"])) / DEG
    n = len(res.readoffs)
    hand = []
    for h, s in zip(res.hits, runs.A.swings):
        F, x = sim.truth_knots(s.truth, h.t, h.kc, res.consts.M0)
        Wt = so3.exp(np.array([0.0, x[h.kc, 9], x[h.kc, 10]])) @ tc["G"]
        We = so3.exp(np.array([0.0, h.x[h.kc, 9], h.x[h.kc, 10]])) @ res.consts.G
        hand.append(float(so3.angle_between(Wt, We)) / DEG)
    hand_err = float(np.median(hand))
    nums = {"hand_to_racket_err_deg": hand_err, "mount_err_deg": m_err, "grip_err_deg": g_err, "n": n,
            "mount_sd_deg": float(np.degrees(
        np.sqrt(np.trace(res.cov_consts[3:5, 3:5])))), "grip_sd_deg": float(np.degrees(
            np.sqrt(np.trace(res.cov_consts[0:3, 0:3])))), "joint_converged": res.joint_converged,
            "converged": res.converged}
    flags = f"converged {bool(res.converged)}, joint solve converged {bool(res.joint_converged)}"
    return [
        Check("R5", f"session constants from {n} swings: mounting rotation error", f"{m_err:.2f} deg ({flags})",
              "at most 5 deg", _status(m_err <= 5.0), nums),
        Check("R5b", f"session constants from {n} swings: grip rotation error", f"{g_err:.2f} deg (stated sd "
              f"{nums['grip_sd_deg']:.1f} deg)", "at most 3 deg", _status(g_err <= 3.0), nums),
        Check("R5c", "hand-to-racket turn at contact, W(w) G, the part of the grip the face angle depends on",
              f"{hand_err:.2f} deg off (median over swings)", "REPORT", "REPORT", nums),
    ]


def check_r6(runs: Runs) -> list[Check]:
    two = face_stats(runs.res["A_two"], runs.A)
    ok = 0.8 <= two["sd_z_open"] <= 1.3 and 0.8 <= two["sd_z_side"] <= 1.3
    return [
        Check("R6", "two cameras, tape at 1 px (no watch): sd of z, face_open and face_side",
              f"{two['sd_z_open']:.2f} and {two['sd_z_side']:.2f}", "each 0.8 to 1.3 (bar of R3)", _status(ok),
              {"two_cameras": two}),
        Check("R6b", "two cameras: stated sd and median |error|",
              f"sd open {two['median_sd_open_deg']:.2f}, side {two['median_sd_side_deg']:.2f} deg; error open "
              f"{two['median_abs_open_deg']:.2f}, side {two['median_abs_side_deg']:.2f} deg", "REPORT", "REPORT",
              {"two_cameras": two}),
    ]


# ---- R7: the ball labels the face -----------------------------------------------------------------------------

PLANTED_ZERO_DEG = 4.0  # ASSUMED offset planted between the estimator's face_open and the true one


def check_r7(n_hits: int = 60, seed: int = 31, est_sd_deg: float = 1.2, v_head_sd: float = 0.5) -> list[Check]:
    ses = sim.make_session(seed, n_hits)
    rng = np.random.default_rng(seed + 100)
    ang, bias = [], {"k +30%": [], "k -30%": [], "e +30%": [], "e -30%": []}
    x, y, roll, blocks, truth_open = [], [], [], [], []
    for s in ses.swings:
        tr = s.truth
        launch = s.data.ball.launch  # 0.5 deg of launch-angle noise and 1% of speed noise, from the simulator
        n_true = hitting_normal(tr.R_c[:, 2])
        n_imp = ballmod.implied_normal(launch, tr.v_cp, tr.v_in)
        ang.append(float(np.degrees(np.arccos(np.clip(n_true @ n_imp, -1.0, 1.0)))))
        base = face_angles(ballmod.implied_normal(tr.launch, tr.v_cp, tr.v_in))
        for key, imp in (("k +30%", ballmod.Impact(k=1.3 * ballmod.K_TANGENT)),
                         ("k -30%", ballmod.Impact(k=0.7 * ballmod.K_TANGENT)),
                         ("e +30%", ballmod.Impact(e=1.3 * ballmod.E_APPARENT)),
                         ("e -30%", ballmod.Impact(e=0.7 * ballmod.E_APPARENT))):
            bias[key].append(face_angles(ballmod.implied_normal(tr.launch, tr.v_cp, tr.v_in, imp)) - base)
        # the session calibration: the estimator's angle (planted zero + its stated noise) against the ball's
        v_est = tr.v_cp + rng.normal(0.0, v_head_sd, 3)
        y.append(face_angles(ballmod.implied_normal(launch, v_est, None))[0])  # the fed ball's speed is unknown
        x.append(tr.face[0] + PLANTED_ZERO_DEG + rng.normal(0.0, est_sd_deg))
        roll.append(tr.forearm_roll_deg)
        blocks.append(s.data.block)
        truth_open.append(tr.face[0])
    x, y, roll, blocks, truth_open = map(np.asarray, (x, y, roll, blocks, truth_open))
    _, fits = ballmod.held_out(x, y, blocks, fit_gain=True)
    rec = []
    for b, cal in zip(np.unique(blocks), fits):
        xt = x[blocks == b]
        rec.append(float(np.mean(xt - cal.apply(xt))))
    rec = np.array(rec)
    worst = float(np.max(np.abs(rec - PLANTED_ZERO_DEG)))
    est_cal, _ = ballmod.held_out(x, y, blocks, fit_gain=True)
    roll_cal, _ = ballmod.held_out(roll, y, blocks, fit_gain=True)
    rms = lambda a: float(np.sqrt(np.mean(a ** 2)))  # noqa: E731
    med_bias = {k: [float(np.median(np.abs(np.array(v)[:, 0]))), float(np.median(np.abs(np.array(v)[:, 1])))]
                for k, v in bias.items()}
    nums = {"median_normal_err_deg": float(np.median(ang)), "n": n_hits, "bias_open_side_deg": med_bias,
            "recovered_zero_by_block_deg": rec.tolist(), "planted_zero_deg": PLANTED_ZERO_DEG,
            "heldout_rms_estimator_deg": rms(est_cal - truth_open), "heldout_rms_roll_deg": rms(roll_cal - truth_open),
            "assumed": {"estimator_sd_deg": est_sd_deg, "racket_velocity_sd_ms": v_head_sd,
                        "incoming_ball": "default used, truth varies by 1 m/s per axis"}}
    k_worst = max(med_bias["k +30%"][0], med_bias["k -30%"][0])
    return [
        Check("R7", "ball-implied face normal with the planted impact, 0.5 deg launch noise, using the true racket "
              "velocity and incoming ball (median angle)",
              f"{np.median(ang):.2f} deg ({n_hits} hits)", "at most 1 deg", _status(float(np.median(ang)) <= 1.0),
              nums),
        Check("R7b", "bias of the ball-implied face if k or e is 30% wrong (median |bias| open, side)",
              "; ".join(f"{k}: {v[0]:.2f}, {v[1]:.2f}" for k, v in med_bias.items()) + " deg", "REPORT", "REPORT",
              nums),
        Check("R7c", f"session calibration recovers a planted {PLANTED_ZERO_DEG:g} deg zero, blocks held out (worst "
              "block); the estimator's angles are simulated estimator noise at its stated sd, not a solve",
              f"{worst:.2f} deg off ({len(rec)} blocks, {n_hits} hits)", "at most 1 deg",
              _status(worst <= 1.0), nums),
        Check("R7d", "held-out rms error of face_open: calibrated estimator vs calibrated plain forearm_roll_deg; the "
              "estimator's angles are simulated estimator noise at its stated sd, not a solve",
              f"{nums['heldout_rms_estimator_deg']:.2f} vs {nums['heldout_rms_roll_deg']:.2f} deg (k off 30% would "
              f"add a shared {k_worst:.1f} deg)", "REPORT", "REPORT", nums),
    ]


# ---- R8: contact point ----------------------------------------------------------------------------------------

def check_r8(runs: Runs) -> list[Check]:
    res, ses = runs.res["A_watch"], runs.A
    err, v_cam, var_cam, v_true, steps, imps, blocks = [], [], [], [], [], [], []
    for o, s in zip(res.readoffs, ses.swings):
        try:
            cp = contact.camera_contact_point(s.data.ball, o, s.data.camera, s.data.t_contact)
        except contact.ContactError:
            continue
        err.append(float(np.linalg.norm(cp.uv - s.truth.uv)))
        v_cam.append(cp.uv[1])
        var_cam.append(cp.cov[1, 1])
        v_true.append(s.truth.uv[1])
        st, _ = contact.roll_step(s.data.gyro, s.data.t_contact, o.clock_offset)
        steps.append(st)
        imps.append(contact.impulse(s.data.ball.launch, hitting_normal(o.R[:, 2])))
        blocks.append(s.data.block)
    err, v_cam, var_cam, v_true = map(np.asarray, (err, v_cam, var_cam, v_true))
    med = float(np.median(err))
    est, resid_sd = contact.watch_v(np.asarray(steps), np.asarray(imps), v_cam, np.asarray(blocks))
    var_watch = max(resid_sd ** 2 - float(np.median(var_cam)), 1e-8)
    fused = contact.fuse(v_cam, var_cam, est, var_watch)
    e_cam, e_watch, e_fused = (float(np.nanmedian(np.abs(a - v_true))) for a in (v_cam, est, fused))
    n_watch = int(np.sum(np.isfinite(est)))
    nums = {"median_err_m": med, "n": len(err), "median_abs_v_err_camera_m": e_cam, "median_abs_v_err_watch_m": e_watch,
            "median_abs_v_err_fused_m": e_fused, "watch_only_sd_m": float(np.sqrt(var_watch)),
            "truth_v_sd_m": float(np.std(v_true)), "hits_with_watch_value": n_watch}
    return [
        Check("R8", "contact point from the back camera at 1 px (median distance)",
              f"{100 * med:.2f} cm ({len(err)} hits)",
              "at most 1.5 cm", _status(med <= 0.015), nums),
        Check("R8b", "the watch: sd of its own v, and median |v error| camera / watch / both",
              f"watch sd {100 * np.sqrt(var_watch):.1f} cm (the hits spread {100 * np.std(v_true):.1f} cm); "
              f"{100 * e_cam:.2f} / {100 * e_watch:.2f} ({n_watch} hits) / {100 * e_fused:.2f} cm; adding the watch "
              f"{'lowers' if e_fused < e_cam else 'does not lower'} the error", "REPORT", "REPORT", nums),
    ]


# ---- R9: the tape detector ------------------------------------------------------------------------------------

FOUND_WITHIN_PX = 4.0


def check_r9(n_frames: int = 120, seed: int = 9) -> list[Check]:
    rng = np.random.default_rng(seed)
    found, total, errs, false_seen, hidden_total = 0, 0, [], 0, 0
    by_blur = {}
    for i in range(n_frames):
        blur = float(rng.uniform(0.0, 12.0))
        hide = int(rng.integers(0, 3)) if i % 4 == 0 else None
        fr = render.tape_frame(rng, blur_px=blur, hide=hide)
        pred = fr.centres + rng.normal(0.0, 6.0, fr.centres.shape)
        xy, _, seen = tape.detect(fr.image, render.TAPE_RGB, pred)
        for k in range(len(fr.centres)):
            if fr.hidden[k]:
                hidden_total += 1
                false_seen += bool(seen[k])
                continue
            total += 1
            d = float(np.linalg.norm(xy[k] - fr.centres[k])) if seen[k] else np.inf
            ok = d <= FOUND_WITHIN_PX
            found += ok
            if ok:
                errs.append(d)
            bucket = by_blur.setdefault(int(blur // 4) * 4, [0, 0])
            bucket[0] += ok
            bucket[1] += 1
    share, med = found / max(total, 1), float(np.median(errs)) if errs else float("inf")
    nums = {"found_share": share, "median_err_px": med, "markers": total, "hidden_markers": hidden_total,
            "hidden_reported_seen": false_seen, "found_by_blur_px": {f"{k}-{k + 4}": v[0] / v[1]
                                                                     for k, v in sorted(by_blur.items())}}
    return [
        Check("R9", f"tape detector, blur 0 to 12 px, noise, one distractor: markers found (within "
              f"{FOUND_WITHIN_PX:g} px)", f"{100 * share:.1f}% of {total}", "at least 95%", _status(share >= 0.95),
              nums),
        Check("R9b", "tape detector: median centre error of the found markers", f"{med:.2f} px", "at most 1.5 px",
              _status(med <= 1.5), nums),
        Check("R9c", "hidden markers wrongly reported seen; A3 (no markers, analysis by synthesis)",
              f"{false_seen} of {hidden_total}; A3 not built", "REPORT", "REPORT", nums),
    ]


# ---- R10 and R11 ----------------------------------------------------------------------------------------------

def check_r10(runs: Runs) -> list[Check]:
    res = runs.res["A_watch"]
    t0 = time.perf_counter()
    swing.estimate_hit(runs.A.swings[0].data, res, runs.A.model)
    one = time.perf_counter() - t0
    n = len(res.readoffs)
    per30 = res.seconds * 30.0 / n
    return [
        Check("R10", "one hit solved with the session's constants held", f"{one:.2f} s", "at most 2 s",
              _status(one <= 2.0), {"seconds": one}),
        Check("R10b", "30 hits with shared constants (back camera + watch)",
              f"{per30:.1f} s ({res.seconds:.1f} s for {n})", "at most 60 s", _status(per30 <= 60.0),
              {"seconds": res.seconds, "n": n}),
    ]


def check_r11() -> list[Check]:
    from racket import labelpage

    with tempfile.TemporaryDirectory() as tmp:
        out = labelpage.self_check(Path(tmp))
    ok = all(out.values())
    return [Check("R11", "label page: builds from made-up frames, saves each click at once, survives a reload, "
                  "--score runs", ", ".join(f"{k} {'yes' if v else 'NO'}" for k, v in out.items()), "all yes",
                  _status(ok), out)]


def rehearse_v1(n_swings: int = 12, seed: int = 41, click_px: float = 3.0) -> list[Check]:
    """Pre-registered check V1 rehearsed on MOCK clicks: true racket points at 20, 10, 5 and 0 frames before
    contact, with click noise, and the simulated gyro on the video clock (its sync error left in)."""
    from racket.labelpage import FRAME_OFFSETS

    ses = sim.make_session(seed, n_swings)
    rng = np.random.default_rng(seed + 7)
    names = ("butt", "throat", "hoop_left", "tip", "hoop_right")
    pairs = []
    for s in ses.swings:
        cam, tr = s.data.camera, s.truth
        frames = {}
        for off in FRAME_OFFSETS:
            R, butt = tr.racket(np.array([off / cam.fps - 1e-6]))
            uv = cam.project(ses.model.array(names) @ R[0].T + butt[0]) + rng.normal(0.0, click_px, (len(names), 2))
            frames[off] = {n: uv[i].tolist() for i, n in enumerate(names)}
        tc = s.data.t_contact
        pairs += carry_check(frames, s.data.gyro, lambda f, tc=tc: tc + f / cam.fps, tc)
    n = len(pairs)
    wins = sum(p["err_gyro_deg"] < p["err_line_deg"] for p in pairs)
    med_g = float(np.median([p["err_gyro_deg"] for p in pairs])) if pairs else float("nan")
    med_l = float(np.median([p["err_line_deg"] for p in pairs])) if pairs else float("nan")
    return [Check("V1m", f"pre-registered check V1 rehearsed on MOCK clicks ({click_px:g} px): gyro carry beats "
                  "the straight line", f"{wins} of {n} pairs ({100 * wins / max(n, 1):.0f}%); median error "
                  f"{med_g:.1f} vs {med_l:.1f} deg", "REPORT (the real bar is 70%)", "REPORT",
                  {"pairs": pairs, "click_px": click_px})]


# ---- the whole table --------------------------------------------------------------------------------------------

def run_synthetic(quick: bool = False, log=None) -> list[Check]:
    log = log or (lambda s: None)
    checks: list[Check] = []
    t0 = time.perf_counter()
    checks += check_r1(n=150 if quick else 600)
    checks += check_r2(n=120 if quick else 400)
    log(f"  R1, R2 done ({time.perf_counter() - t0:.0f} s)")
    runs = swing_runs(*((8, 6) if quick else (30, 16)))
    log(f"  swing runs done ({time.perf_counter() - t0:.0f} s)")
    checks += check_r3(runs) + check_r4(runs) + check_r5(runs) + check_r6(runs)
    est_sd = face_stats(runs.res["A_watch"], runs.A)["median_sd_open_deg"]
    checks += check_r7(n_hits=60, est_sd_deg=est_sd)
    checks += check_r8(runs)
    checks += check_r9(n_frames=40 if quick else 120)
    checks += check_r10(runs) + check_r11()
    checks += rehearse_v1(n_swings=6 if quick else 12)
    log(f"  all done ({time.perf_counter() - t0:.0f} s)")
    return checks


# ---- real clicks ------------------------------------------------------------------------------------------------

def _shaft_angle(xy: dict[str, list]) -> float | None:
    """The image angle (radians) of the shaft from the clicked points: butt or throat to the tip."""
    tip = xy.get("tip")
    low = xy.get("butt") or xy.get("throat")
    if tip is None or low is None:
        return None
    return float(np.arctan2(tip[1] - low[1], tip[0] - low[0]))


def _wrap(a: float) -> float:
    return float((a + np.pi) % (2 * np.pi) - np.pi)


def carry_check(frames: dict[int, dict[str, list]], gyro, t_of_frame, t_contact: float,
                focal_px: float = DEFAULT_FOCAL_PX, size: tuple[int, int] = (1920, 1080),
                model: RacketModel | None = None) -> list[dict]:
    """Pre-registered check 1, for one hit: does the gyro carry the racket from one clicked frame to the next
    better than a straight-line extrapolation of the shaft's image angle from the two frames before?

    frames: frame offset -> {point name: [x, y] full-frame pixels}. gyro: GyroData on the video clock.
    t_of_frame: frame offset -> video time; t_contact: the sound-timed contact (video clock). The carry uses the
    NOMINAL grip and mounting (sim.G0, sim.M0) with
    the wrist held still between the two frames: a crude carry, which is the point of the check.
    """
    from racket.gyro import GyroTrack, preintegrate

    model = model or RacketModel()
    cam = Camera(R=np.eye(3), C=np.zeros(3), f=focal_px, cx=size[0] / 2.0, cy=size[1] / 2.0, size=size)
    offs = sorted(frames)
    track = GyroTrack.build(gyro, t_contact)
    out = []
    for f0, f1, f2 in zip(offs[:-2], offs[1:-1], offs[2:]):
        a0, a1, a2 = (_shaft_angle(frames[f]) for f in (f0, f1, f2))
        names = [n for n in POINT_NAMES if frames[f1].get(n) is not None]
        if None in (a0, a1, a2) or len(names) < 4:
            continue
        t0, t1, t2 = t_of_frame(f0), t_of_frame(f1), t_of_frame(f2)
        extrap = a1 + _wrap(a1 - a0) * (t2 - t1) / (t1 - t0)
        try:
            pose, _ = solve_pose(cam, model.array(names), np.array([frames[f1][n] for n in names]))
        except PoseError:
            continue
        dR = preintegrate(track, np.array([t1]), np.array([t2]), np.array([-1]), np.zeros(7))[0]
        dF = sim.M0 @ dR @ sim.M0.T
        R2 = pose.R @ sim.G0.T @ dF @ sim.G0
        later = [n for n in POINT_NAMES if frames[f2].get(n) is not None]
        centre_px = np.mean([frames[f2][n] for n in later], axis=0)
        depth = float(np.mean(cam.depth(model.array(names) @ pose.R.T + pose.t)))
        ray = cam.ray(centre_px[None])[0]
        m_c = model.array(later).mean(axis=0)
        t_new = depth * ray / ray[2] - R2 @ m_c
        tip, low = (cam.project(model.point(n) @ R2.T + t_new) for n in ("tip", "butt"))
        carried = float(np.arctan2(tip[1] - low[1], tip[0] - low[0]))
        out.append({"frames": [f0, f1, f2], "err_gyro_deg": abs(_wrap(carried - a2)) / DEG,
                    "err_line_deg": abs(_wrap(extrap - a2)) / DEG})
    return out


def run_real(session: str, label_dir: Path = io.LABEL_DIR, input_dir: Path = io.INPUT_DIR) -> list[Check]:
    """The two pre-registered checks on the owner's clicks. Nothing here is validated until they exist."""
    from racket import labelpage

    path = io.labels_path(session, label_dir)
    clicks = labelpage.latest_clicks(io.read_records(path))
    if not clicks:
        return [Check("V1", "gyro carry beats straight-line extrapolation", f"not run: no clicks in {path}",
                      "at least 70% of pairs", "REPORT", label="no data yet"),
                Check("V2", "estimated face angle against the ball-implied face angle", "not run: no clicks",
                      "REPORT", "REPORT", label="no data yet")]
    inputs = io.read_inputs(session, input_dir)
    pairs, faces = [], []
    for hit_id, frames in clicks.items():
        inp = inputs.get(hit_id)
        if inp is None or inp["gyro"] is None:
            continue
        fps, tc = inp["fps"], inp["t_contact"]
        pts = {f: {n: xy for n, xy in d.items() if xy is not None} for f, d in frames.items()}
        pairs += carry_check(pts, inp["gyro"], lambda f, tc=tc, fps=fps: tc + f / fps, tc)
        if inp["launch"] is not None and 0 in pts:
            faces.append((hit_id, inp, pts))
    n = len(pairs)
    wins = sum(p["err_gyro_deg"] < p["err_line_deg"] for p in pairs)
    v1 = Check("V1", "gyro carry beats straight-line extrapolation of the shaft (pairs of clicked frames)",
               f"{wins} of {n} pairs ({100 * wins / n:.0f}%)" if n else "not run: no hit has clicks and a gyro input "
               f"({io.inputs_path(session, input_dir)})", "at least 70% of pairs",
               _status(wins >= 0.7 * n) if n else "REPORT", {"pairs": pairs},
               label="clicks on real frames; carry PREDICTED")
    v2 = Check("V2", "face angle from the clicks against the ball-implied face (correlation, held-out error)",
               f"not run: {len(faces)} hits with clicks at contact and a launch; the estimator needs the pose "
               "landmarks in every frame, which the bridge does not write yet", "REPORT", "REPORT",
               label="PREDICTED")
    return [v1, v2]


# ---- command line -----------------------------------------------------------------------------------------------

SYNTHETIC_NOTE = "Every number is MOCK (simulated swings, ASSUMED noise) unless its label says otherwise. Report only."
REAL_NOTE = ("Numbers come from your clicks on real frames and the session's gyro; the gyro carry is PREDICTED; each "
             "check's label says which. Report only.")


def render_table(checks: list[Check], title: str, note: str = SYNTHETIC_NOTE) -> str:
    lines = [title, note, ""]
    lines += [c.line() for c in checks]
    n_fail = sum(c.status == "FAIL" for c in checks)
    lines += ["", f"{sum(c.status == 'PASS' for c in checks)} PASS, {n_fail} FAIL, "
              f"{sum(c.status == 'REPORT' for c in checks)} REPORT"]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="The racket package's checks (report only).")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--synthetic", action="store_true", help="every check with a known answer, on MOCK swings")
    mode.add_argument("--real", action="store_true", help="the pre-registered checks on a session's clicks")
    ap.add_argument("--session", default=None, help="session name for --real, e.g. 2026-12-03-pilot")
    ap.add_argument("--quick", action="store_true", help="smaller, noisier runs of the same checks")
    ap.add_argument("--json", type=Path, default=None, help="also write the table as JSON here")
    args = ap.parse_args(argv)
    t0 = time.perf_counter()
    if args.synthetic:
        checks = run_synthetic(args.quick, log=lambda s: print(s, file=sys.stderr, flush=True))
        title = f"racket.validate --synthetic{' --quick' if args.quick else ''}"
    else:
        if not args.session:
            ap.error("--real needs --session NAME")
        checks = run_real(args.session)
        title = f"racket.validate --real --session {args.session}"
    print(render_table(checks, title, SYNTHETIC_NOTE if args.synthetic else REAL_NOTE))
    print(f"({time.perf_counter() - t0:.0f} s on this machine)")
    if args.json:
        io.write_json(args.json, {"title": title, "report_only": True, "label": LABEL if args.synthetic else
                                  "clicks on real frames where present", "checks": [c.as_dict() for c in checks]})
    return 1 if any(c.status == "FAIL" for c in checks) else 0


if __name__ == "__main__":
    raise SystemExit(main())
