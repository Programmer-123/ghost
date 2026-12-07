"""Run twoview's checks: python -m twoview.validate --synthetic, or --real A B --session-yaml S. Owner: aryan.

--synthetic runs every pass bar on the MOCK simulator (checks.py) and prints one line per check: id,
PASS or FAIL or REPORT, what it checks, the value, the bar. It exits 1 if any check FAILs.

--real takes two detection folders (camera A the phone, camera B the second device; layout at
twoview.io.read_detections), the session.yaml and a first clock tie: --tie-json, the --json output of
`python -m secondcam.hometest` (with --tie-block when it holds more than one block), or --offset-s with
--drift-ppm. It calibrates both cameras from their
clicked court points, solves every swing and prints the checks that need no ground truth. REPORT ONLY:
nothing it prints is read by the coach, the trials or the counted measurement.

--write-mock DIR writes a MOCK pair of folders, a session.yaml and a tie file to try --real on.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from twoview.body import R_ELBOW, R_WRIST, SwingSpec, make_swing
from twoview.calibrate import SIDECAR_PRIOR, CalibPrior, Calibration, calibrate, focal_from_fov, visible_landmarks
from twoview.camera import IPAD, PHONE, look_at
from twoview.checks import CHECKS, RECOMMENDED, Row, rig
from twoview.court import W, landmark_array, to_tape
from twoview.errors import InputError, TwoViewError
from twoview.io import Detections, read_detections, read_session, read_tie, write_detections, write_json
from twoview.pipeline import solve_joints, solve_swing
from twoview.simulate import Clock, RawView, SimSetup, film

SCALED = {"T1": ("n", 120), "T2": ("n", 300), "T3": ("n", 240), "T5": ("n", 100), "T6": ("n", 150), "T7": ("n", 200),
          "T8": ("n", 400), "T11": ("n", 300)}
MIN_SWINGS = 10  # the pre-registered checks need this many swings
OFFSET_BAR_MS = 1.0  # pre-registered: the refined clock offsets agree across swings to this
FOREARM_BAR_CM = 1.5  # pre-registered: the triangulated forearm keeps its length to this


def run_synthetic(only: list[str] | None = None, scale: float = 1.0) -> list[Row]:
    """Every synthetic check (or the ones named), each with its usual number of trials times scale."""
    rows, done = [], set()
    for cid, fn in CHECKS.items():
        if (only and cid not in only) or fn in done:
            continue
        done.add(fn)
        kw = {}
        if cid in SCALED:
            kw[SCALED[cid][0]] = max(int(round(SCALED[cid][1] * scale)), 6)
        rows += fn(**kw)
    return rows


def table(rows: list[Row]) -> list[str]:
    wid = max(len(r.id) for r in rows)
    return [f"{r.id:{wid}s} | {r.status:6s} | {r.what} | {r.value} | bar: {r.bar} | {r.label}" for r in rows]


def _robust_sd(x: np.ndarray) -> float:
    x = np.asarray(x, float)
    return float(1.4826 * np.median(np.abs(x - np.median(x)))) if len(x) else float("nan")


def _calibrate(det: Detections, start_at: np.ndarray | None, nominal_px: float) -> Calibration:
    focal = focal_from_fov(det.width, det.height, det.fov_deg) if det.fov_deg else nominal_px
    prior = SIDECAR_PRIOR if det.fov_deg else CalibPrior()
    tape = None if det.lens_position is None else (det.lens_position, det.lens_position_sd_m)
    start = None
    if tape is None and start_at is not None:
        start = look_at(start_at, [start_at[0], start_at[1], 0.0], replace(PHONE, width=max(det.width, det.height),
                                                                         height=min(det.width, det.height)),
                        portrait=det.height > det.width)
    cal = calibrate(det.clicks, det.width, det.height, focal, prior, start=start, position_prior=tape)
    cal.cam = replace(cal.cam, fps=det.fps, readout_s=det.readout_s, exposure_s=det.exposure_s)
    return cal


def _match(det_b: Detections, t_b: float) -> dict | None:
    """Camera B's swing whose frames cover a time on B's clock, or the nearest within a second."""
    best, gap = None, 1.0
    for sw in det_b.swings:
        t = sw["frame_times_s"]
        d = 0.0 if t[0] <= t_b <= t[-1] else min(abs(t[0] - t_b), abs(t[-1] - t_b))
        if d < gap:
            best, gap = sw, d
    return best


def run_real(dir_a: str, dir_b: str, session_yaml: str, tie: tuple[float, float], tie_sd: float,
             tie_note: str) -> list[Row]:
    """The checks that need no ground truth, on two detection folders."""
    sess = read_session(session_yaml)
    det_a, det_b = read_detections(dir_a, sess.hand), read_detections(dir_b, sess.hand)
    # MOCK for made-up detections. An estimate from a real recording is PREDICTED: this package is report only, and
    # MEASURED is kept for the counted measurement code.
    label = "MOCK" if "MOCK" in (det_a.label, det_b.label) else "PREDICTED"
    rows, cams = [], []
    for name, det, start_at, nominal in (("A, the phone", det_a, np.asarray(sess.geometry.phone, float), PHONE),
                                         ("B, the second device", det_b, None, IPAD)):
        cal = _calibrate(det, start_at, nominal.focal_px * max(det.width, det.height) / nominal.width)
        cams.append(cal.cam)
        at = to_tape(cal.cam.C, sess.hand)
        value = (f"{len(det.clicks)} clicks, reprojection error {cal.rms_px:.1f} px, lens "
                 f"{at['from_front_wall_m']:.2f} m "
                 f"from the front wall, {at['from_forehand_wall_m']:.2f} m from the forehand wall, "
                 f"{at['height_m']:.2f} m "
                 f"high, position sd {100 * float(np.max(cal.position_sd_m)):.1f} cm")
        if cal.lines_only_gap_cm is not None:
            value += f"; the lines alone put the lens {cal.lines_only_gap_cm:.0f} cm from the tape reading"
        rows.append(Row(f"R1.{'a' if not rows else 'b'}", f"calibration of camera {name}", value, "none", "REPORT",
                        {"rms_px": cal.rms_px, "lines_only_gap_cm": cal.lines_only_gap_cm or float("nan")}, label))
    cfg = SimSetup()
    wrist, elbow = (R_WRIST, R_ELBOW) if sess.hand == "R" else (15, 13)
    delta, t_c, speed, zsd, resid, arm, notes = [], [], [], [], [], [], []
    ball, face = [], []
    for k, sw in enumerate(det_a.swings):
        tc = sw["t_contact_s"]
        other = None if tc is None else _match(det_b, tie[0] + tie[1] * tc)
        if other is None or str(wrist) not in sw["tracks"] or str(wrist) not in other["tracks"]:
            notes.append(f"swing {k}: no contact time, no matching swing in B, or no racket wrist track")
            continue
        raw_a = RawView(cams[0], sw["frame_times_s"], sw["tracks"], label)
        raw_b = RawView(cams[1], other["frame_times_s"], other["tracks"], label)
        try:
            sol = solve_swing(raw_a, raw_b, tie, tie_sd, tc, cfg, wrist=wrist)
        except (TwoViewError, np.linalg.LinAlgError) as e:
            notes.append(f"swing {k}: {e}")
            continue
        at = np.array([tc])
        delta.append(sol.wrist.delta)
        t_c.append(tc)
        speed.append(float(np.linalg.norm(sol.wrist.velocity(at)[0])))
        zsd.append(sol.numbers()["hand_z_m"][1])
        resid.append(float(np.sqrt(sol.wrist.cost / max(2 * sol.wrist.n_obs, 1))))
        fits, _ = solve_joints(raw_a, raw_b, tie, sol.wrist.delta, tc, cfg, joints=[wrist, elbow])
        if wrist in fits and elbow in fits:
            ts = tc + np.linspace(-0.05, 0.05, 21)
            length = np.linalg.norm(fits[wrist].position(ts) - fits[elbow].position(ts), axis=1)
            arm.append(length - np.median(length))
        if sol.ball is not None:
            b = sol.ball.launch()
            ball.append((b["elev_sd_deg"], b["dir_sd_deg"]))
        if sol.racket is not None:
            f = sol.racket.face(tc)
            face.append((f["tilt_sd_deg"], f["lr_sd_deg"]))
    n = len(delta)
    if n == 0:
        raise InputError("no swing could be solved from these folders: " + "; ".join(notes[:3]))
    delta, t_c, speed = np.array(delta), np.array(t_c), np.array(speed)
    fast = speed >= 8.0
    d = delta[fast]
    if len(d) >= 6:
        d = d - np.polyval(np.polyfit(t_c[fast], d, 1), t_c[fast])  # a drift the sound tie missed is a line in time
    spread_ms = 1e3 * _robust_sd(d)
    enough = int(fast.sum()) >= MIN_SWINGS
    rows.append(Row("R2", "PRE-REGISTERED: the motion-refined clock offset is the same in every swing (robust sd over "
                    f"swings with a wrist speed of 8 m/s or more, about a straight line in time)",
                    f"{spread_ms:.2f} ms over {int(fast.sum())} swings ({n} solved)", f"<= {OFFSET_BAR_MS} ms on "
                    f"{MIN_SWINGS} swings or more", ("PASS" if spread_ms <= OFFSET_BAR_MS else "FAIL") if enough
                    else "REPORT", {"spread_ms": spread_ms, "swings": int(fast.sum())}, label))
    if arm:
        arm_cm = 100 * _robust_sd(np.concatenate(arm))
        ok = len(arm) >= MIN_SWINGS
        rows.append(Row("R3", "PRE-REGISTERED: the triangulated racket forearm keeps its length (robust sd about each "
                        "swing's median, 50 ms either side of contact)", f"{arm_cm:.2f} cm over {len(arm)} swings",
                        f"<= {FOREARM_BAR_CM} cm on {MIN_SWINGS} swings or more",
                        ("PASS" if arm_cm <= FOREARM_BAR_CM else "FAIL") if ok else "REPORT",
                        {"forearm_cm": arm_cm, "swings": len(arm)}, label))
    rows.append(Row("R4", "stated sd of the racket hand's position along the court at contact (median over swings)",
                    f"{100 * float(np.median(zsd)):.2f} cm", "none", "REPORT",
                    {"hand_z_sd_cm": 100 * float(np.median(zsd))}, label))
    rows.append(Row("R5", "wrist fit: rms of the whitened residuals (1.0 means the stated 2D noise model fits)",
                    f"{float(np.median(resid)):.2f} (median over swings)", "none", "REPORT",
                    {"whitened_rms": float(np.median(resid))}, label))
    rows.append(Row("R6", f"clock: what the motion changed in the sound tie ({tie_note}, taken to "
                    f"{1e3 * tie_sd:.1f} "
                    f"ms)", f"median {1e3 * float(np.median(delta)):+.2f} ms; wrist speed at contact "
                    f"{float(np.median(speed)):.1f} m/s (median)", "none", "REPORT",
                    {"delta_ms_median": 1e3 * float(np.median(delta))}, label))
    for cid, what, got in (("R7", "ball launch: stated sd of elevation and direction", ball),
                           ("R8", "racket face: stated sd of tilt and left or right angle", face)):
        if got:
            g = np.median(np.array(got), axis=0)
            rows.append(Row(cid, what + " (median over swings)", f"{g[0]:.2f} deg, {g[1]:.2f} deg ({len(got)} swings)",
                            "none", "REPORT", {"first_deg": float(g[0]), "second_deg": float(g[1])}, label))
    if notes:
        rows.append(Row("R9", "swings left out", f"{len(notes)}: " + "; ".join(notes[:3]), "none", "REPORT", {}, label))
    return rows


def write_mock_session(folder: str | Path, n_swings: int = 12, seed: int = 0) -> dict[str, Path]:
    """Write a MOCK two-camera session in the layout --real reads: two detection folders, session.yaml, tie.json."""
    folder = Path(folder)
    scene, _, cam_a, cam_b = rig(RECOMMENDED)
    rng = np.random.default_rng(seed)
    clock_b, cfg = Clock(a=37.25, b=1.0 + 12e-6), scene.setup
    sw_a, sw_b = [], []
    for k in range(n_swings):
        tc = 12.0 + 7.0 * k
        swing = make_swing(SwingSpec(contact=scene.contact, t_contact=tc, wrist_speed=float(rng.uniform(9.0, 12.0))))
        raw_a, _ = film(swing, cam_a, Clock(), cfg, rng, joints=(R_WRIST, R_ELBOW))
        raw_b, _ = film(swing, cam_b, clock_b, cfg, rng, joints=(R_WRIST, R_ELBOW))
        sw_a.append({"t_contact_s": tc, "frame_times_s": raw_a.stamps, "tracks": raw_a.tracks})
        sw_b.append({"t_contact_s": None, "frame_times_s": raw_b.stamps, "tracks": raw_b.tracks})
    out = {}
    for name, cam, dev, swings in (("phone", cam_a, PHONE, sw_a), ("second", cam_b, IPAD, sw_b)):
        marks = visible_landmarks(cam)[:10]
        uv = cam.project(landmark_array(marks)[1]) + 2.0 * rng.standard_normal((len(marks), 2))
        at = to_tape(cam.C + 0.02 * rng.standard_normal(3), "R")
        camera = {"width": cam.width, "height": cam.height, "fps": cam.fps, "field_of_view_deg": dev.fov_deg,
                  "readout_ms": 1e3 * cam.readout_s, "shutter_s": cam.exposure_s, "lens_position_sd_m": 0.03,
                  "lens_position": {k: round(at[k], 3)
                                    for k in ("from_front_wall_m", "from_forehand_wall_m", "height_m")}}
        out[name] = write_detections(folder / name, camera, dict(zip(marks, uv)), swings, "MOCK").parent
    c, p = to_tape(np.asarray(scene.contact), "R"), to_tape(np.asarray(scene.phone), "R")
    out["session"] = folder / "session.yaml"
    out["session"].write_text(
        "# MOCK session written by python -m twoview.validate --write-mock\nsession: mock-twoview\nhand: right\n"
        f"tape_unc_m: 0.05\nphone: {{from_front_wall_m: {p['from_front_wall_m']}, from_forehand_wall_m: "
        f"{p['from_forehand_wall_m']}, height_m: {p['height_m']}}}\nhitting_spot: {{from_front_wall_m: "
        f"{c['from_front_wall_m']}, from_forehand_wall_m: {c['from_forehand_wall_m']}, contact_height_m: "
        f"{c['height_m']}}}\n", encoding="utf-8")
    out["tie"] = folder / "tie.json"
    pair = {"offset_s": clock_b.a + 0.0012, "drift_ppm": 12.0, "drift_fitted": True, "t_mid_s": 50.0,
            "offset_mid_s": clock_b.a + 0.0012 + 50.0 * 12e-6, "offset_mid_unc_ms": 2.0, "rms_ms": 0.4,
            "sound_travel_taken_out": True}
    out["tie"].write_text(json.dumps({"label": "MOCK", "report_only": True, "pairs": [pair]}, indent=2) + "\n",
                          encoding="utf-8")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m twoview.validate", description=__doc__.split("\n\n")[0])
    ap.add_argument("--synthetic", action="store_true", help="run every pass bar on the MOCK simulator")
    ap.add_argument("--only", default=None, help="synthetic checks to run, e.g. T6 or T1,T8 (default: all)")
    ap.add_argument("--scale", type=float, default=1.0,
                    help="share of the usual number of trials (1.0 is the full run)")
    ap.add_argument("--real", nargs=2, metavar=("FOLDER_A", "FOLDER_B"), help="two detection folders: phone, second")
    ap.add_argument("--session-yaml", help="the session's session.yaml (with --real)")
    ap.add_argument("--tie-json", help="the --json output of `python -m secondcam.hometest` (with --real)")
    ap.add_argument("--tie-block", default=None,
                    help="with --tie-json: text in the block's file name, e.g. B03 (default: the last pair)")
    ap.add_argument("--offset-s", type=float,
                    help="clock tie by hand: second_s = offset_s + (1 + drift_ppm/1e6) x phone_s")
    ap.add_argument("--drift-ppm", type=float, default=None, help="clock tie by hand: the drift in parts per million")
    ap.add_argument("--tie-sd-ms", type=float, default=None,
                    help="how far to trust the tie before the motion refines it")
    ap.add_argument("--write-mock", metavar="DIR", help="write a MOCK session to DIR to try --real on")
    ap.add_argument("--json", metavar="PATH", help="also write the table as JSON to PATH")
    args = ap.parse_args(argv)
    t0 = time.perf_counter()
    try:
        if args.write_mock:
            made = write_mock_session(args.write_mock)
            print(f"wrote a MOCK session to {args.write_mock}. Try:\n  python -m twoview.validate --real "
                  f"{made['phone']} "
                  f"{made['second']} --session-yaml {made['session']} --tie-json {made['tie']}")
            return 0
        if args.synthetic:
            only = None if args.only is None else [s.strip().upper() for s in args.only.split(",")]
            unknown = [c for c in (only or []) if c not in CHECKS]
            if unknown:
                raise InputError(f"unknown check(s) {unknown}. The checks are: {', '.join(CHECKS)}.")
            head = "twoview.validate --synthetic. Every value is MOCK (simulated). REPORT ONLY."
            if args.scale != 1.0 or only:
                head += f" PARTIAL RUN (scale {args.scale}, checks {args.only or 'all'}): not the full table."
            rows = run_synthetic(only, args.scale)
        elif args.real:
            if not args.session_yaml:
                raise InputError("--real needs --session-yaml (the hand and where the phone stands).")
            tie, tie_sd, note = read_tie(args.tie_json, args.offset_s, args.drift_ppm, args.tie_sd_ms, args.tie_block)
            head = ("twoview.validate --real. REPORT ONLY: nothing here is read by the coach, the trials or the "
                    "counted run.\nLabels: MOCK = made-up detections. PREDICTED = this package's estimate from a real "
                    "recording. Nothing here is MEASURED: that word is kept for the counted measurement.")
            rows = run_real(args.real[0], args.real[1], args.session_yaml, tie, tie_sd, note)
        else:
            ap.print_help()
            return 2
    except TwoViewError as e:
        print(f"twoview.validate: {e}", file=sys.stderr)
        return 2
    fails = [r.id for r in rows if r.status == "FAIL"]
    print(head)
    print("\n".join(table(rows)))
    print(f"{len(rows)} lines, {sum(r.status == 'PASS' for r in rows)} PASS, {len(fails)} FAIL"
          + (f" ({', '.join(fails)})" if fails else "") + f", {sum(r.status == 'REPORT' for r in rows)} REPORT. "
          f"Took {time.perf_counter() - t0:.0f} s.")
    if args.json:
        path = write_json(args.json, {"command": "synthetic" if args.synthetic else "real", "scale": args.scale,
                                      "checks": [asdict(r) for r in rows], "failed": fails})
        print(f"wrote {path}")
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
