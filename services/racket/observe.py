"""What each sensor set can see of the racket face and the contact point: the observability tables. Owner: aryan.

    python -m racket.observe [--range 9.5] [--focal-px 1400] [--noise-px 1.0] [--swings 30] [--json PATH]

Table A (one frame, one camera). The Cramer-Rao standard deviation of face_open and face_side as the camera
moves off the face normal: the best any method can do from one frame's points, checked against Monte Carlo
(bar R1). Flat-on, a tilt moves string-plane points along the line of sight, so its first-order effect on
the outline is exactly zero and only perspective is left.

Table B (the whole swing). Error propagation through the swing-level estimator at a planted truth: the
standard deviations it would state for face_open, face_side and the contact point with (1) the back camera,
(2) plus the watch, (3) plus the ball calibration, (4) back camera and a second camera, (5) everything; for
tape markers and for a bare frame. These are PREDICTED by error propagation on MOCK swings with ASSUMED
noise levels. Whether the estimator reaches them is what racket.validate checks.

The tape decision. Never tape on counted hits: the counted wall-point finder was only checked on footage
without tape. From Table B and the tape's cost in swing weight: whether three 2 cm squares of bright tape are
worth it on a separate, non-counted block, where they go, and what would show the advice was wrong.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np

from racket import ball as ballmod
from racket import contact, io, sim, swing
from racket.camera import DEFAULT_FOCAL_PX, Camera
from racket.labelpage import BREAK_EVEN_PX
from racket.model import TAPE_KG_PER_M2, TAPE_PLACES, RacketModel, face_angles, tape_cost
from racket.pose import Pose, refine, residual_jac, tilt_sensitivity, whiten

SIX = ("butt", "grip_top", "throat", "hoop_left", "hoop_right", "tip")
N_CALIBRATION = 50  # hits behind a session's ball calibration when one block of a 60-hit session is held out
SCENE_RANGE_M = float(np.linalg.norm(sim.PHONE_POSITION - sim.HITTING_SPOT))
BARE_PX = 3.0  # ASSUMED click or detector noise on a bare, blurred frame; the label page's repeats measure it
WORTH_IT = 0.8  # tape is advised when it cuts the face_open sd (back camera + watch) to below this share
SQUARE_M = 0.02  # the advised square's side: 2 cm is about 5.5 px at the plan's 5.06 m (1 cm, about 2.8 px, is missed)


def view_scene(angle_deg: float, azimuth_deg: float, range_m: float, focal_px: float = DEFAULT_FOCAL_PX,
               model: RacketModel | None = None) -> tuple[Camera, np.ndarray, np.ndarray]:
    """A racket in its contact pose (shaft level, pointing at the side wall, face to the front wall) and a camera
    `range_m` behind it whose line of sight makes `angle_deg` with the face normal. azimuth 0 puts the camera
    off to the side (along the shaft), 90 puts it above."""
    model = model or RacketModel()
    R = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]])
    centre = sim.HITTING_SPOT.copy()
    t = centre - R @ model.point("string_centre")
    a, z = np.radians(angle_deg), np.radians(azimuth_deg)
    away = np.array([np.sin(a) * np.cos(z), np.sin(a) * np.sin(z), np.cos(a)])
    return Camera.look_at(centre + range_m * away, centre, f=focal_px), R, t


def crb_single(cam: Camera, R: np.ndarray, t: np.ndarray, pts: np.ndarray, sigma_px: float,
               hand: str = "right") -> dict:
    """Cramer-Rao bound for one frame: the pose's 6x6 covariance and the face angles' standard deviations."""
    _, J = residual_jac(cam, R, t, pts, cam.project(pts @ R.T + t), whiten(None, len(pts), sigma_px))
    cov = np.linalg.pinv(J.T @ J, hermitian=True)
    face = Pose(R=R, t=t, cov=cov, cost=0.0, iterations=0, converged=True).face_cov_deg(hand)
    return {"sd_open_deg": float(np.sqrt(face[0, 0])), "sd_side_deg": float(np.sqrt(face[1, 1])), "cov": cov}


def monte_carlo_single(cam: Camera, R: np.ndarray, t: np.ndarray, pts: np.ndarray, sigma_px: float, n: int,
                       seed: int, hand: str = "right") -> dict:
    """The spread of the face angles over n noisy frames, each solved from the truth as its start."""
    rng = np.random.default_rng(seed)
    uv0 = cam.project(pts @ R.T + t)
    truth = face_angles(R[:, 2], hand)
    errs = []
    for _ in range(n):
        got = refine(cam, R, t, pts, uv0 + rng.normal(0.0, sigma_px, uv0.shape))
        errs.append(face_angles(got.R[:, 2], hand) - truth)
    errs = np.array(errs)
    return {"sd_open_deg": float(errs[:, 0].std()), "sd_side_deg": float(errs[:, 1].std()), "n": n}


def flat_on(range_m: float, focal_px: float, sigma_px: float, model: RacketModel | None = None) -> dict:
    """The hard truth, in numbers, for a camera looking straight down the face normal."""
    model = model or RacketModel()
    cam, R, t = view_scene(0.0, 0.0, range_m, focal_px, model)
    sens = tilt_sensitivity(R, R[:, 2], model.outline())
    crb = crb_single(cam, R, t, model.array(SIX), sigma_px)
    width_px = model.head_width_m * focal_px / range_m
    return {"first_order_sensitivity": float(np.max(np.abs(sens))),
            "outline_change_3deg_pct": float(100 * (1 - np.cos(np.radians(3)))),
            "sd_open_deg": crb["sd_open_deg"], "sd_side_deg": crb["sd_side_deg"], "hoop_width_px": float(width_px),
            "tilt_for_one_px_deg": float(np.degrees(np.arccos(max(1.0 - sigma_px / width_px, -1.0))))}


def table_a(range_m: float, focal_px: float, sigma_px: float, angles: tuple = (0, 15, 30, 45, 60, 75)) -> list[dict]:
    model = RacketModel()
    rows = []
    for ang in angles:
        row = {"angle_deg": ang}
        for az, tag in ((0.0, "side"), (90.0, "above")):
            cam, R, t = view_scene(ang, az, range_m, focal_px, model)
            c = crb_single(cam, R, t, model.array(SIX), sigma_px)
            row[f"open_{tag}"], row[f"side_{tag}"] = c["sd_open_deg"], c["sd_side_deg"]
        rows.append(row)
    return rows


def check_r1(range_m: float = 9.5, focal_px: float = DEFAULT_FOCAL_PX, sigma_px: float = 1.0, n: int = 600,
             seed: int = 0) -> dict:
    """Bar R1: Monte Carlo spread over Cramer-Rao sd at 30, 45 and 60 degrees, both face angles, two azimuths."""
    model = RacketModel()
    pts = model.array(SIX)
    ratios = {}
    for ang in (30, 45, 60):
        for az in (0.0, 90.0):
            cam, R, t = view_scene(ang, az, range_m, focal_px, model)
            c = crb_single(cam, R, t, pts, sigma_px)
            m = monte_carlo_single(cam, R, t, pts, sigma_px, n, seed + ang + int(az))
            ratios[(ang, int(az), "open")] = m["sd_open_deg"] / c["sd_open_deg"]
            ratios[(ang, int(az), "side")] = m["sd_side_deg"] / c["sd_side_deg"]
    vals = np.array(list(ratios.values()))
    return {"ratios": {f"{k[0]}deg_az{k[1]}_{k[2]}": float(v) for k, v in ratios.items()}, "min": float(vals.min()),
            "max": float(vals.max()), "n": n}


# ---- Table B: the whole swing --------------------------------------------------------------------------------

def truth_hits(session: sim.SimSession, cfg: swing.Config) -> tuple[list, swing.Consts]:
    """The session's swings arranged for the estimator, with every unknown set to the planted truth."""
    tc = sim.truth_consts(session.truth, cfg.M0)
    cn = swing.Consts(G=tc["G"], mu=tc["mu"], s=tc["s"], c=tc["c"], Lf=tc["Lf"], M0=cfg.M0)
    hits = []
    for s in session.swings:
        h = swing.Hit(s.data, session.model, cfg)
        h.F, h.x = sim.truth_knots(s.truth, h.t, h.kc, cfg.M0)
        h.b, h.dt = s.truth.bias.copy(), float(s.truth.clock_offset)
        hits.append(h)
    return hits, cn


def propagate(session: sim.SimSession, cfg: swing.Config) -> tuple[list, swing.Config]:
    """The read-offs and covariances the estimator would state at the planted truth (no solving)."""
    hits, cn = truth_hits(session, cfg)
    prior = swing.default_prior(cfg)
    for _ in range(3):
        f = swing.em_factors(hits[:4], cn, prior, cfg)
        cfg = replace(cfg, q_F=cfg.q_F * f["prior_F"], q_w=cfg.q_w * f["prior_w"], q_p=cfg.q_p * f["prior_p"])
    sol = swing.laplace_at(hits, cn, prior, cfg)
    return [swing.read_off(h, cn, sol, i, cfg) for i, h in enumerate(hits)], cfg


def _ball_var(outs: list, session: sim.SimSession) -> np.ndarray:
    return np.array([np.diag(ballmod.implied_face(s.truth.launch, s.data.ball.launch_sd, o.v_head, o.v_head_cov)[1])
                     for o, s in zip(outs, session.swings)])


def _row(name: str, markers: str, outs: list, session: sim.SimSession, with_ball: bool) -> dict:
    face_var = np.array([np.diag(o.face_cov) for o in outs])
    cp = []
    for o, s in zip(outs, session.swings):
        try:
            got = contact.camera_contact_point(s.data.ball, o, s.data.camera, s.data.t_contact)
        except contact.ContactError:
            continue
        cp.append(np.sqrt(np.diag(got.cov)))
    if with_ball:
        hit_var = np.array([np.diag(o.face_cov_hit) for o in outs])
        face_var = hit_var + (hit_var + _ball_var(outs, session)) / N_CALIBRATION
    sd = np.sqrt(np.median(face_var, axis=0))
    cpm = np.median(np.array(cp), axis=0) if cp else np.array([np.nan, np.nan])
    return {"sensors": name, "markers": markers, "sd_face_open_deg": float(sd[0]), "sd_face_side_deg": float(sd[1]),
            "sd_contact_u_mm": float(1000 * cpm[0]), "sd_contact_v_mm": float(1000 * cpm[1]),
            "label": "PREDICTED (MOCK swings)"}


SETS = (("1 back camera", False, False, False), ("2 back camera + watch", True, False, False),
        ("3 as 2 + ball calibration", True, False, True), ("4 back + second camera", False, True, False),
        ("5 everything", True, True, True))


def table_b(n_swings: int = 30, focal_px: float = DEFAULT_FOCAL_PX, tape_px: float = 1.0, bare_px: float = BARE_PX,
            seed: int = 11) -> tuple[list[dict], dict]:
    """The promised table, and the numbers behind the ball rows."""
    rows, extra = [], {}
    for markers, tag in ((True, f"tape, {tape_px:g} px"), (False, f"none, {bare_px:g} px")):
        cfg_sim = replace(sim.SimConfig(), markers=markers, second_camera=True, focal_px=focal_px,
                          sigma_tape_px=tape_px, sigma_bare_px=bare_px)
        session = sim.make_session(seed, n_swings, cfg_sim)
        cache = {}
        for name, gyro, second, ballcal in SETS:
            key = (gyro, second)
            if key not in cache:
                cache[key] = propagate(session, swing.Config(use_gyro=gyro, use_points3d=second))[0]
            rows.append(_row(name, tag, cache[key], session, ballcal))
        outs = cache[(True, False)]
        own = np.sqrt(_ball_var(outs, session))
        sens = [ballmod.sensitivity(s.truth.launch, s.truth.v_cp) for s in session.swings]
        k30 = np.array([[abs(r[1]["d_open_deg"]), abs(r[1]["d_side_deg"]), abs(r[2]["d_open_deg"]),
                         abs(r[2]["d_side_deg"])] for r in sens])
        extra[tag] = {"own_ball_sd_open_deg": float(np.median(own[:, 0])),
                      "own_ball_sd_side_deg": float(np.median(own[:, 1])),
                      "bias_if_k_off_30pct_open_deg": float(np.median(np.maximum(k30[:, 0], k30[:, 2]))),
                      "bias_if_k_off_30pct_side_deg": float(np.median(np.maximum(k30[:, 1], k30[:, 3])))}
    return rows, extra


# ---- the tape decision ------------------------------------------------------------------------------------------

def decision(rows: list[dict], cost_squares: dict, tape_px: float = 1.0) -> dict:
    """No tape on counted hits. Whether three squares of tape are worth it on a separate, non-counted block:
    a plain answer from Table B and the cost of the squares."""
    pick = {(r["sensors"][0], r["markers"].split(",")[0]): r for r in rows}
    out = {"label": "PREDICTED from MOCK swings with ASSUMED pixel noise; not MEASURED", "report_only": True}
    for key, sensors in (("camera", "1"), ("camera_watch", "2"), ("two_cameras", "4")):
        t, b = pick[(sensors, "tape")], pick[(sensors, "none")]
        out[key] = {"open_tape": t["sd_face_open_deg"], "open_none": b["sd_face_open_deg"],
                    "side_tape": t["sd_face_side_deg"], "side_none": b["sd_face_side_deg"],
                    "contact_tape_mm": max(t["sd_contact_u_mm"], t["sd_contact_v_mm"]),
                    "contact_none_mm": max(b["sd_contact_u_mm"], b["sd_contact_v_mm"])}
    cw = out["camera_watch"]
    ratio = cw["open_tape"] / max(cw["open_none"], 1e-9)
    out["ratio_open_camera_watch"] = ratio
    out["counted_hits"] = "no tape"
    worth = ratio < WORTH_IT and cost_squares["swing_weight_added_pct"] < 1.0
    out["advice"] = "tape on a separate non-counted block only" if worth else "no tape"
    out["places"] = list(TAPE_PLACES)
    out["square_cm"] = 100.0 * SQUARE_M
    out["swing_weight_pct_squares"] = cost_squares["swing_weight_added_pct"]
    out["mass_g_squares"] = cost_squares["tape_mass_g"]
    out["racket_swing_weight_kg_cm2"] = cost_squares["racket_swing_weight_kg_cm2"]
    cfg = sim.SimConfig()
    out["assumed"] = {"label": "ASSUMED", "tape_px": tape_px, "bare_px": BARE_PX, "break_even_bare_px": BREAK_EVEN_PX,
                      "blur_share_tape": cfg.blur_tape, "blur_share_bare": cfg.blur_bare, "miss_share": cfg.miss,
                      "points_tape": len(TAPE_PLACES), "points_bare": len(SIX), "tape_kg_per_m2": TAPE_KG_PER_M2}
    return out


def decision_text(d: dict) -> list[str]:
    cw, cam, a = d["camera_watch"], d["camera"], d["assumed"]
    lines = [f"Saturday tape decision: NO TAPE ON COUNTED HITS (label: {d['label']}).",
             "  Why: the counted wall-point finder (measure/wall_point.py) was only ever checked on footage without "
             "tape. A review on MOCK frames found that bright bands round the frame make ball-sized candidates for "
             "it, which could cause a wrong wall point or a clip marked incomplete."]
    if d["advice"] != "no tape":
        lines += [
            "  Optional: tape only on a separate, non-counted block at the end of the day, after the last counted "
            "clip, under its own session name (for example 2026-12-05-racket).",
            f"  What: three {d['square_cm']:g} cm squares of bright green (or fluorescent) tape on the racket FRAME, "
            "never the strings, and never bands wrapped round the frame:",
            "    1. at the very top of the hoop (tip);  2. and 3. one on each side of the hoop at its widest point.",
            f"  Cost (computed from ASSUMED tape {a['tape_kg_per_m2']:g} kg/m2 and a "
            f"{d['racket_swing_weight_kg_cm2']:.0f} kg cm2 racket): {d['mass_g_squares']:.2f} g, "
            f"+{d['swing_weight_pct_squares']:.2f}% swing weight.",
        ]
    else:
        lines.append(f"  Not worth it on a separate block either: tape cuts the face_open sd only to "
                     f"{d['ratio_open_camera_watch']:.2f} of the bare value (PREDICTED; bar: below {WORTH_IT:g}).")
    lines += [
        f"  Gain with tape (PREDICTED sd at contact, back camera + watch): face_open {cw['open_none']:.1f} -> "
        f"{cw['open_tape']:.1f} deg, face_side {cw['side_none']:.1f} -> {cw['side_tape']:.1f} deg, contact point "
        f"{cw['contact_none_mm']:.0f} -> {cw['contact_tape_mm']:.0f} mm; back camera alone: face_open "
        f"{cam['open_none']:.1f} -> {cam['open_tape']:.1f} deg.",
        f"  This rests on an ASSUMED {a['bare_px']:g} px click noise on a bare frame against {a['tape_px']:g} px for a "
        f"tape blob. Break-even is about {a['break_even_bare_px']:g} px of bare-frame click noise: below that, tape "
        "buys little.",
        f"  Also ASSUMED: a blob's centre is lost along its blur streak by {a['blur_share_tape']:.2f} of the streak "
        f"(tape) and {a['blur_share_bare']:.2f} (bare frame); a fixed {100 * a['miss_share']:.0f}% chance a point is "
        f"unseen in any frame; {a['points_tape']} tape points against {a['points_bare']} bare-frame points.",
        "  It is wrong if: on the taped block, the tape detector finds the squares in under 95% of the frames 20 to 0 "
        "frames before contact (python -m racket.labelpage --session <block> --score), or, on a counted session "
        f"without tape, your repeated clicks agree to about {a['break_even_bare_px']:g} px or better (then tape buys "
        "little).",
    ]
    return lines


def build(range_m: float, focal_px: float, noise_px: float, n_swings: int, with_r1: bool = True) -> dict:
    out = {"label": "MOCK swings and ASSUMED noise; every sd is PREDICTED by error propagation", "report_only": True,
           "range_m": range_m, "focal_px": focal_px, "noise_px": noise_px, "scene_range_m": SCENE_RANGE_M,
           "n_swings": n_swings}
    out["table_a"] = table_a(range_m, focal_px, noise_px)
    out["table_a_scene"] = table_a(SCENE_RANGE_M, focal_px, noise_px, (0, 27, 45))
    out["flat_on"] = flat_on(range_m, focal_px, noise_px)
    out["flat_on_scene"] = flat_on(SCENE_RANGE_M, focal_px, noise_px)
    if with_r1:
        out["r1"] = check_r1(range_m, focal_px, noise_px)
    out["table_b"], out["ball"] = table_b(n_swings, focal_px, noise_px)
    out["tape_one_face"] = tape_cost()
    out["tape_squares_2cm"] = tape_cost(side_m=SQUARE_M)
    out["decision"] = decision(out["table_b"], out["tape_squares_2cm"], noise_px)
    return out


def render(out: dict) -> str:
    L = ["racket.observe: what each sensor set can see of the racket face and the contact point",
         f"Label: {out['label']}. Report only.", ""]
    for key, rng in (("table_a", out["range_m"]), ("table_a_scene", out["scene_range_m"])):
        L.append(f"Table A. One frame, one camera, six named points at {out['noise_px']:g} px, focal "
                 f"{out['focal_px']:g} px, range {rng:.2f} m. Cramer-Rao sd in degrees.")
        L.append("  angle off     camera off to the side      camera above")
        L.append("  the normal    face_open   face_side       face_open   face_side")
        for r in out[key]:
            L.append(f"  {r['angle_deg']:>6.0f} deg   {r['open_side']:>9.2f}   {r['side_side']:>9.2f}       "
                     f"{r['open_above']:>9.2f}   {r['side_above']:>9.2f}")
        L.append("")
    L.append(f"  (--range {out['range_m']:g} is the phone's distance from the front wall. With the plan's positions "
             f"the racket is {out['scene_range_m']:.2f} m from the phone, seen about 27 degrees off the face normal "
             "at contact: the second block.)")
    f, fs = out["flat_on"], out["flat_on_scene"]
    L += ["", "Flat-on (camera straight down the face normal):"]
    L.append(f"  first-order change of the outline with tilt: {f['first_order_sensitivity']:.1e} (exactly zero); "
             f"a 3 degree tilt changes the outline by {f['outline_change_3deg_pct']:.2f}%.")
    L.append(f"  one-frame sd from perspective alone at {out['range_m']:g} m: face_open {f['sd_open_deg']:.0f} deg, "
             f"face_side {f['sd_side_deg']:.0f} deg; at {out['scene_range_m']:.2f} m: {fs['sd_open_deg']:.0f} and "
             f"{fs['sd_side_deg']:.0f} deg.")
    L.append(f"  the hoop is {fs['hoop_width_px']:.0f} px wide at {out['scene_range_m']:.2f} m: a tilt must reach "
             f"{fs['tilt_for_one_px_deg']:.0f} deg before the outline changes by {out['noise_px']:g} px, and its "
             "sign is never seen.")
    if "r1" in out:
        L.append(f"  R1 check, Monte Carlo sd / Cramer-Rao sd at 30, 45, 60 deg (n = {out['r1']['n']} each): "
                 f"{out['r1']['min']:.2f} to {out['r1']['max']:.2f} (bar: 0.80 to 1.20).")
    L += ["", "Table B. The whole swing: sd at contact that the swing-level estimator would state (error propagation "
          "at a", f"planted truth, {out['n_swings']}-swing session constants, plan's camera positions, second camera "
          "= iPad Pro at 240 a second).", "  sensors                      markers        face_open  face_side   "
          "contact point u, v"]
    for r in out["table_b"]:
        L.append(f"  {r['sensors']:<28s} {r['markers']:<13s} {r['sd_face_open_deg']:>6.2f} deg "
                 f"{r['sd_face_side_deg']:>6.2f} deg   {r['sd_contact_u_mm']:>5.1f} mm, "
                 f"{r['sd_contact_v_mm']:>5.1f} mm")
    L.append("")
    for tag, b in out["ball"].items():
        L.append(f"  Ball rows ({tag}): the calibration adds a shared bias the table cannot show: "
                 f"{b['bias_if_k_off_30pct_open_deg']:.1f} deg (open) and {b['bias_if_k_off_30pct_side_deg']:.1f} deg "
                 f"(side) if the ASSUMED tangential factor is 30% off. A hit's own ball gives "
                 f"{b['own_ball_sd_open_deg']:.1f} and {b['own_ball_sd_side_deg']:.1f} deg (diagnosis only, never "
                 "used to predict that ball).")
    a, w = out["tape_one_face"], out["tape_squares_2cm"]
    L.append("")
    L.append(f"Tape cost (computed from ASSUMED tape {TAPE_KG_PER_M2:g} kg/m2, racket swing weight "
             f"{a['racket_swing_weight_kg_cm2']:.0f} kg cm2): three 1 cm squares weigh {a['tape_mass_g']:.3f} g and "
             f"add {a['swing_weight_added_kg_cm2']:.2f} kg cm2 ({a['swing_weight_added_pct']:.2f}%); three "
             f"{100 * SQUARE_M:g} cm squares (the advised size) weigh {w['tape_mass_g']:.2f} g and add "
             f"{w['swing_weight_added_kg_cm2']:.2f} kg cm2 ({w['swing_weight_added_pct']:.2f}%).")
    L.append(f"Pixel noise: tape markers 1 px (a bright blob's centre); no markers {BARE_PX:g} px ASSUMED (a careful "
             "click or a good")
    L.append("detector on a thin, blurred frame; to be replaced by the label page's measured click repeatability).")
    L += [""] + decision_text(out["decision"])
    return "\n".join(L)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="What each sensor set can see of the racket face (report only).")
    ap.add_argument("--range", type=float, default=9.5, dest="range_m", help="camera to racket, metres (Table A)")
    ap.add_argument("--focal-px", type=float, default=DEFAULT_FOCAL_PX)
    ap.add_argument("--noise-px", type=float, default=1.0)
    ap.add_argument("--swings", type=int, default=30, help="swings behind the session constants in Table B")
    ap.add_argument("--json", type=Path, default=None, help="also write the tables to this file")
    args = ap.parse_args(argv)
    out = build(args.range_m, args.focal_px, args.noise_px, args.swings)
    print(render(out))
    if args.json:
        io.write_json(args.json, out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
