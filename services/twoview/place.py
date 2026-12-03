"""Where to stand the second camera: python -m twoview.place. REPORT ONLY. Owner: aryan.

For a grid of positions along the front wall, both side walls and the front corners, at lens heights
from 0.1 to 2.0 m, the tool works out by error propagation (design.py) how well a forehand drive at
the hitting spot would be measured, whether the body hides the racket hand or the racket at contact,
whether the swing fits in the frame, whether the court's lines can calibrate the camera, and how close
a straight drive and its rebound pass. It prints a ranked table and one recommendation with its reason.

Every number is PREDICTED from a MOCK swing. Device numbers are ASSUMED. Nothing is MEASURED.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from fractions import Fraction

import numpy as np

from twoview.camera import IPAD, PHONE
from twoview.court import W, from_tape, parse_xzh, to_tape
from twoview.design import (MIN_CLEARANCE_M, MIN_SIGHT_CLEAR_M, TARGETS, Scene, evaluate, survey)
from twoview.errors import TwoViewError
from twoview.io import read_session, write_json
from twoview.pipeline import QUANTITIES

APP_SHUTTER = 1.0 / 1000.0  # GhostCapture's shutter
STOCK_SHUTTER = 1.0 / 240.0  # the stock Camera app in slow motion indoors. ASSUMED
HEAD = (" #  zone                         front  bhand  lens  way | hand-z  tilt   l/r  elev   dir | +cal-z | clock cross "
        "clear hoop  frame marks  ball score")
UNITS = ("                                     m      m     m       |     cm   deg   deg   deg   deg |     cm |    ms   deg "
         "   cm  /4      %         m")


def shutter_value(text: str) -> float:
    """'1/240' or '0.004' as seconds."""
    try:
        v = float(Fraction(text))
    except (ValueError, ZeroDivisionError):
        raise argparse.ArgumentTypeError(f"expected a shutter time such as 1/240, got {text!r}") from None
    if not 1e-5 < v < 0.05:
        raise argparse.ArgumentTypeError(f"a shutter time of {text} s is not one a phone uses")
    return v


def row_text(k: int, r: dict[str, object]) -> str:
    sd, ses = r["sd"], r["session_sd"]

    def f(v: float, scale: float = 1.0, width: int = 5, digits: int = 2) -> str:
        return f"{v * scale:{width}.{digits}f}" if np.isfinite(v) else " " * (width - 1) + "-"

    return (f"{k:2d}  {str(r['zone'])[:27]:27s} {r['from_front_wall_m']:6.2f} {r['from_backhand_wall_m']:6.2f} "
            f"{r['height_m']:5.2f}  {'tall' if r['portrait'] else 'wide'} | {f(sd['hand_z_m'], 100, 6)} "
            f"{f(sd['face_tilt_deg'])} {f(sd['face_lr_deg'])} {f(sd['launch_elev_deg'])} {f(sd['launch_dir_deg'])} | "
            f"{f(ses.get('hand_z_m', np.inf), 100, 6)} | {f(sd['delta_s'], 1e3)} {r['crossing_deg']:5.0f} "
            f"{100 * r['hand_clear_m']:5.0f}  {r['hoop_seen']:d}/4 {100 * r['frame_margin']:6.0f} {r['landmarks']:5d} "
            f"{r['clearance_m']:5.1f} {f(r['score'])}")


def tape_text(r: dict[str, object]) -> str:
    return (f"{r['from_front_wall_m']:.2f} m from the front wall, {r['from_backhand_wall_m']:.2f} m from the backhand "
            f"side wall, lens {r['height_m']:.2f} m above the floor")


def recommendation(scene: Scene, rows: list[dict[str, object]], device: str) -> list[str]:
    """The one position to use and the reason, in plain words."""
    good = [r for r in rows if r["eligible"]]
    if not good:
        return ["RECOMMENDATION", "  None of the positions tried passes every check. See the reasons in the table above."]
    best = good[0]
    aim = to_tape(np.asarray(best["aim"]), "R")
    other = next((r for r in good if r["zone"] != best["zone"]), None)
    sd = best["sd"]
    lines = [
        "RECOMMENDATION",
        f"  Stand the {device} {tape_text(best)},",
        f"  with its long side {'upright (portrait)' if best['portrait'] else 'level (landscape)'}. Point it at the "
        f"player's hips: the middle of the picture should be the",
        f"  spot {aim['from_front_wall_m']:.1f} m from the front wall and {aim['from_backhand_wall_m']:.1f} m from the "
        f"backhand side wall, {aim['height_m']:.1f} m above the floor.",
        "  Why:",
        f"  - From there its line of sight crosses the phone's at {best['crossing_deg']:.0f} degrees at the racket hand, "
        "so it sees along the court's length,",
        f"    the direction the phone is blind in. One swing's hand position along the court comes out to about "
        f"{100 * sd['hand_z_m']:.1f} cm (PREDICTED),",
        f"    the racket face to {sd['face_tilt_deg']:.1f} deg (open or closed) and {sd['face_lr_deg']:.1f} deg (left or "
        f"right), the ball's launch to {sd['launch_elev_deg']:.2f} and {sd['launch_dir_deg']:.2f} deg.",
        f"  - At contact the sight line to the racket hand clears the body by {100 * best['hand_clear_m']:.0f} cm and "
        f"{best['hoop_seen']} of the 4 hoop points are in view.",
        f"  - The whole swing fits with {100 * best['frame_margin']:.0f}% of the frame to spare, and {best['landmarks']} "
        "court landmarks are in view for the calibration.",
        f"  - A straight drive and its rebound pass no closer than {best['clearance_m']:.1f} m (the tool wants "
        f"{MIN_CLEARANCE_M:.0f} m or more).",
    ]
    if other is not None:
        lines.append(f"  The best position in another zone is the {other['zone']}, {tape_text(other)} "
                     f"(score {other['score']:.2f} against {best['score']:.2f}).")
    close = [r for r in good[1:] if r["score"] <= 1.10 * best["score"]]
    lines.append(f"  {len(close)} other position(s) score within 10% of it: precision changes little from spot to spot, "
                 "so being a hand's width off does not matter.")
    return lines


def shutter_block(scene: Scene, best: dict[str, object]) -> tuple[list[str], dict[str, object]]:
    """What the shutter time and the frame rate cost at one position."""
    swing = scene.swing()
    lines = ["", "WHAT THE SHUTTER AND THE FRAME RATE COST at the recommended position (per swing, PREDICTED)",
             "  second camera                        blur streak in pixels      hand-z  tilt   l/r  elev   dir  clock",
             "                                       wrist  racket tip  ball        cm   deg   deg   deg   deg     ms"]
    out = {}
    cases = [("240 fps, 1/1000 s (GhostCapture)", 240.0, APP_SHUTTER),
             ("240 fps, 1/240 s (stock Camera, ASSUMED)", 240.0, STOCK_SHUTTER),
             ("120 fps, 1/1000 s", 120.0, APP_SHUTTER), ("60 fps, 1/1000 s", 60.0, APP_SHUTTER)]
    for name, fps, sh in cases:
        r = evaluate(replace(scene, fps_b=fps, shutter_b=sh), swing, np.asarray(best["position"]), bool(best["portrait"]))
        b, sd = r["blur_px"], r["sd"]
        out[name] = {"blur_px": b, "sd": sd}
        lines.append(f"  {name:38s} {b['wrist']:5.1f} {b['racket_tip']:11.1f} {b['ball']:5.1f}   {100 * sd['hand_z_m']:7.2f} "
                     f"{sd['face_tilt_deg']:5.2f} {sd['face_lr_deg']:5.2f} {sd['launch_elev_deg']:5.2f} "
                     f"{sd['launch_dir_deg']:5.2f} {1e3 * sd['delta_s']:6.2f}")
    lines.append("  The blur streak is how far the point moves across the picture while the shutter is open. The noise "
                 "model adds")
    lines.append("  0.29 x streak to the detector's error along the motion (ASSUMED; see noise.py).")
    return lines, out


def report(scene: Scene, rows: list[dict[str, object]], top: int, show_all: bool, device: str) -> list[str]:
    a, c = to_tape(np.asarray(scene.phone), "R"), to_tape(np.asarray(scene.contact), "R")
    tr = scene.swing().truth()
    n = scene.setup
    lines = [
        "WHERE TO PUT THE SECOND CAMERA (python -m twoview.place). REPORT ONLY.",
        "Every number is PREDICTED by error propagation from a MOCK swing. Device numbers are ASSUMED. Nothing is MEASURED.",
        "",
        f"  phone (camera A)   {a['from_front_wall_m']:.2f} m from the front wall, {a['from_forehand_wall_m']:.2f} m from the "
        f"forehand side wall, lens {a['height_m']:.2f} m high, {scene.device_a.fov_deg:.1f} deg wide, 240 fps, "
        f"1/{1 / scene.shutter_a:.0f} s",
        f"  hitting spot       {c['from_front_wall_m']:.2f} m from the front wall, {c['from_forehand_wall_m']:.2f} m from the "
        f"forehand side wall, contact {c['height_m']:.2f} m high ({'right' if scene.hand == 'R' else 'left'}-hander)",
        f"  second camera      {scene.device_b.width} x {scene.device_b.height}, {scene.device_b.fov_deg:.1f} deg wide (ASSUMED), "
        f"{scene.fps_b:.0f} fps, shutter 1/{1 / scene.shutter_b:.0f} s, readout {1e3 * scene.device_b.readout_s:.1f} ms (ASSUMED)",
        f"  2D noise (ASSUMED) joints {n.joint_noise.floor_px} px and {100 * n.joint_noise.metric_m:.1f} cm, hoop "
        f"{n.hoop_noise.floor_px} px and {100 * n.hoop_noise.metric_m:.1f} cm, ball {n.ball_noise.floor_px} px and "
        f"{100 * n.ball_noise.metric_m:.1f} cm, plus blur; missing {100 * n.p_miss_joint:.0f}%, "
        f"{100 * n.p_miss_hoop:.0f}%, {100 * n.p_miss_ball:.0f}%",
        f"  the MOCK swing     wrist {tr['wrist_speed']:.1f} m/s, racket head {tr['head_speed']:.1f} m/s, ball "
        f"{tr['ball_speed']:.1f} m/s at contact",
        "",
        "RANKED POSITIONS, best first. Each row is the better of the two ways to hold the device there.",
        "  front, bhand, lens: metres from the front wall, from the backhand side wall, and lens height.",
        "  way: wide = long side level, tall = long side upright.",
        "  hand-z: sd of the racket hand's position along the court at contact. tilt, l/r: sd of the racket face's",
        "  open or closed angle and its left or right angle. elev, dir: sd of the ball's launch angles. All per swing.",
        "  +cal-z: what the court-line calibration adds to hand-z, the same for every swing of a session.",
        "  clock: sd of the clock offset after the wrist's motion refines it. cross: angle between the two sight lines.",
        f"  clear: gap between the sight line to the racket hand and the body at contact (wants {100 * MIN_SIGHT_CLEAR_M:.0f} cm).",
        "  hoop: hoop points in view at contact. frame: spare frame round the whole swing. marks: court landmarks in view.",
        f"  ball: closest a straight drive or its rebound passes (wants {MIN_CLEARANCE_M:.0f} m). score: rms of sd over a useful",
        f"  precision ({100 * TARGETS['hand_z_m']:.0f} cm, {TARGETS['face_tilt_deg']:.0f} deg face, "
        f"{TARGETS['launch_elev_deg']} deg ball), calibration included; lower is better.",
        "", HEAD, UNITS,
    ]
    good = [r for r in rows if r["eligible"]]
    shown = good if show_all else good[:top]
    lines += [row_text(k + 1, r) for k, r in enumerate(shown)]
    if not show_all:
        zones = {r["zone"] for r in shown}
        extra = []
        for r in good[top:]:
            if r["zone"] not in zones:
                zones.add(r["zone"])
                extra.append(row_text(good.index(r) + 1, r))
        if extra:
            lines += ["  ... best of each zone not shown above:"] + extra
    bad = [r for r in rows if not r["eligible"]]
    lines.append("")
    lines.append(f"{len(good)} of {len(rows)} positions pass every check. The other {len(bad)} fail for these reasons "
                 "(a position can fail for more than one):")
    counts: dict[str, int] = {}
    for r in bad:
        for w in r["why_not"]:
            key = w.split(" (")[0].split(" passes ")[0]
            key = "only some of the 4 hoop points are in view at contact" if key.startswith("only ") and "hoop" in key else key
            key = "too few court landmarks in view to calibrate" if "landmarks" in key else key
            key = "the racket hand is in view for too little of the swing" if "% of the swing" in key else key
            counts[key] = counts.get(key, 0) + 1
    lines += [f"  {v:3d}  {k}" for k, v in sorted(counts.items(), key=lambda kv: -kv[1])]
    if show_all:
        lines += ["", "POSITIONS THAT FAIL A CHECK", HEAD, UNITS]
        lines += [row_text(k + 1, r) + "   " + "; ".join(r["why_not"]) for k, r in enumerate(bad)]
    lines.append("")
    lines += recommendation(scene, rows, device)
    return lines


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m twoview.place", description=__doc__.split("\n\n")[0])
    ap.add_argument("--session-yaml", help="session.yaml with the phone, the hitting spot and the hand")
    ap.add_argument("--phone", help="X,Z,H of the phone: metres from the forehand side wall, from the front wall, height")
    ap.add_argument("--spot", help="X,Z,H of the hitting spot (H is the contact height)")
    ap.add_argument("--hand", default=None, choices=["R", "L", "r", "l"], help="racket hand (default R)")
    ap.add_argument("--fps", type=float, default=240.0, choices=[240.0, 120.0, 60.0], help="second camera's frame rate")
    ap.add_argument("--shutter", type=shutter_value, default=APP_SHUTTER, help="second camera's shutter, e.g. 1/240")
    ap.add_argument("--fov", type=float, default=IPAD.fov_deg, help="second camera's field of view in degrees (ASSUMED)")
    ap.add_argument("--top", type=int, default=15, help="rows of the ranked table to print")
    ap.add_argument("--all", action="store_true", help="print every position, with why the failing ones fail")
    ap.add_argument("--json", metavar="PATH", help="also write the full table as JSON to PATH")
    args = ap.parse_args(argv)
    try:
        hand, phone, spot = "R", from_tape(3.2, 9.5, 1.3), from_tape(1.0, 5.0, 0.6)
        if args.session_yaml:
            s = read_session(args.session_yaml)
            hand, phone, spot = s.hand, s.phone, s.contact
        hand = args.hand.upper() if args.hand else hand
        phone = parse_xzh(args.phone) if args.phone else phone
        spot = parse_xzh(args.spot) if args.spot else spot
        scene = Scene(phone=tuple(phone), contact=tuple(spot), hand=hand, fps_b=args.fps, shutter_b=args.shutter,
                      device_a=PHONE, device_b=replace(IPAD, fov_deg=args.fov))
        rows = survey(scene)
        device = "iPad"
        lines = report(scene, rows, args.top, args.all, device)
        good = [r for r in rows if r["eligible"]]
        extra: dict[str, object] = {}
        if good:
            more, extra = shutter_block(scene, good[0])
            lines += more
        if hand == "L":
            lines += ["", f"Left-hander: the backhand side wall is the RIGHT wall as you face the front wall "
                          f"({W:.2f} m wide court); every distance above already means that."]
    except TwoViewError as e:
        print(f"twoview.place: {e}", file=sys.stderr)
        return 2
    print("\n".join(lines))
    if args.json:
        keep = ("zone", "from_front_wall_m", "from_backhand_wall_m", "from_forehand_wall_m", "height_m", "portrait",
                "sd", "session_sd", "total_sd", "score", "eligible", "why_not", "crossing_deg", "hand_clear_m",
                "racket_clear_m", "hoop_seen", "frame_margin", "landmarks", "clearance_m", "blur_px", "aim")
        path = write_json(args.json, {"label": "PREDICTED from a MOCK swing; device numbers ASSUMED",
                                      "rows": [{k: r[k] for k in keep} for r in rows], "shutter_and_frame_rate": extra,
                                      "recommended": None if not good else {k: good[0][k] for k in keep}})
        print(f"\nwrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
