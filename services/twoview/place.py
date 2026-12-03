"""Where to stand the second camera: python -m twoview.place. REPORT ONLY. Owner: aryan.

For a grid of positions along the front wall, both side walls and the front corners, at lens heights
from 0.1 to 2.0 m, the tool works out by error propagation (design.py) how well a forehand drive at
the hitting spot would be measured, whether the body hides the racket hand or the racket at contact,
whether the swing fits in the frame, whether the court's lines can calibrate the camera, and how close
a straight drive and its rebound pass. It prints the ranking rule, a ranked table and one recommendation,
with how close drives pulled or sliced off line pass (reported, not ranked). --at reports named positions.

Every number is PREDICTED from a MOCK swing. Device numbers are ASSUMED. Nothing is MEASURED.
"""

from __future__ import annotations

import argparse
import sys
import textwrap
from dataclasses import replace
from fractions import Fraction

import numpy as np

from twoview.camera import IPAD, PHONE
from twoview.court import W, from_tape, parse_xzh, to_tape
from twoview.design import (BALL_COMFORT_M, HEIGHTS_M, MIN_CLEARANCE_M, MIN_CROSSING_DEG, MIN_LANDMARKS,
                            MIN_SEEN_SHARE, MIN_SIGHT_CLEAR_M, PULL_DEG, PULL_NEAR_M, SIGHT_COMFORT_M, SLICE_DEG,
                            STRESS_FOV, STRESS_TURN_DEG, TARGETS, Scene, candidates, evaluate, stand_for,
                            survey_and_check)
from twoview.errors import InputError, TwoViewError
from twoview.io import read_session, write_json

APP_SHUTTER = 1.0 / 1000.0  # GhostCapture's shutter
STOCK_SHUTTER = 1.0 / 240.0  # the stock Camera app in slow motion indoors. ASSUMED
SECOND_DEVICE = "iPad Pro 11-inch with GhostCapture"
WIDTH = 118  # columns the sentences are wrapped to
HEAD = (" #  zone                         front  bhand  lens  way | hand-z  tilt   l/r  elev   dir | +cal-z  clock "
        "| cross clear worst hoop frame marks  ball | score margin  weakest point")
UNITS = ("                                     m      m     m       |     cm   deg   deg   deg   deg |     cm     ms "
         "|   deg    cm    cm   /4     %           m |")
JSON_KEYS = ("zone", "from_front_wall_m", "from_backhand_wall_m", "from_forehand_wall_m", "height_m", "stand",
             "portrait", "aim", "sd", "session_sd", "total_sd", "score", "margin", "limited_by", "ratios", "eligible",
             "why_not", "crossing_deg", "hand_clear_m", "hand_nearest", "racket_clear_m", "stress_clear_m",
             "stress_nearest", "stress_frame", "stress", "hoop_seen", "frame_margin", "landmarks", "clearance_m",
             "mishit_clear_m", "pull_within_reach_deg", "blur_px")
# Plain words for the body model's capsules. In the MOCK stance the leg nearer the front wall is the front leg.
PART_WORDS = {"torso": "the torso", "head": "the head", "racket upper arm": "the racket arm above the elbow",
              "racket forearm": "the racket forearm", "other upper arm": "the other arm",
              "other forearm": "the other arm", "left thigh": "the front leg", "left shank": "the front leg",
              "right thigh": "the back leg", "right shank": "the back leg"}


def shutter_value(text: str) -> float:
    """'1/240' or '0.004' as seconds."""
    try:
        v = float(Fraction(text))
    except (ValueError, ZeroDivisionError):
        raise argparse.ArgumentTypeError(f"expected a shutter time such as 1/240, got {text!r}") from None
    if not 1e-5 < v < 0.05:
        raise argparse.ArgumentTypeError(f"a shutter time of {text} s is not one a phone uses")
    return v


def para(text: str, first: str = "  ", rest: str | None = None) -> list[str]:
    """A sentence or two wrapped to WIDTH columns."""
    return textwrap.wrap(text, width=WIDTH, initial_indent=first, subsequent_indent=first if rest is None else rest)


def _num(v: float, scale: float = 1.0, width: int = 5, digits: int = 2) -> str:
    return f"{v * scale:{width}.{digits}f}" if np.isfinite(v) else " " * (width - 1) + "-"


def row_text(k: int, r: dict[str, object]) -> str:
    sd, ses = r["sd"], r["session_sd"]
    where = (f"{k:2d}  {str(r['zone'])[:27]:27s} {r['from_front_wall_m']:6.2f} {r['from_backhand_wall_m']:6.2f} "
             f"{r['height_m']:5.2f}  {'tall' if r['portrait'] else 'wide'}")
    per_swing = (f"{_num(sd['hand_z_m'], 100, 6)} {_num(sd['face_tilt_deg'])} {_num(sd['face_lr_deg'])} "
                 f"{_num(sd['launch_elev_deg'])} {_num(sd['launch_dir_deg'])}")
    session = f"{_num(ses.get('hand_z_m', np.inf), 100, 6)} {_num(sd['delta_s'], 1e3, 6)}"
    checks = (f"{r['crossing_deg']:5.0f} {100 * r['hand_clear_m']:5.0f} {100 * r['stress_clear_m']:5.0f}  "
              f"{r['hoop_seen']:d}/4 {100 * r['frame_margin']:5.0f} {r['landmarks']:5d} {r['clearance_m']:5.1f}")
    return (f"{where} | {per_swing} | {session} | {checks} | {_num(r['score'])} {_num(r['margin'], 1.0, 6)}  "
            f"{r['limited_by']}")


def tape_text(r: dict[str, object]) -> str:
    return (f"{r['from_front_wall_m']:.2f} m from the front wall, {r['from_backhand_wall_m']:.2f} m from the backhand "
            f"side wall, lens {r['height_m']:.2f} m above the floor")


def pull_short(r: dict[str, object]) -> str:
    """The smallest pulled drive that passes within reach of the lens, in a few words ('' when not worked out)."""
    pull = (r.get("mishit_clear_m") or {}).get("pull", {})
    if not pull:
        return ""
    d = r.get("pull_within_reach_deg")
    if d is None:
        return f"no drive pulled up to {max(pull)} deg passes within {PULL_NEAR_M:.0f} m"
    return f"a drive pulled {d} deg towards the middle passes {pull[d]:.2f} m from the lens"


def mishit_text(r: dict[str, object]) -> str:
    """How close drives that go off line pass the lens: reported beside the margin, not part of it."""
    c = r.get("mishit_clear_m") or {}
    if not c:
        return "A loose cross-court can still reach it."
    d = r.get("pull_within_reach_deg")
    first = (f"a drive pulled {d} deg towards the middle of the court is the first to pass within "
             f"{PULL_NEAR_M:.0f} m of the lens ({c['pull'][d]:.2f} m)" if d is not None
             else f"no drive pulled up to {max(c['pull'])} deg towards the middle passes within {PULL_NEAR_M:.0f} m")
    pulls = ", ".join(f"{k} deg {v:.1f} m" for k, v in sorted(c["pull"].items()))
    slices = ", ".join(f"{k} deg {v:.1f} m" for k, v in sorted(c["slice"].items()))
    return (f"Mis-hits (reported, not in the margin): {first}. Closest pass of a drive pulled towards the middle: "
            f"{pulls}. Sliced towards the forehand side wall: {slices}.")


def ratio_lines(r: dict[str, object]) -> list[str]:
    """The four ratios behind a position's margin, each with the numbers it is made of."""
    q, sd, tot = r["ratios"], r["sd"], r["total_sd"]
    hang = "                    "
    return (
        para(f"- precision  {q['precision']:5.2f}: score {r['score']:.2f}. One swing gives the racket hand's place "
             f"along "
             f"the court to {100 * sd['hand_z_m']:.1f} cm ({100 * tot['hand_z_m']:.1f} cm with the calibration's "
             f"share), "
             f"the racket face to {sd['face_tilt_deg']:.1f} deg (open or closed) and {sd['face_lr_deg']:.1f} deg (left "
             f"or right), the ball's launch to {sd['launch_elev_deg']:.2f} and {sd['launch_dir_deg']:.2f} deg. The two "
             f"sight lines cross at {r['crossing_deg']:.0f} degrees at the racket hand.", "  ", hang)
        + para(f"- sight line {q['sight line']:5.2f}: at contact the sight line to the racket hand clears the body by "
               f"{100 * r['hand_clear_m']:.0f} cm (the nearest part is {PART_WORDS[r['hand_nearest']]}), and the hand "
               f"and strings by {100 * r['stress_clear_m']:.0f} cm in the worst stress case (nearest: "
               f"{PART_WORDS[r['stress_nearest']]}; comfortable from {100 * SIGHT_COMFORT_M:.0f} cm). "
               f"{r['hoop_seen']} of the 4 hoop points are in view at contact.", "  ", hang)
        + para(f"- frame      {q['frame']:5.2f}: the whole swing fits with {100 * r['frame_margin']:.0f}% of the "
               f"frame to "
               f"spare, {100 * r['stress_frame']:.0f}% in the worst stress case.", "  ", hang)
        + para(f"- ball       {q['ball']:5.2f}: a straight drive (within about 5 deg of the planted line) and its "
               f"rebound pass no closer than {r['clearance_m']:.1f} m (comfortable from {BALL_COMFORT_M:.0f} m). "
               + mishit_text(r), "  ", hang)
        + para(f"{r['landmarks']} court landmarks can be clicked from there for the calibration."))


def loses_text(r: dict[str, object], best: dict[str, object]) -> str:
    """What a position gives up, and gains, against the recommended one."""
    return (f"the racket hand along the court to {100 * r['sd']['hand_z_m']:.1f} cm against "
            f"{100 * best['sd']['hand_z_m']:.1f} cm; the sight line to the racket hand clears the body by "
            f"{100 * r['hand_clear_m']:.0f} cm (nearest: {PART_WORDS[r['hand_nearest']]}) against "
            f"{100 * best['hand_clear_m']:.0f} cm (nearest: {PART_WORDS[best['hand_nearest']]}), and in the worst "
            f"stress case by {100 * r['stress_clear_m']:.0f} cm (nearest: {PART_WORDS[r['stress_nearest']]}) against "
            f"{100 * best['stress_clear_m']:.0f} cm; the ball passes no closer than {r['clearance_m']:.1f} m against "
            f"{best['clearance_m']:.1f} m")


def reason_key(why: str) -> str:
    """A failed check's reason without its numbers, so reasons can be counted."""
    key = why.split(" (")[0].split(" passes ")[0]
    if key.startswith("only ") and "hoop" in key:
        return "fewer than 3 of the 4 hoop points are in view at contact"
    if "landmarks" in key:
        return f"fewer than {MIN_LANDMARKS} court landmarks can be clicked"
    if "% of the swing" in key:
        return "the racket hand is in view for too little of the swing"
    if "too like the phone" in key:
        return "its view is too like the phone's"
    if "on the floor" in key:
        return "on the floor it looks straight out from the wall and the swing is not in that picture"
    if key.startswith("a straight drive"):
        return f"a straight drive or its rebound passes closer than {MIN_CLEARANCE_M:.0f} m"
    if key.startswith("the sight line"):
        return f"a sight line to the hand or racket passes within {100 * MIN_SIGHT_CLEAR_M:.0f} cm of the body"
    return key


def reason_counts(rows: list[dict[str, object]]) -> list[tuple[str, int]]:
    counts: dict[str, int] = {}
    for r in rows:
        for w in r["why_not"]:
            counts[reason_key(w)] = counts.get(reason_key(w), 0) + 1
    return sorted(counts.items(), key=lambda kv: -kv[1])


def stand_lines(rows: list[dict[str, object]]) -> list[str]:
    """The best position for each lens height, said with what the device has to stand on."""
    lines = ["THE BEST POSITION FOR EACH THING THE DEVICE CAN STAND ON"]
    for h in sorted({float(r["height_m"]) for r in rows}):
        at = [r for r in rows if float(r["height_m"]) == h]
        ok = [r for r in at if r["eligible"]]
        head = f"lens {h:.2f} m ({stand_for(h)}):"
        if ok:
            r = ok[0]
            lines += para(f"{head} {r['zone']}, {r['from_front_wall_m']:.2f} m from the front wall, "
                          f"{r['from_backhand_wall_m']:.2f} m from the backhand side wall. Margin {r['margin']:.2f} "
                          f"(weakest point: {r['limited_by']}), score {r['score']:.2f}.", "  ", "    ")
        else:
            top = "; ".join(f"{k} ({v} of {len(at)})" for k, v in reason_counts(at)[:3])
            lines += para(f"{head} no position passes. Most common reasons: {top}.", "  ", "    ")
    return lines


def corner_lines(rows: list[dict[str, object]], best: dict[str, object]) -> list[str]:
    """The front corner on the backhand side against the recommended position."""
    corner = [r for r in rows if "corner" in str(r["zone"]) and "backhand" in str(r["zone"])]
    if not corner:
        return []
    c = corner[0]
    lines = ["THE FRONT CORNER ON THE BACKHAND SIDE (the spot a straight forehand drive reaches least)"]
    if c is best:
        return lines + ["  It is the recommended position."]
    if c["eligible"]:
        lines += para(f"Its best lens height is {c['height_m']:.2f} m ({c['stand']}), long side "
                      f"{'upright' if c['portrait'] else 'level'}: margin {c['margin']:.2f} against "
                      f"{best['margin']:.2f} "
                      f"for the recommended position. Its weakest point: {c['limited_by']}.")
    else:
        lines += para(f"No lens height there passes every check. The nearest is {c['height_m']:.2f} m ({c['stand']}): "
                      f"{'; '.join(c['why_not'])}.")
    lines += para(f"Against the recommended position: {loses_text(c, best)}.")
    lines += para("So the corner is the safest spot and measures as well, but from there the player's own body nearly "
                  "covers the racket hand. Use it only if the look test passes: stand at the hitting spot at "
                  "contact, and "
                  "have someone look from where the lens will be. They must see the racket hand and the whole racket "
                  "head clear of the body by a hand's width.")
    return lines


def recommendation(rows: list[dict[str, object]], device: str) -> list[str]:
    """The one position to use, the reason in plain words, and the alternatives worth knowing."""
    good = [r for r in rows if r["eligible"]]
    if not good:
        return ["RECOMMENDATION"] + para("None of the positions tried passes every check. See the reasons above, run "
                                         "with --all to see each position's reasons, or try another hitting spot.")
    best = good[0]
    aim = to_tape(np.asarray(best["aim"]), "R")
    lines = ["RECOMMENDATION (row 1 of the table)"]
    lines += para(f"Stand the {device} {tape_text(best)}. That height needs {best['stand']}. Hold it with its long "
                  f"side "
                  f"{'upright (portrait)' if best['portrait'] else 'level (landscape)'}.")
    lines += para(f"Point it at the player's belt: the middle of the picture should be the spot "
                  f"{aim['from_front_wall_m']:.1f} m from the front wall and {aim['from_backhand_wall_m']:.1f} m from "
                  f"the backhand side wall, {aim['height_m']:.1f} m above the floor.")
    lines += para(f"Why this one: of the {len(good)} positions that pass every check it has the largest margin, "
                  f"{best['margin']:.2f}. Its weakest point is {best['limited_by']}. Its four ratios:")
    lines += ratio_lines(best)
    if best.get("mishit_clear_m"):
        lines += para("Pulled drives are not in the margin. To keep the lens farther from them, move it towards the "
                      "backhand side wall and check that spot with --at X,Z,H (X: metres from the forehand side "
                      "wall).")
    if len(good) > 1:
        n = good[1]
        more = f"; {pull_short(n)}" if pull_short(n) else ""
        lines += para(f"Runner-up (row 2): {n['zone']}, {tape_text(n)} ({n['stand']}): margin {n['margin']:.2f}, "
                      f"weakest point {n['limited_by']}{more}.")
    lines += [""] + stand_lines(rows)
    corner = corner_lines(rows, best)
    if corner:
        lines += [""] + corner
    lines += ["", "HOW THE RECOMMENDED POSITION HOLDS UP WHEN THE PLAYER STANDS DIFFERENTLY (stress cases, PREDICTED)",
              "  case                                              sight line clear of the body    spare frame"
              "    nearest body part"]
    for c in best["stress"]:
        clear = "-" if c["clear_m"] is None else f"{100 * c['clear_m']:.0f} cm"
        frame = "-" if c["frame"] is None else f"{100 * c['frame']:.0f}%"
        part = "-" if c["nearest"] is None else PART_WORDS[c["nearest"]]
        lines.append(f"  {c['case']:48s} {clear:>29s} {frame:>14s}    {part}")
    return lines


def asked_lines(rows: list[dict[str, object]]) -> list[str]:
    """The positions named with --at, evaluated like the table's rows but not ranked."""
    if not rows:
        return []
    lines = ["", "POSITIONS YOU ASKED ABOUT (--at): evaluated like the table, not ranked (PREDICTED)"]
    for r in rows:
        verdict = "passes every check" if r["eligible"] else "FAILS: " + "; ".join(r["why_not"])
        lines += para(f"{tape_text(r)} ({r['stand']}), long side {'upright' if r['portrait'] else 'level'}: "
                      f"{verdict}. Margin {r['margin']:.2f} (weakest point: {r['limited_by']}), score "
                      f"{r['score']:.2f}.", "  ", "    ")
        lines += ratio_lines(r)
    return lines


def shutter_block(scene: Scene, best: dict[str, object]) -> tuple[list[str], dict[str, object]]:
    """What the shutter time and the frame rate cost at one position."""
    swing = scene.swing()
    lines = ["", "WHAT THE SHUTTER AND THE FRAME RATE COST at the recommended position (per swing, PREDICTED)",
             "  second camera                               blur streak in pixels    hand-z  tilt   l/r  elev   dir  "
             "clock",
             "                                              wrist  racket tip  ball      cm   deg   deg   deg   deg  "
             "   ms"]
    out = {}
    cases = [("240 fps, 1/1000 s (GhostCapture, the plan)", 240.0, APP_SHUTTER),
             ("240 fps, 1/240 s (stock Camera, ASSUMED)", 240.0, STOCK_SHUTTER),
             ("120 fps, 1/1000 s", 120.0, APP_SHUTTER), ("60 fps, 1/1000 s", 60.0, APP_SHUTTER)]
    for name, fps, sh in cases:
        r = evaluate(replace(scene, fps_b=fps, shutter_b=sh), swing, np.asarray(best["position"]),
                     bool(best["portrait"]))
        b, sd = r["blur_px"], r["sd"]
        out[name] = {"blur_px": b, "sd": sd}
        lines.append(f"  {name:43s} {b['wrist']:5.1f} {b['racket_tip']:11.1f} {b['ball']:5.1f} "
                     f"{_num(sd['hand_z_m'], 100, 7)} {_num(sd['face_tilt_deg'])} {_num(sd['face_lr_deg'])} "
                     f"{_num(sd['launch_elev_deg'])} {_num(sd['launch_dir_deg'])} {_num(sd['delta_s'], 1e3, 6)}")
    lines += para("The blur streak is how far the point moves across the picture while the shutter is open. The noise "
                  "model adds 0.29 x streak to the detector's error along the motion (ASSUMED; see noise.py). The 120 "
                  "and 60 fps rows are the prediction only: bar T6 checks the prediction at 240 fps, and validate's T4 "
                  "rows show what the lower rates really do.")
    return lines, out


def rule_lines(scene: Scene) -> list[str]:
    """The ranking rule, in full, as the tool applies it."""
    b, bh = "     - ", "       "
    lines = ["HOW POSITIONS ARE RANKED", "  1. A position is ranked only if it passes every check:"]
    lines += para(f"the body does not hide the racket hand at contact, and the sight lines to the hand and to the "
                  f"strings clear the body by {100 * MIN_SIGHT_CLEAR_M:.0f} cm or more", b, bh)
    lines += para(f"the racket hand is in view for {100 * MIN_SEEN_SHARE:.0f}% of the swing or more, and 3 or 4 of the "
                  "hoop's 4 points are in view at contact", b, bh)
    lines += para(f"the whole swing fits in the picture with {100 * scene.margin:.0f}% of the frame to spare", b, bh)
    lines += para(f"{MIN_LANDMARKS} or more court landmarks can be clicked, so the court's lines can calibrate the "
                  f"camera. "
                  f"A painted line must look {scene.min_line_px:.0f} pixel thick or more to count: from a lens near "
                  f"the "
                  "floor the floor's lines are thinner than that", b, bh)
    lines += para(f"a straight drive and its rebound pass {MIN_CLEARANCE_M:.0f} m away or more", b, bh)
    lines += para(f"the two sight lines cross at {MIN_CROSSING_DEG:.0f} degrees or more (the accuracy check T4 covers "
                  "only that)", b, bh)
    lines += para("on the floor the device leans on the wall behind it, so it looks straight out from that wall and "
                  "the "
                  "swing must be in that picture (in a corner it leans on both walls and can be turned; on a chair "
                  "or a "
                  "tripod it can be turned any way)", b, bh)
    lines += para("2. Positions that pass are ranked by MARGIN, the largest first. Margin is the smallest of four "
                  "ratios. Each ratio is 1.0 when it is just comfortable, and bigger is better:", "  ", "     ")
    lines += para(f"precision   1 / score. Score is the rms of (sd / useful precision) over the five numbers: "
                  f"{100 * TARGETS['hand_z_m']:.0f} cm for the hand, {TARGETS['face_tilt_deg']:.0f} deg for the face "
                  f"angles, {TARGETS['launch_elev_deg']} deg for the ball's angles, the calibration's share "
                  f"included. A "
                  "lower score is better.", bh, bh + "            ")
    lines += para(f"sight line  the gap between the body and the sight line to the hand or strings in the worst stress "
                  f"case, over {100 * SIGHT_COMFORT_M:.0f} cm", bh, bh + "            ")
    lines += para(f"frame       the spare frame in the worst stress case, over {100 * scene.margin:.0f}%", bh)
    lines += para(f"ball        how far a straight drive (within about 5 degrees of the planted line) or its rebound "
                  f"passes, over {BALL_COMFORT_M:.0f} m", bh, bh + "            ")
    lines += para(f"Mis-hits (ASSUMED angles) are reported for the recommended position but are NOT in the margin: "
                  f"drives pulled {', '.join(str(d) for d in PULL_DEG)} degrees towards the middle of the court and "
                  f"sliced {' and '.join(str(d) for d in SLICE_DEG)} degrees towards the forehand side wall, with the "
                  f"smallest pull that passes within {PULL_NEAR_M:.0f} m of the lens.", "     ")
    lines += para(f"Stress cases (ASSUMED): the body turned {STRESS_TURN_DEG:.0f} degrees either way, the player 0.5 m "
                  "nearer or farther along the court or 0.3 m either way across it, and a field of view "
                  f"{100 * (1 - STRESS_FOV):.0f}% narrower than assumed.", "     ")
    lines += para("The table is NOT ranked by score. Precision changes little from spot to spot (see the score "
                  "column), "
                  "so a position that measures 5% better but loses sight of the racket hand when the player turns is "
                  "the worse choice.", "     ")
    lines += para("What each lens height needs: 0.10 m the floor (leaning on the wall), 0.50 m a chair, 1.00 m a "
                  "tripod "
                  "or a high stool, 1.50 and 2.00 m a tripod.")
    return lines


def legend_lines() -> list[str]:
    return (["RANKED POSITIONS: the largest margin first. Each row is the better of the two ways to hold the device."]
            + para("front, bhand, lens: metres from the front wall, from the backhand side wall, and lens height. way: "
                   "wide = long side level, tall = long side upright. hand-z: sd of the racket hand's position along "
                   "the court at contact. tilt, l/r: sd of the racket face's open or closed angle and its left or "
                   "right "
                   "angle. elev, dir: sd of the ball's launch angles. All per swing. +cal-z: what the court-line "
                   "calibration adds to hand-z, the same for every swing of a session. clock: sd of the clock offset "
                   "after the wrist's motion refines it. cross: angle between the two sight lines. clear: gap between "
                   "the sight line to the racket hand and the body at contact. worst: the same gap (hand or strings) "
                   "in "
                   "the worst stress case. hoop: hoop points in view at contact. frame: spare frame round the swing. "
                   "marks: court landmarks that can be clicked. ball: closest a straight drive (within about 5 deg "
                   "of the planted line) or its rebound passes. "
                   "score: precision alone, lower is better. margin: what the table is ranked by, higher is better."))


def report(scene: Scene, rows: list[dict[str, object]], top: int, show_all: bool, device: str) -> list[str]:
    a, c = to_tape(np.asarray(scene.phone), "R"), to_tape(np.asarray(scene.contact), "R")
    tr = scene.swing().truth()
    n, dev = scene.setup, scene.device_b
    lines = ["WHERE TO PUT THE SECOND CAMERA (python -m twoview.place). REPORT ONLY."]
    lines += para("Every number is PREDICTED by error propagation from a MOCK swing. Device numbers are ASSUMED. "
                  "Nothing is MEASURED.", "")
    lines.append("")
    hang = "                     "
    lines += para(f"phone (camera A)   {a['from_front_wall_m']:.2f} m from the front wall, "
                  f"{a['from_forehand_wall_m']:.2f} m from the forehand side wall, lens {a['height_m']:.2f} m high, "
                  f"{scene.device_a.fov_deg:.1f} deg wide, 240 fps, 1/{1 / scene.shutter_a:.0f} s", "  ", hang)
    lines += para(f"hitting spot       {c['from_front_wall_m']:.2f} m from the front wall, "
                  f"{c['from_forehand_wall_m']:.2f} m from the forehand side wall, contact {c['height_m']:.2f} m high "
                  f"({'right' if scene.hand == 'R' else 'left'}-hander)", "  ", hang)
    lines += para(f"second camera      {device}: {dev.width} x {dev.height}, {dev.fov_deg:.1f} deg wide (ASSUMED), "
                  f"{scene.fps_b:.0f} fps, shutter 1/{1 / scene.shutter_b:.0f} s, readout {1e3 * dev.readout_s:.1f} ms "
                  "(ASSUMED)", "  ", hang)
    lines += para(f"2D noise (ASSUMED) joints {n.joint_noise.floor_px} px and {100 * n.joint_noise.metric_m:.1f} cm, "
                  f"hoop "
                  f"{n.hoop_noise.floor_px} px and {100 * n.hoop_noise.metric_m:.1f} cm, ball "
                  f"{n.ball_noise.floor_px} px "
                  f"and {100 * n.ball_noise.metric_m:.1f} cm, plus blur; missing {100 * n.p_miss_joint:.0f}%, "
                  f"{100 * n.p_miss_hoop:.0f}%, {100 * n.p_miss_ball:.0f}%", "  ", hang)
    lines += para(f"the MOCK swing     wrist {tr['wrist_speed']:.1f} m/s, racket head {tr['head_speed']:.1f} m/s, ball "
                  f"{tr['ball_speed']:.1f} m/s at contact", "  ", hang)
    lines += [""] + rule_lines(scene) + [""] + legend_lines() + ["", HEAD, UNITS]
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
    lines += para(f"{len(good)} of {len(rows)} positions pass every check. The other {len(bad)} fail for these reasons "
                  "(a position can fail for more than one):", "")
    lines += [f"  {v:3d}  {k}" for k, v in reason_counts(bad)]
    if show_all:
        lines += ["", "POSITIONS THAT FAIL A CHECK", HEAD, UNITS]
        lines += [row_text(k + 1, r) + "   FAILS: " + "; ".join(r["why_not"]) for k, r in enumerate(bad)]
    return lines + [""] + recommendation(rows, device)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m twoview.place", description=__doc__.split("\n\n")[0])
    ap.add_argument("--session-yaml", help="session.yaml with the phone, the hitting spot and the hand")
    ap.add_argument("--phone",
                    help="X,Z,H of the phone: metres from the forehand side wall, from the front wall, height")
    ap.add_argument("--spot", help="X,Z,H of the hitting spot (H is the contact height)")
    ap.add_argument("--hand", default=None, choices=["R", "L", "r", "l"], help="racket hand (default R)")
    ap.add_argument("--fps", type=float, default=240.0, choices=[240.0, 120.0, 60.0],
                    help="second camera's frame rate (default 240, what GhostCapture records)")
    ap.add_argument("--shutter", type=shutter_value, default=APP_SHUTTER,
                    help="second camera's shutter (default 1/1000, GhostCapture's; the stock Camera app is near 1/240)")
    ap.add_argument("--fov", type=float, default=IPAD.fov_deg,
                    help="second camera's field of view in degrees (ASSUMED; the sidecar's video.field_of_view_deg)")
    ap.add_argument("--heights", default=None, help="lens heights to try, e.g. 0.5,1.0 (default 0.1,0.5,1.0,1.5,2.0)")
    ap.add_argument("--zone", default=None, help="only positions whose zone holds this text, e.g. 'front'")
    ap.add_argument("--top", type=int, default=15, help="rows of the ranked table to print")
    ap.add_argument("--all", action="store_true", help="print every position, with why the failing ones fail")
    ap.add_argument("--at", action="append", default=None, metavar="X,Z,H",
                    help="also report this second-camera position, X,Z,H like --phone (metres from the forehand side "
                         "wall, from the front wall, lens height); may be given more than once; not ranked")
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
        try:
            heights = HEIGHTS_M if args.heights is None else tuple(float(h) for h in args.heights.split(","))
        except ValueError:
            raise InputError(f"--heights takes numbers separated by commas, such as 0.5,1.0; got "
                             f"{args.heights!r}.") from None
        spots = [c for c in candidates(heights) if args.zone is None or args.zone.lower() in c[0].lower()]
        if not spots:
            raise InputError(f"no zone holds the text {args.zone!r}. The zones are: "
                             + ", ".join(sorted({c[0] for c in candidates(heights)})) + ".")
        asked = [("asked (--at)", parse_xzh(t)) for t in (args.at or [])]
        scene = Scene(phone=tuple(phone), contact=tuple(spot), hand=hand, fps_b=args.fps, shutter_b=args.shutter,
                      device_a=PHONE, device_b=replace(IPAD, fov_deg=args.fov))
        rows, asked_rows = survey_and_check(scene, heights, spots, asked)
        lines = report(scene, rows, args.top, args.all, SECOND_DEVICE) + asked_lines(asked_rows)
        good = [r for r in rows if r["eligible"]]
        extra: dict[str, object] = {}
        if good:
            more, extra = shutter_block(scene, good[0])
            lines += more
        if hand == "L":
            lines += [""] + para(f"Left-hander: the backhand side wall is the RIGHT wall as you face the front wall "
                                 f"({W:.2f} m wide court); every distance above already means that.", "")
    except TwoViewError as e:
        print(f"twoview.place: {e}", file=sys.stderr)
        return 2
    print("\n".join(lines))
    if args.json:
        path = write_json(args.json, {"label": "PREDICTED from a MOCK swing; device numbers ASSUMED",
                                      "ranked_by": "margin, the largest first, among positions that pass every check",
                                      "rows": [{k: r[k] for k in JSON_KEYS} for r in rows],
                                      "shutter_and_frame_rate": extra,
                                      "asked": [{k: r[k] for k in JSON_KEYS} for r in asked_rows],
                                      "recommended": None if not good else {k: good[0][k] for k in JSON_KEYS}})
        print(f"\nwrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
