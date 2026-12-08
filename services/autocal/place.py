"""From frames to a suggested phone block and wall_px block, labelled and report only. Owner: aryan.

    python -m autocal.place --clip CLIP [--fov DEG] [--hand right] [--spot A] --out FOLDER
    python -m autocal.place --image FRAME.png [--fov DEG] [--hand right] [--spot A] --out FOLDER

It writes new files suggested.json and suggested.yaml into FOLDER and nothing else, anywhere; it never overwrites
a file. The numbers are PREDICTED (autocal's output for a real recording; MOCK when the frame is simulated). The
yaml is for comparing with your tape and your hand clicks. Never paste it into a session.yaml or pilot_eye.yaml
that the trials or results.json use: the measuring code would then take PREDICTED numbers for tape and clicks.
Each printed block carries a `source:` key saying so, so the label survives a paste. autocal never edits those
files. The wall points' sd_px is not calibrated (about 3.6 times too small in simulation, MOCK; validate's A4
REPORT row prints the wall points' z sd).
Exit codes: 0 found, 3 not found (nothing suggested), 2 a bad input or path (including an output that exists).
"""

from __future__ import annotations

import argparse
import sys
from typing import Any

import numpy as np

from autocal import court as ct
from autocal import lines as ln
from autocal import solve as sv
from autocal.camera import NOMINAL_FOV_DEG, focal_from_fov
from autocal.errors import AutocalError
from autocal.labels import ASSUMED, MOCK, PREDICTED, fit_width, stamp

WALL_SD_NOTE = ("sd_px is not calibrated: about 3.6 times too small in simulation (MOCK; validate's A4 REPORT row "
                "prints the wall points' z sd)")


def source(label: str) -> str:
    """The key that travels inside each suggested block, so a pasted block still says what it is."""
    return f"autocal {label} (not tape, not hand clicks)"


def place(frames: list[np.ndarray], fov_deg: float | None, st: sv.Settings = sv.DEFAULT) -> sv.Solution:
    """Solve the phone from one or a few frames of one clip. fov_deg is the sidecar's, or None for nominal."""
    img = ln.combine(frames)
    h, w = img.shape[:2]
    told = fov_deg is not None
    focal = focal_from_fov(w, h, fov_deg if told else NOMINAL_FOV_DEG)
    return sv.solve(ln.features(img), focal, told, st)


def suggestion(sol: sv.Solution, hand: str = "right", spot: str = "A", label: str = PREDICTED,
               fov_source: str = "") -> tuple[dict[str, Any], str]:
    """The labelled report and the yaml text of the suggested phone and wall_px blocks."""
    base = {"what": "autocal suggestion: the phone placed from the court lines", "found": sol.found,
            "why": sol.why, "hand": hand, "spot": spot, "focal_prior": {
                "focal_px": sol.focal_prior_px, "rel_sd": sol.focal_rel_sd,
                "source": fov_source or f"nominal iPhone field of view {NOMINAL_FOV_DEG} deg ({ASSUMED})"},
            "court_dimensions": ct.DIMENSIONS}
    if not sol.found or sol.cam is None:
        return stamp(base, label), (f"# autocal ({label}, report_only): not found. {sol.why}\n"
                                    "# Nothing is suggested: measure the phone with a tape.\n")
    C, sd = sol.cam.C, sol.position_sd_m
    block = ct.to_phone_block(C, hand)
    sd_block = {"from_front_wall_m": float(sd[2]), "from_forehand_wall_m": float(sd[0]), "height_m": float(sd[1])}
    phone = {"label": label, "report_only": True, "source": source(label),
             **{k: round(v, 3) for k, v in block.items()}, "sd_m": {k: round(v, 3) for k, v in sd_block.items()}}
    wall = {n: {"px": [round(v, 1) for v in d["px"]], "sd_px": [round(v, 2) for v in d["sd_px"]],
                "in_frame": d["in_frame"]} for n, d in sol.wall_px.items()}
    report = stamp({**base, "phone": phone, "wall_px": {spot: {"source": source(label), **wall}},
                    "wall_px_sd_note": WALL_SD_NOTE,
                    "camera": {"focal_px": sol.cam.f, "k1": sol.cam.k1, "cx": sol.cam.cx, "cy": sol.cam.cy,
                               **sol.details},
                    "fit": {"rms_px": sol.rms_px, "lines_matched": list(sol.lines_matched),
                            "directions": list(sol.groups), "match_share": sol.match_share,
                            "score": sol.score, "runner_up_score": sol.runner_up_score,
                            "paint_offsets_m": sol.band_offsets_m}}, label)
    lines = [f"# autocal suggestion ({label}, report_only: true). Compare with your tape and hand clicks.",
             "# Never paste these blocks into a session.yaml or pilot_eye.yaml that the trials or results.json use.",
             f"# Lens position sd (m): from front wall {sd_block['from_front_wall_m']:.3f}, from forehand wall "
             f"{sd_block['from_forehand_wall_m']:.3f}, height {sd_block['height_m']:.3f}.",
             "# to compare with session.yaml's phone block", "phone:",
             f"  source: {source(label)}",
             f"  from_front_wall_m: {block['from_front_wall_m']:.2f}",
             f"  from_forehand_wall_m: {block['from_forehand_wall_m']:.2f}",
             f"  height_m: {block['height_m']:.2f}", "",
             "# to compare with pilot_eye.yaml's wall_px clicks (pixels as the video plays)", f"# {WALL_SD_NOTE}",
             "wall_px:", f"  {spot}:", f"    source: {source(label)}"]
    for n, d in wall.items():
        note = "" if d["in_frame"] else "   # outside the frame: not clickable"
        lines.append(f"    {n}: [{d['px'][0]:.1f}, {d['px'][1]:.1f}]   # sd {d['sd_px'][0]:.1f}, {d['sd_px'][1]:.1f} px"
                     + note)
    return report, "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m autocal.place",
                                     description="Place the phone from the court lines. Report only.")
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--clip", help="a phone clip (read only); frames are read through measure/wall_point.py")
    src.add_argument("--image", help="one still frame (PNG or JPEG)")
    parser.add_argument("--fov", type=float, help="horizontal field of view (deg); default: the clip's sidecar")
    parser.add_argument("--frames", type=int, default=7, help="frames to combine by their median (default 7)")
    parser.add_argument("--hand", default="right", choices=("right", "left"))
    parser.add_argument("--spot", default="A")
    parser.add_argument("--mock", action="store_true", help="label the output MOCK (a simulated frame)")
    parser.add_argument("--out", required=True, help="folder for suggested.json and suggested.yaml")
    args = parser.parse_args(argv)
    from autocal import io as aio

    try:
        aio.check_out(args.out)
        fov, source = args.fov, ("--fov" if args.fov is not None else "")
        if args.clip:
            if fov is None:
                fov, source = aio.sidecar_fov(args.clip)
            frames = aio.read_frames(args.clip, args.frames)
        else:
            frames = [aio.read_image(args.image)]
        sol = place(frames, fov)
        report, text = suggestion(sol, args.hand, args.spot, MOCK if args.mock else PREDICTED,
                                  source if fov is not None else "")
        j, y = aio.write_suggestion(args.out, report, text)
    except AutocalError as exc:
        print(f"autocal.place: {exc}", file=sys.stderr)
        return 2
    for line in fit_width(text.splitlines()):
        print(line)
    print(f"written: {j} and {y}")
    return 0 if sol.found else 3


if __name__ == "__main__":
    raise SystemExit(main())
