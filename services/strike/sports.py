"""python -m strike.sports [--json [PATH]]: what a phone and a watch can measure in each pack. Owner: aryan.

For every pack, every feature and outcome (and a few numbers a coach would ask for that no pack has), one of:

    MEASURABLE       a phone filming at 240 fps plus an Apple Watch Series 4 (about 100 Hz motion) can measure it
    NEEDS KIT        a named, commonly available extra would: tape, a radar gun, a second camera, a marked target,
                     a racket sensor, a launch monitor
    NOT MEASURABLE   neither the phone and watch nor such kit can, here: it needs lab-grade kit (a 1000 fps camera,
                     a force sensor in the bag, a ball-tracking system)

with the main reason in one line. Every cell is a documented judgement, ASSUMED: none was tested on a recording.
Where the reason is motion between frames, the code computes it from an ASSUMED typical speed (per_frame_cm).
--json writes the table as a report (report_only, label ASSUMED), by default to data/processed/frontier/strike/.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from strike import io as strike_io
from strike.packs import packs

FPS = 240.0  # the phone's slow-motion frame rate
WATCH_HZ = 100.0  # about what the showcase's Series 4 records of motion
MEASURABLE = "MEASURABLE"
NEEDS_KIT = "NEEDS KIT"
NOT_MEASURABLE = "NOT MEASURABLE"
STATUSES = (MEASURABLE, NEEDS_KIT, NOT_MEASURABLE)
ASSUMED = "ASSUMED"
DEFAULT_JSON = strike_io.REPORT_DIR / "sports.json"


def per_frame_cm(speed_mps: float, fps: float = FPS) -> float:
    """How far something moving at speed_mps travels between two frames, in cm."""
    return 100.0 * speed_mps / fps


@dataclass(frozen=True)
class Cell:
    pack: str
    name: str
    kind: str  # "feature", "outcome" or "extra" (not in the pack)
    status: str  # one of STATUSES
    kit: str  # what is needed beyond the phone and the watch; "" when nothing
    reason: str
    label: str = ASSUMED


def _f(speed: float) -> str:
    return f"{per_frame_cm(speed):.0f} cm a frame at {FPS:.0f} fps"


# (pack, name) -> (kind, status, kit, reason). Typical speeds are ASSUMED.
JUDGEMENTS: dict[tuple[str, str], tuple[str, str, str, str]] = {
    # squash: the showcase's own setup
    ("squash", "forearm_roll_deg"): ("feature", MEASURABLE, "", "the watch's gyro on the hitting wrist, integrated"),
    ("squash", "roll_rate_dps"): ("feature", MEASURABLE, "", "the watch's gyro on the hitting wrist"),
    ("squash", "heading_change_deg"): ("feature", MEASURABLE, "", "the watch's gyro, integrated over the swing"),
    ("squash", "elbow_deg"): ("feature", MEASURABLE, "", "pose from the phone at 240 fps"),
    ("squash", "shoulder_turn_deg"): ("feature", MEASURABLE, "", "pose from the phone at 240 fps"),
    ("squash", "stance_deg"): ("feature", MEASURABLE, "", "pose from the phone; feet barely move"),
    ("squash", "hand_vs_front_foot_m"): ("feature", MEASURABLE, "", "pose from the phone at contact"),
    ("squash", "hand_speed_mps"): ("feature", MEASURABLE, "", f"pose from the phone: a hand at 15 m/s moves "
                                                             f"{_f(15.0)}"),
    ("squash", "contact_height_m"): ("feature", MEASURABLE, "", "pose and the ball at contact on the phone"),
    ("squash", "speed_launch_mps"): ("outcome", MEASURABLE, "", f"ball track and the sound of contact and the wall; "
                                                               f"a 45 m/s ball moves {_f(45.0)}, enough frames"),
    ("squash", "wall_y_m"): ("outcome", MEASURABLE, "", "ball track to the front wall, with the court's geometry"),
    ("squash", "wall_x_m"): ("outcome", MEASURABLE, "", "ball track to the front wall, with the court's geometry"),
    # golf iron
    ("golf_iron", "club_speed_mps"): ("feature", NEEDS_KIT, "launch monitor",
                                      f"a 38 m/s club head moves {_f(38.0)} and blurs; the watch is on the wrist, "
                                      "not the head"),
    ("golf_iron", "club_path_deg"): ("feature", NEEDS_KIT, "launch monitor", "a degree of path at impact is below "
                                                                             "what pose and a blurred head give"),
    ("golf_iron", "face_angle_deg"): ("feature", NEEDS_KIT, "launch monitor", "the face at impact is a degree-level "
                                                                              "number no phone frame resolves"),
    ("golf_iron", "attack_angle_deg"): ("feature", NEEDS_KIT, "launch monitor", "as for path: degree-level at impact"),
    ("golf_iron", "impact_x_mm"): ("feature", NEEDS_KIT, "impact tape", "a mark on the face, read after the shot"),
    ("golf_iron", "carry_m"): ("outcome", NEEDS_KIT, "launch monitor, or tape to the pitch mark",
                               "the ball leaves the frame long before it lands"),
    ("golf_iron", "offline_m"): ("outcome", NEEDS_KIT, "launch monitor, or tape to the pitch mark",
                                 "as for carry"),
    ("golf_iron", "launch_deg"): ("outcome", MEASURABLE, "", f"the ball's first frames: at 50 m/s it moves "
                                                            f"{_f(50.0)}, a few frames give the angle"),
    ("golf_iron", "spin_rpm"): ("outcome", NEEDS_KIT, "launch monitor", "a phone cannot see a ball turn at "
                                                                         "thousands of rpm"),
    # tennis serve
    ("tennis_serve", "toss_height_m"): ("feature", MEASURABLE, "", "the ball at the top of the toss is slow"),
    ("tennis_serve", "contact_height_m"): ("feature", MEASURABLE, "", "pose and the ball at contact"),
    ("tennis_serve", "racket_speed_mps"): ("feature", NEEDS_KIT, "racket sensor",
                                           f"a 35 m/s racket head moves {_f(35.0)} and blurs; the watch gives the "
                                           "wrist, not the head"),
    ("tennis_serve", "face_tilt_deg"): ("feature", NEEDS_KIT, "racket sensor", "a degree of face at contact is "
                                                                               "below what a blurred frame shows"),
    ("tennis_serve", "face_aim_deg"): ("feature", NEEDS_KIT, "racket sensor", "as for the face's tilt"),
    ("tennis_serve", "trunk_tilt_deg"): ("feature", MEASURABLE, "", "pose from the phone"),
    ("tennis_serve", "speed_mps"): ("outcome", NEEDS_KIT, "radar gun", f"a 45 m/s serve moves {_f(45.0)}; two or "
                                                                       "three frames near the racket give a rough "
                                                                       "speed at best"),
    ("tennis_serve", "net_clearance_m"): ("outcome", NEEDS_KIT, "a second camera at the net",
                                          "one phone behind the server sees height at the net badly"),
    ("tennis_serve", "landing_depth_m"): ("outcome", MEASURABLE, "", "the bounce in the service box, on a "
                                                                     "calibrated court view"),
    ("tennis_serve", "landing_side_m"): ("outcome", MEASURABLE, "", "as for depth"),
    ("tennis_serve", "in_box"): ("outcome", MEASURABLE, "", "from the bounce, or a line call"),
    # tennis forehand
    ("tennis_forehand", "racket_speed_mps"): ("feature", NEEDS_KIT, "racket sensor",
                                              f"a 28 m/s racket head moves {_f(28.0)}; the watch gives wrist speed, "
                                              "a proxy"),
    ("tennis_forehand", "swing_path_deg"): ("feature", MEASURABLE, "", "the hand's path in pose over the last frames "
                                                                       "before contact"),
    ("tennis_forehand", "face_tilt_deg"): ("feature", NEEDS_KIT, "racket sensor", "a degree of face at contact; the "
                                                                                  "watch's roll is a rough proxy"),
    ("tennis_forehand", "contact_height_m"): ("feature", MEASURABLE, "", "pose and the ball at contact"),
    ("tennis_forehand", "contact_ahead_m"): ("feature", MEASURABLE, "", "pose: the contact against the front hip"),
    ("tennis_forehand", "knee_bend_deg"): ("feature", MEASURABLE, "", "pose from the phone"),
    ("tennis_forehand", "ball_speed_mps"): ("outcome", MEASURABLE, "", f"ball track: a 30 m/s ball moves {_f(30.0)}, "
                                                                       "about squash's case"),
    ("tennis_forehand", "spin_rpm"): ("outcome", NOT_MEASURABLE, "a 1000 fps camera or a ball-tracking system",
                                      "the ball turns about 6 degrees a frame at 2000 rpm, and its felt is too "
                                      "plain to track"),
    ("tennis_forehand", "net_clearance_m"): ("outcome", MEASURABLE, "", "a side-on phone at the net line sees the "
                                                                        "ball's height there"),
    ("tennis_forehand", "landing_depth_m"): ("outcome", NEEDS_KIT, "a second camera on the far court",
                                             "the side-on phone sees the far bounce small and foreshortened"),
    ("tennis_forehand", "landing_side_m"): ("outcome", NEEDS_KIT, "a second camera on the far court", "as for depth"),
    ("tennis_forehand", "in_court"): ("extra", NEEDS_KIT, "a second camera, or a line call", "needs the bounce"),
    # badminton smash
    ("badminton_smash", "racket_speed_mps"): ("feature", NEEDS_KIT, "racket sensor",
                                              f"a 45 m/s racket head moves {_f(45.0)} and blurs to nothing"),
    ("badminton_smash", "face_tilt_deg"): ("feature", NEEDS_KIT, "racket sensor", "a degree of face at contact"),
    ("badminton_smash", "face_aim_deg"): ("feature", NEEDS_KIT, "racket sensor", "as for the face's tilt"),
    ("badminton_smash", "contact_height_m"): ("feature", MEASURABLE, "", "pose and the shuttle at contact"),
    ("badminton_smash", "contact_ahead_m"): ("feature", MEASURABLE, "", "pose: the contact against the shoulder"),
    ("badminton_smash", "distance_from_net_m"): ("feature", MEASURABLE, "", "the feet on a calibrated court view"),
    ("badminton_smash", "shuttle_speed_mps"): ("outcome", NOT_MEASURABLE, "a 1000 fps camera",
                                               f"a 100 m/s shuttle moves {_f(100.0)}: one blurred frame, and it "
                                               "slows by half within metres; radar guns read badly on a shuttle"),
    ("badminton_smash", "net_clearance_m"): ("outcome", MEASURABLE, "", f"near the net the shuttle has slowed to "
                                                                        f"about 30 m/s, {_f(30.0)}"),
    ("badminton_smash", "landing_depth_m"): ("outcome", MEASURABLE, "", "the shuttle lands slowly; a calibrated "
                                                                        "court view"),
    ("badminton_smash", "landing_side_m"): ("outcome", MEASURABLE, "", "as for depth"),
    ("badminton_smash", "in_court"): ("extra", MEASURABLE, "", "from the landing"),
    # cricket bowling
    ("cricket_bowling", "run_up_mps"): ("feature", MEASURABLE, "", "the hips in pose over the last strides"),
    ("cricket_bowling", "front_knee_deg"): ("feature", MEASURABLE, "", "pose, side on, at release"),
    ("cricket_bowling", "release_height_m"): ("feature", MEASURABLE, "", "the hand at release, side on"),
    ("cricket_bowling", "release_angle_deg"): ("feature", MEASURABLE, "",
                                               f"the ball's first frames: a 30 m/s ball moves {_f(30.0)}"),
    ("cricket_bowling", "release_aim_deg"): ("feature", NEEDS_KIT, "a second camera behind the bowler",
                                             "a side-on phone cannot see sideways angle"),
    ("cricket_bowling", "trunk_tilt_deg"): ("feature", MEASURABLE, "", "pose, side on"),
    ("cricket_bowling", "release_speed_mps"): ("outcome", MEASURABLE, "", f"ball track side on: {_f(30.0)} over "
                                                                          "the first metres; radar checks it"),
    ("cricket_bowling", "length_m"): ("outcome", NEEDS_KIT, "length marks on the pitch",
                                      "the bounce on video, read against marked lengths"),
    ("cricket_bowling", "line_m"): ("outcome", NEEDS_KIT, "a second camera behind the bowler",
                                    "sideways at the bounce needs a view down the pitch"),
    ("cricket_bowling", "seam_and_swing"): ("extra", NOT_MEASURABLE, "a 1000 fps camera or a ball-tracking system",
                                            "the seam's angle and a few cm of swing are below what 240 fps from "
                                            "the side resolves"),
    # boxing punch
    ("boxing_punch", "hip_rotation_dps"): ("feature", MEASURABLE, "", "pose: the hips turn about 3 degrees a frame "
                                                                      "at 700 deg/s"),
    ("boxing_punch", "step_m"): ("feature", MEASURABLE, "", "the feet in pose"),
    ("boxing_punch", "elbow_deg"): ("feature", MEASURABLE, "", "pose at impact; gloves hide the wrist, not the elbow"),
    ("boxing_punch", "punch_line_deg"): ("feature", NEEDS_KIT, "a second camera in front",
                                         "a side-on phone cannot see sideways angle"),
    ("boxing_punch", "guard_height_cm"): ("feature", MEASURABLE, "", "pose: the other hand against the chin"),
    ("boxing_punch", "hand_speed_mps"): ("outcome", MEASURABLE, "", f"the watch on the punching wrist, and pose: "
                                                                    f"a 9 m/s fist moves {_f(9.0)}; the watch's "
                                                                    "accelerometer may clip at impact"),
    ("boxing_punch", "impact_kgms"): ("outcome", MEASURABLE, "", "a proxy: measured hand speed times an ASSUMED "
                                                                 "effective mass, not a force"),
    ("boxing_punch", "depth_error_cm"): ("outcome", NEEDS_KIT, "a pad with a marked centre", "the fist against the "
                                                                                             "pad, side on"),
    ("boxing_punch", "side_error_cm"): ("outcome", NEEDS_KIT, "a second camera in front, and the marked pad",
                                        "sideways needs a view along the punch"),
    ("boxing_punch", "impact_force_n"): ("extra", NOT_MEASURABLE, "a force sensor in the bag or pad",
                                         "neither the phone nor a 100 Hz watch sees a 10 ms impact's force"),
    # javelin throw
    ("javelin_throw", "run_up_mps"): ("feature", MEASURABLE, "", "the hips in pose over the last strides"),
    ("javelin_throw", "front_knee_deg"): ("feature", MEASURABLE, "", "pose, side on, at the block"),
    ("javelin_throw", "release_angle_deg"): ("feature", MEASURABLE, "", f"the javelin's first frames: at 22 m/s it "
                                                                        f"moves {_f(22.0)}, and it is long and easy "
                                                                        "to see"),
    ("javelin_throw", "release_height_m"): ("feature", MEASURABLE, "", "the hand at release, side on"),
    ("javelin_throw", "release_aim_deg"): ("feature", NEEDS_KIT, "a second camera behind the thrower",
                                           "a side-on phone cannot see sideways angle"),
    ("javelin_throw", "trunk_lean_deg"): ("feature", MEASURABLE, "", "pose, side on"),
    ("javelin_throw", "release_speed_mps"): ("outcome", MEASURABLE, "", "the javelin's first metres, side on, on a "
                                                                        "calibrated view"),
    ("javelin_throw", "distance_m"): ("outcome", NEEDS_KIT, "a tape measure", "it lands 30 m and more away, out of "
                                                                              "the frame; a tape is the rule's own "
                                                                              "method"),
    ("javelin_throw", "side_m"): ("outcome", NEEDS_KIT, "a tape measure", "as for distance"),
    ("javelin_throw", "angle_of_attack_deg"): ("extra", NOT_MEASURABLE, "a second, high camera far down the run",
                                               "the javelin's attitude against its flight path, which sets its lift, "
                                               "needs two views of the whole flight"),
}


def table() -> list[Cell]:
    """Every pack's features and outcomes in the pack's order, then its extras."""
    out: list[Cell] = []
    for name, pack in packs().items():
        names = [(f.name, "feature") for f in pack.features] + [(o.name, "outcome") for o in pack.outcomes]
        names += [(n, "extra") for (p, n), j in JUDGEMENTS.items() if p == name and j[0] == "extra"]
        for item, kind in names:
            if (name, item) not in JUDGEMENTS:
                raise ValueError(f"strike.sports has no judgement for {name}'s {item}; add one to JUDGEMENTS")
            got, status, kit, reason = JUDGEMENTS[(name, item)]
            if got != kind:
                raise ValueError(f"strike.sports calls {name}'s {item} a {got}, but it is a {kind}")
            out.append(Cell(name, item, kind, status, kit, reason))
    return out


def summary(cells: Sequence[Cell]) -> dict[str, dict[str, int]]:
    """For each pack, how many of its cells have each status."""
    out: dict[str, dict[str, int]] = {}
    for c in cells:
        out.setdefault(c.pack, {s: 0 for s in STATUSES})[c.status] += 1
    return out


def render(cells: Sequence[Cell]) -> str:
    out = [f"What a phone at {FPS:.0f} fps and an Apple Watch Series 4 (about {WATCH_HZ:.0f} Hz motion) can measure, "
           "per pack. Every cell is a judgement, ASSUMED; none was tested on a recording. Report only.", ""]
    for name, counts in summary(cells).items():
        out.append(f"{name}: " + ", ".join(f"{counts[s]} {s}" for s in STATUSES))
        for c in (c for c in cells if c.pack == name):
            kit = f" [{c.kit}]" if c.kit else ""
            out.append(f"  {c.kind:<7} {c.name:<22} {c.status:<14}{kit} {c.reason}")
        out.append("")
    return "\n".join(out).rstrip()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m strike.sports", description=__doc__.split("\n")[0])
    parser.add_argument("--json", nargs="?", const=str(DEFAULT_JSON), default=None, metavar="PATH",
                        help=f"write the table as JSON (default path {DEFAULT_JSON})")
    args = parser.parse_args(argv)
    cells = table()
    print(render(cells))
    if args.json:
        report: dict[str, Any] = {"report_only": True, "label": ASSUMED, "fps": FPS, "watch_hz": WATCH_HZ,
                                  "summary": summary(cells), "cells": [asdict(c) for c in cells]}
        print(f"\nwrote {strike_io.write_json(Path(args.json), report)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
