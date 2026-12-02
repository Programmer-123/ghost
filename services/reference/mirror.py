"""Put a left-hander's swing, ball and hit numbers into right-hand space, so they overlay a right-hander's.

Mirroring reflects through the plane that splits the body, or the court, down the middle:

- A skeleton (a lib/ghost/types.ts Swing: hip-centred, facing the front wall along +z, y up or
  down): x -> -x for every joint and racket point, and every left joint swaps with its right
  partner, in `joints`, `filled`, `visibility` and metadata.approximatedJoints alike. A
  left-hander's forehand becomes a right-hander's, and the hitting hand becomes the right hand.
- The court (physics/ball.py coordinates, x from 0 at the left wall to 6.40 at the right wall):
  x -> 6.40 - x. A drive down the left wall becomes one down the right wall, and a ball path's
  left_wall and right_wall bounces swap names.
- A hit-table row: the columns measured from the forehand side, the unsigned ones and the
  anatomical ones keep their values. The two whose sign follows the court or the direction of
  turn change sign. MIRROR_RULES gives every column's rule and the reason.

Mirroring twice gives back what went in. A right-hander's data comes back unchanged, as the
same object. Everything mirrored says so: a swing carries metadata.mirrored with the label
MIRRORED and an id ending in -mirrored, a ball path "mirrored": True, and a row "mirrored": True
(not a hit-table column, so it is never written to hits.parquet).

    python -m reference.mirror <swing.json> [<swing.json> ...] --out <folder> [--hand left]

writes a right-hand copy of each left-handed swing into the folder, for the 3D view.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import numbers
import sys
from pathlib import Path
from typing import Any

from physics.ball import COURT_WIDTH_M
from reference.hands import normalise_hand

N_JOINTS = 33
# MediaPipe Pose's left and right landmarks, in pairs: the eyes (inner, centre, outer), ears, mouth
# corners, shoulders, elbows, wrists, pinkies, index fingers, thumbs, hips, knees, ankles, heels, toes.
LR_PAIRS = ((1, 4), (2, 5), (3, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16), (17, 18),
            (19, 20), (21, 22), (23, 24), (25, 26), (27, 28), (29, 30), (31, 32))
_swap = list(range(N_JOINTS))
for _left, _right in LR_PAIRS:
    _swap[_left], _swap[_right] = _right, _left
SWAP: tuple[int, ...] = tuple(_swap)  # SWAP[j]: the joint that j's partner is

MIRRORED = "MIRRORED"
HOW = "x -> -x in the hip-centred frame, with every left joint swapped for its right partner"
PER_JOINT = ("filled", "visibility")  # per-frame lists parallel to joints
RACKET = ("racketTip", "racketThroat")
WALL_NAMES = {"left_wall": "right_wall", "right_wall": "left_wall"}
COURT_DECIMALS = 6  # mirrored court x is rounded so that mirroring twice gives the same number back

SAME, FLIP = "same", "flip"
_LABEL = (SAME, "a label, a count, a time or a quality flag: no side")
# Every hit-table column, with what mirroring does to it and why.
MIRROR_RULES: dict[str, tuple[str, str]] = {
    **{c: _LABEL for c in ("hit_id", "session", "player_id", "block", "hit_no", "event", "clip", "contact_frame",
                            "fps_real", "feed", "scale_source", "minutes_since_warmup",
                            "t_contact_s", "t_wall_s", "flight_time_s", "sync_unc_ms",
                            "src_contact", "src_wall_time", "src_wall_point", "clean")},
    "cam_spot": (SAME, "a label of where the phone stood; for a left-hander filmed from spot B, B is on their "
                       "backhand side"),
    "speed_launch_mps": (SAME, "a speed has no side"),
    "speed_launch_unc_mps": (SAME, "a speed has no side"),
    "speed_wall_mps": (SAME, "a speed has no side"),
    "wall_x_m": (SAME, "measured from the forehand side wall, which is the left wall for a left-hander"),
    "wall_y_m": (SAME, "a height"),
    "wall_unc_m": (SAME, "a distance"),
    "miss_m": (SAME, "the distance from the player's own target, which sits on their forehand side"),
    "launch_elev_deg": (SAME, "up or down has no side"),
    "launch_dir_deg": (FLIP, "+ = towards the right wall (acoustic/flight.py), so a left-hander's drive down "
                             "their forehand wall is negative"),
    "elbow_deg": (SAME, "an angle inside the arm"),
    "shoulder_turn_deg": (SAME, "the size of the turn (physics/metrics.py keeps its size)"),
    "stance_deg": (SAME, "measured against the hitting side"),
    "hand_vs_front_foot_m": (SAME, "along the floor towards the front wall"),
    "hand_speed_mps": (SAME, "a speed has no side"),
    "contact_height_m": (SAME, "a height"),
    "contact_x_m": (SAME, "measured from the forehand side wall, which is the left wall for a left-hander"),
    "contact_z_m": (SAME, "measured from the front wall"),
    "forearm_roll_deg": (SAME, "pronation is + on either wrist (the either-wrist rule, reference/watch.py)"),
    "roll_rate_dps": (SAME, "the rate of forearm_roll_deg, with its sign"),
    "heading_change_deg": (FLIP, "the watch's turn about the vertical, and a left-hander's forehand turns the "
                                 "other way"),
    "peak_rot_dps": (SAME, "a size"),
    "side_wall_first": (SAME, "true for either side wall"),
}


def _neg(x: Any) -> float:
    return 0.0 - float(x)  # 0.0 - x never writes -0.0


def _mirror_joint(p: Any, where: str) -> list:
    if not isinstance(p, (list, tuple)) or len(p) != 3:
        raise ValueError(f"{where} must be an [x, y, z] point")
    return [_neg(p[0]), p[1], p[2]]


def swing_hand(swing: dict, hand: str | None = None) -> str:
    """'R' or 'L': the hand given (session.yaml's, for the swing's block), else metadata.hand, else swing['hand'].

    The given hand wins because the pipeline's own guess can be wrong for a left-hander.
    """
    meta = swing.get("metadata") if isinstance(swing.get("metadata"), dict) else {}
    for value in (hand, meta.get("hand"), swing.get("hand")):
        if value is not None:
            return "R" if normalise_hand(value, "the swing's hand") == "right" else "L"
    raise ValueError("the swing doesn't say which hand hit it: pass hand (session.yaml's hand for its block)")


def mirror_swing(swing: dict, hand: str | None = None) -> dict:
    """A copy of the swing reflected left to right: a left-hander's swing as a right-hander's, or back.

    hand: the hand that hit it, when the swing doesn't say or says it wrongly. Mirroring a swing this
    function mirrored gives the original back. The input is never changed.
    """
    h = swing_hand(swing, hand)
    other = "L" if h == "R" else "R"
    out = copy.deepcopy(swing)
    for i, frame in enumerate(out.get("frames") or []):
        joints = frame.get("joints")
        if not isinstance(joints, list) or len(joints) != N_JOINTS:
            raise ValueError(f"frame {i} must have {N_JOINTS} joints")
        frame["joints"] = [_mirror_joint(joints[SWAP[j]], f"frame {i} joint {SWAP[j]}") for j in range(N_JOINTS)]
        for key in PER_JOINT:
            values = frame.get(key)
            if values is None:
                continue
            if not isinstance(values, list) or len(values) != N_JOINTS:
                raise ValueError(f"frame {i}: {key} must have {N_JOINTS} entries")
            frame[key] = [values[SWAP[j]] for j in range(N_JOINTS)]
        for key in RACKET:
            if frame.get(key) is not None:
                frame[key] = _mirror_joint(frame[key], f"frame {i} {key}")
    meta = out.get("metadata")
    if not isinstance(meta, dict):
        meta = out["metadata"] = {}
    if "hand" in meta or "hand" not in out:
        meta["hand"] = other
    if "hand" in out:
        out["hand"] = other
    approx = meta.get("approximatedJoints")
    if isinstance(approx, list):
        meta["approximatedJoints"] = [SWAP[j] if isinstance(j, int) and not isinstance(j, bool) and 0 <= j < N_JOINTS
                                      else j for j in approx]
    marker = meta.get("mirrored")
    if isinstance(marker, dict) and marker.get("to_hand") == h:  # this function mirrored it: give the original back
        del meta["mirrored"]
        if marker.get("from_id") is not None:
            out["id"] = marker["from_id"]
    else:
        meta["mirrored"] = {"label": MIRRORED, "from_hand": h, "to_hand": other, "from_id": swing.get("id"), "how": HOW}
        if swing.get("id") is not None:
            out["id"] = f"{swing['id']}-mirrored"
    return out


def right_hand_swing(swing: dict, hand: str | None = None) -> dict:
    """The swing as a right-hander's: the same object for a right-hander, a mirrored copy for a left-hander."""
    return swing if swing_hand(swing, hand) == "R" else mirror_swing(swing, hand)


def mirror_x(x: float) -> float:
    """A court x (from the left wall) seen from the other side: 6.40 - x."""
    return round(COURT_WIDTH_M - float(x), COURT_DECIMALS)


def mirror_point(p: Any) -> list[float]:
    """A court point [x, y, z], or a floor point [x, z] such as a landing spot, with x mirrored."""
    if not isinstance(p, (list, tuple)) or len(p) not in (2, 3):
        raise ValueError(f"a court point is [x, y, z] or a floor point [x, z], not {p!r}")
    return [mirror_x(p[0]), *p[1:]]


def mirror_ball_path(path: dict) -> dict:
    """A physics/ball.py ball path (points, landing, secondBounce, events) reflected across the court.

    Its PREDICTED label stays. Mirroring a mirrored path gives the original back.
    """
    out = copy.deepcopy(path)
    out["points"] = [mirror_point(p) for p in path.get("points") or []]
    for key in ("landing", "secondBounce"):
        if out.get(key) is not None:
            out[key] = mirror_point(out[key])
    for event in out.get("events") or []:
        if event.get("point") is not None:
            event["point"] = mirror_point(event["point"])
        event["type"] = WALL_NAMES.get(event.get("type"), event.get("type"))
    if path.get("mirrored"):
        out.pop("mirrored")
    else:
        out["mirrored"] = True
    return out


def _is_number(v: Any) -> bool:
    return isinstance(v, numbers.Real) and not isinstance(v, bool) and math.isfinite(float(v))


def right_hand_row(row: dict, hand: str) -> dict:
    """A hit-table row in right-hand space: the same row for a right-hander; for a left-hander a copy with
    the FLIP columns' signs changed and "mirrored": True. Empty values stay empty.

    hand: the hand that hit it (session.yaml's, for the row's block). Refuses a row that is already mirrored.
    """
    if normalise_hand(hand) == "right":
        return row
    if row.get("mirrored"):
        raise ValueError(f"row {row.get('hit_id')!r} is already in right-hand space")
    out = dict(row)
    for column, (rule, _) in MIRROR_RULES.items():
        if rule == FLIP and _is_number(out.get(column)):
            out[column] = _neg(out[column])
    out["mirrored"] = True
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Write a right-hand copy of each left-handed swing (labelled MIRRORED).")
    ap.add_argument("swings", nargs="+", type=Path, help="swing JSON files (lib/ghost/types.ts Swing)")
    ap.add_argument("--out", type=Path, required=True, help="folder for the mirrored copies")
    ap.add_argument("--hand", help="the hand that hit them (session.yaml's), when the files don't say or say it wrongly")
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    failed = 0
    for path in args.swings:
        try:
            swing = json.loads(path.read_text(encoding="utf-8"))
            if swing_hand(swing, args.hand) == "R":
                print(f"{path.name}: right-handed already, nothing to mirror")
                continue
            mirrored = mirror_swing(swing, args.hand)
        except (OSError, ValueError) as exc:  # json.JSONDecodeError is a ValueError
            print(f"{path.name}: not mirrored: {exc}", file=sys.stderr)
            failed += 1
            continue
        target = args.out / f"{path.stem}-mirrored.json"
        target.write_text(json.dumps(mirrored, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"{path.name}: MIRRORED left -> right, wrote {target}")
    return 1 if failed else 0


__all__ = ["FLIP", "LR_PAIRS", "MIRRORED", "MIRROR_RULES", "SAME", "SWAP", "mirror_ball_path", "mirror_point",
           "mirror_swing", "mirror_x", "right_hand_row", "right_hand_swing", "swing_hand"]


if __name__ == "__main__":
    raise SystemExit(main())
