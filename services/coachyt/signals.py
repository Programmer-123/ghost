"""Read the body over time: forty-odd measurements a coach could name, at the moments of the stroke. Owner: aryan.

The second version of `measures.py`. It adds what coaches asked for and the first menu could not say (weight on a
foot, hand near the face, knee falling in, where a foot points, how much something moves during the stroke), finds
several strokes in a clip instead of one, and keeps every value over time so that a method can learn when to look.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np

from coachyt import features, files
from coachyt.pack import AT, FPS, FRAMES, MIRROR, velocity

SIDED = {
    "elbow": "elbow angle in degrees, 180 is a straight arm",
    "wrist_bend": "angle at the wrist between forearm and hand, 180 is a straight wrist",
    "arm_lift": "angle between upper arm and the side of the trunk, 0 is hanging down, 90 is level with the shoulder",
    "elbow_gap": "distance from the elbow to the ribs",
    "elbow_height": "height of the elbow compared with the shoulder",
    "hand_height": "height of the hand compared with the shoulder",
    "hand_over_elbow": "height of the hand compared with the elbow of the same arm",
    "hand_forward": "how far the hand is in front of the chest, negative when it is behind the body",
    "hand_out": "how far the hand is out to its own side of the body, negative when it is across the body",
    "hand_to_face": "distance from the hand to the face",
    "hand_speed": "speed of the hand",
    "knee": "knee angle in degrees, 180 is a straight leg",
    "knee_out": "how far the knee is outside the line from hip to foot, lower when the knee falls inwards",
    "hip_bend": "angle at the hip between trunk and thigh, 180 is standing up straight",
    "heel_lift": "height of the heel above the toes",
    "foot_lift": "height of the foot off the ground",
    "foot_forward": "how far the foot is in front of the hips",
    "foot_out": "how far the toes point outwards, away from where the hips usually face, in degrees",
}
PLAIN = {
    "hands_apart": "distance between the two hands",
    "head_height": "height of the head above the shoulders, lower when the chin is tucked or the neck bent",
    "head_forward": "how far the head is in front of the shoulders",
    "head_off_centre": "how far the head is sideways from the middle of the hips",
    "head_down": "how far the face points down, higher when looking down",
    "head_turn": "how far the face is turned away from where the chest faces",
    "head_speed": "how fast the head moves, low when the head is still",
    "lean_forward": "how far the shoulders are in front of the hips",
    "lean_side": "how far the shoulders are sideways from the hips, either way",
    "shoulder_turn": "how far the shoulders are turned away from where the hips usually face",
    "hip_turn": "how far the hips are turned away from where they usually face",
    "turn_gap": "turn of the shoulders compared with the hips, the coil or separation",
    "shoulder_tilt": "difference in height between the two shoulders",
    "hip_tilt": "difference in height between the two hips",
    "stance_width": "distance between the feet",
    "hip_height": "height of the hips above the feet, lower in a crouch",
    "weight_other_foot": "how far the hips are over the foot on the other side (opposite the hitting hand; the front "
                         "foot in golf, batting, bowling, throwing and punching stances), 0 is over the foot on the "
                         "hitting side, 1 is over the foot on the other side",
    "hip_speed": "how fast the hips turn or move",
    "shoulder_speed": "how fast the shoulders turn or move",
    "foot_speed": "how fast the feet move, low when the feet are still",
}
SIDES = ("hitting", "other")
MOMENTS = {"ready": "the ready position or stance, before the stroke starts",
           "back": "the end of the backswing, take-back, wind-up or loading",
           "contact": "the hit, release or landing punch",
           "finish": "the end of the follow through",
           "whole": "all the time",
           "moves": "how much the measurement changes during the stroke, highest minus lowest"}
COLUMNS = tuple(f"{m}:{s}" for m in SIDED for s in SIDES) + tuple(PLAIN)
AT_COL = {c: i for i, c in enumerate(COLUMNS)}
READ = ("ready", "back", "contact", "finish", "whole", "moves", "low", "high", "spoken")  # columns of `readings`

_SIDE = {"hitting": (12, 14, 16, 24, 26, 28, 30, 32), "other": (11, 13, 15, 23, 25, 27, 29, 31)}
SURE = 0.3  # under this the pose model says it cannot see the joint


def _needs(column: str) -> list[int]:
    """Which joints a measurement is made of, as places in the packed skeleton."""
    name, _, side = column.partition(":")
    if side:
        sh, el, wr, hi, kn, an, he, to = _SIDE[side]
        j = {"elbow": (sh, el, wr), "wrist_bend": (el, wr), "arm_lift": (sh, el, hi), "elbow_gap": (sh, el, hi),
             "elbow_height": (sh, el), "hand_height": (sh, wr), "hand_over_elbow": (el, wr),
             "hand_forward": (11, 12, wr), "hand_out": (11, 12, wr), "hand_to_face": (0, wr), "hand_speed": (wr,),
             "knee": (hi, kn, an), "knee_out": (hi, kn, an), "hip_bend": (sh, hi, kn), "heel_lift": (he, to),
             "foot_lift": (29, 30, 31, 32), "foot_forward": (23, 24, an), "foot_out": (he, to)}[name]
    else:
        both, hips, feet = (11, 12), (23, 24), (27, 28)
        j = {"hands_apart": (15, 16), "head_height": (0, *both), "head_forward": (0, *both), "head_speed": (0,),
             "head_off_centre": (0, *hips), "head_down": (0, 7, 8), "head_turn": (0, *both), "hip_turn": hips,
             "shoulder_turn": both, "shoulder_tilt": both, "shoulder_speed": both, "hip_tilt": hips,
             "hip_speed": hips, "stance_width": feet, "foot_speed": feet, "hip_height": (*hips, *feet),
             "weight_other_foot": (*hips, *feet)}.get(name, (*both, *hips))
    return [AT[k] for k in j]


NEEDS = [_needs(c) for c in COLUMNS]

SYSTEM = """You turn a coach's fault into body measurements that code can check on a skeleton.
Each item gives the sport, the stroke, the part of the stroke and the body part, then what a player WITH THE FAULT
looks like and what a player doing it RIGHT looks like. For each item list the one to three measurements that differ
most directly between the two, the most direct one first. For each say the side, the moment, and whether the player WITH
THE FAULT measures lower or higher than the player who does it right.
side: hitting is the side of the hand that holds the racket, the rear hand on a golf club or a bat (the right hand of
a right-handed player), or the hand that punches, throws or bowls in this item; other is the opposite side. In golf
and batting the lead arm, lead wrist, front leg and front foot are the other side. Use none for measurements marked
(no side).
Give an empty list when no listed measurement would show the difference: how the racket, club, bat or ball is held or
angled, the ball's flight, feel, thoughts, breathing. The skeleton has no racket, club, bat or ball in it. Do not
force a match: a wrong line does more harm than an empty one. Answer only from the two descriptions, never from what
is usually good technique."""


def menu() -> str:
    return "\n".join(["Measurements:", *(f"- {k}: {v}" for k, v in SIDED.items()),
                      *(f"- {k} (no side): {v}" for k, v in PLAIN.items()), "", "Moments:",
                      *(f"- {k}: {v}" for k, v in MOMENTS.items())])


def question(rows: list[dict]) -> str:
    """The text the reader sees. It says nothing about what any clip shows, and must never do so."""
    return f"{menu()}\n\nItems:\n" + "\n".join(
        f"{i}. {r['sport']}, {r['stroke']}, {str(r['phase']).replace('_', ' ')}, {r['body_part']}.\n"
        f"   WITH THE FAULT: {r['fault_looks']}\n   RIGHT: {r['fix_looks']}" for i, r in enumerate(rows))


def read_line(measurements: list[dict]) -> list[list]:
    """[[column, moment, +1 when the fault measures higher or -1], ...]. Lines that make no sense are dropped."""
    kept: list[list] = []
    for m in measurements[:3]:
        name = m["measure"] if m["measure"] in PLAIN else f"{m['measure']}:{m['side']}"
        if name in AT_COL and m["moment"] in MOMENTS and (name, m["moment"]) not in [tuple(k[:2]) for k in kept]:
            kept.append([name, m["moment"], 1 if m["with_fault"] == "higher" else -1])
    return kept


def save(out: Path, got: dict[str, list]) -> None:
    with out.open("a", encoding="utf-8") as f:
        for k, v in got.items():
            f.write(json.dumps({"key": k, "lines": v, **files.PROVENANCE}) + "\n")


def left_faster(x: np.ndarray, mask: np.ndarray) -> bool:
    """True when the left hand is the faster one. That is NOT the hitting hand: in clips where a coach mostly talks and
    shows positions it is a coin toss. Use it only where nobody said which hand the player hits with."""
    v = np.linalg.norm(velocity(x.astype(np.float32), mask)[:, [AT[15], AT[16]]], axis=2)[mask]
    return bool(len(v) and np.percentile(v[:, 0], 95) > np.percentile(v[:, 1], 95))


def over_time(x: np.ndarray, mask: np.ndarray, left: bool | None = None, seen: np.ndarray | None = None) -> np.ndarray:
    """(FRAMES, columns) with the hitting hand on the right, NaN in frames without a skeleton.

    left: does the player hit with the left hand? None when nobody said. seen: (FRAMES, 21), how sure the pose model
    was of each joint, 0 to 1. A measurement whose joints are out of the picture is a guess, so it becomes NaN too.
    """
    out = np.full((len(mask), len(COLUMNS)), np.nan, np.float32)
    if mask.sum() < 8:
        return out
    x = x.astype(np.float32)
    speed = np.linalg.norm(velocity(x, mask), axis=2)
    if left_faster(x, mask) if left is None else left:
        x, speed = features.mirrored(x), speed[:, MIRROR]
        seen = None if seen is None else seen[:, MIRROR]
    out[mask] = measured(x, speed)[mask]
    if seen is not None:
        for k, at in enumerate(NEEDS):
            out[seen[:, at].min(1) < SURE, k] = np.nan
    return out


def measured(x: np.ndarray, speed: np.ndarray) -> np.ndarray:
    """(bodies, columns) from bodies whose hitting hand is the right one, and the speed of every joint."""
    s, g = features.series(x), {j: x[:, k] for j, k in AT.items()}
    chest, hips = (g[11] + g[12]) / 2, (g[23] + g[24]) / 2
    ears = (g[7] + g[8]) / 2
    ground = np.minimum.reduce([g[j][:, 1] for j in (29, 30, 31, 32)])
    cols: dict[str, np.ndarray] = {}
    for side, end, out_way in (("hitting", "busy", -1), ("other", "other", 1)):
        sh, el, wr, hi, kn, an, he, to = _SIDE[side]
        for m in ("elbow", "wrist_bend", "arm_lift", "elbow_gap", "hand_height", "hand_forward", "knee", "hip_bend",
                  "heel_lift", "foot_forward"):
            cols[f"{m}:{side}"] = s[f"{m}_{end}"]
        part = np.clip((g[hi][:, 1] - g[kn][:, 1]) / np.maximum(g[hi][:, 1] - g[an][:, 1], 0.2), 0, 1)
        toes = np.degrees(np.arctan2(g[to][:, 0] - g[he][:, 0], g[to][:, 2] - g[he][:, 2]))
        cols |= {f"elbow_height:{side}": g[el][:, 1] - g[sh][:, 1],
                 f"hand_over_elbow:{side}": g[wr][:, 1] - g[el][:, 1],
                 f"hand_out:{side}": out_way * (g[wr][:, 0] - chest[:, 0]),
                 f"hand_to_face:{side}": np.linalg.norm(g[wr] - g[0], axis=1),
                 f"hand_speed:{side}": speed[:, AT[wr]],
                 f"knee_out:{side}": out_way * (g[kn][:, 0] - (g[hi][:, 0] + part * (g[an][:, 0] - g[hi][:, 0]))),
                 f"foot_lift:{side}": np.minimum(g[he][:, 1], g[to][:, 1]) - ground, f"foot_out:{side}": out_way * toes}
    cols |= {k: s[k] for k in ("hands_apart", "head_height", "head_forward", "lean_forward", "stance_width",
                               "hip_height")}
    cols |= {k: np.abs(s[k]) for k in ("lean_side", "shoulder_turn", "hip_turn", "turn_gap", "shoulder_tilt",
                                       "hip_tilt")}
    face = g[0] - ears
    turn = np.degrees(np.arctan2(face[:, 0], face[:, 2])) - s["shoulder_turn"]
    between = g[27][:, [0, 2]] - g[28][:, [0, 2]]
    along = ((hips - g[28])[:, [0, 2]] * between).sum(1) / np.maximum((between ** 2).sum(1), 0.05)
    cols |= {"head_off_centre": np.abs(s["head_side"]), "head_turn": np.abs((turn + 180) % 360 - 180),
             "head_down": np.degrees(np.arctan2(-face[:, 1], np.hypot(face[:, 0], face[:, 2]))),
             "weight_other_foot": np.clip(along, -0.5, 1.5), "head_speed": speed[:, AT[0]],
             "hip_speed": speed[:, [AT[23], AT[24]]].mean(1), "shoulder_speed": speed[:, [AT[11], AT[12]]].mean(1),
             "foot_speed": speed[:, [AT[j] for j in (27, 28, 31, 32)]].mean(1)}
    return np.stack([cols[c] for c in COLUMNS], 1)


def strokes(hand: np.ndarray, most: int = 4) -> list[dict[str, tuple[int, int]]]:
    """Up to `most` strokes in one clip from the speed of the hitting hand: frame ranges of ready, back, contact and
    finish. The fastest moment is taken as contact; the slowest moment in the second before it as the end of the
    backswing. Strokes slower than six tenths of the fastest one do not count."""
    v = np.nan_to_num(hand, nan=0.0)
    v = np.convolve(v, np.ones(3) / 3, "same") * np.isfinite(hand)
    n, out, left = len(v), [], v.copy()
    top = left.max()
    while top > 0 and len(out) < most:
        peak = int(np.argmax(left))
        if left[peak] < 0.6 * top:
            break
        left[max(0, peak - 18):peak + 19] = 0
        a = max(0, peak - 18)
        back = a + int(np.argmin(np.where(np.isfinite(hand[a:max(a + 1, peak - 2)]), v[a:max(a + 1, peak - 2)], 1e9)))
        slow = np.flatnonzero(v[peak:min(n, peak + 23)] < 0.35 * v[peak])
        end = peak + (int(slow[0]) if len(slow) else min(12, n - 1 - peak))
        out.append({"ready": (max(0, back - 15), max(1, back - 4)), "back": (max(0, back - 1), back + 2),
                    "contact": (max(0, peak - 1), peak + 2), "finish": (end, min(n, end + 6)),
                    "stroke": (max(0, back - 1), min(n, end + 3))})
    return out


def readings(s: np.ndarray, said: tuple[float, float] | None = None) -> np.ndarray:
    """(columns, READ): the middle value over the clip's strokes at each moment. NaN where the clip cannot say."""
    out = np.full((s.shape[1], len(READ)), np.nan, np.float32)
    ok = np.isfinite(s).any(1)
    if ok.sum() < 8:
        return out
    found = strokes(s[:, AT_COL["hand_speed:hitting"]])
    with warnings.catch_warnings():  # a moment outside the filmed part stays unknown
        warnings.simplefilter("ignore", RuntimeWarning)
        for k, m in enumerate(("ready", "back", "contact", "finish")):
            vals = [np.nanmean(s[a:b], 0) for a, b in (f[m] for f in found) if b > a]
            if vals:
                out[:, k] = np.nanmedian(np.stack(vals), 0)
        vals = [np.nanpercentile(s[a:b], 95, 0) - np.nanpercentile(s[a:b], 5, 0)
                for a, b in (f["stroke"] for f in found) if b - a >= 4]
        if vals:
            out[:, 5] = np.nanmedian(np.stack(vals), 0)
        out[:, 6], out[:, 4], out[:, 7] = np.nanpercentile(s, (10, 50, 90), axis=0)
        if said is not None:
            near = ok & (np.abs(np.arange(len(s)) / FPS - sum(said) / 2) <= (said[1] - said[0]) / 2 + 0.5)
            if near.sum() >= 4:
                out[:, 8] = np.nanmedian(s[near], 0)
    return out


def all_over_time(x: np.ndarray, mask: np.ndarray, left: list[bool | None], seen: np.ndarray | None = None
                  ) -> np.ndarray:
    """Every clip, as half floats: about 17 KB a clip."""
    out = np.zeros((len(x), FRAMES, len(COLUMNS)), np.float16)
    for i in range(len(x)):
        out[i] = over_time(x[i], mask[i], left[i], None if seen is None else seen[i])
    return out


def other_side(lines: list[list]) -> list[list]:
    """The same lines with the hitting and the other side swapped."""
    swap = {f"{m}:{a}": f"{m}:{b}" for m in SIDED for a, b in (SIDES, SIDES[::-1])}
    return [[swap.get(c, c), *rest] for c, *rest in lines]


DIRECTED = ("named", "ready", "back", "contact", "finish", "whole", "extreme", "spoken")


def directed(z: np.ndarray, lines: list[list]) -> np.ndarray:
    """How far each clip sits towards its fault, in spreads: (rows, DIRECTED + 1). Averaged over the named
    measurements, the last column being how many could be read. z is `readings` after `measures.usual`."""
    st = {s: i for i, s in enumerate(READ)}
    out = np.full((len(z), len(DIRECTED) + 1), np.nan, np.float32)
    for i, ms in enumerate(lines):
        out[i, -1] = 0
        if ms:
            v = np.array([[z[i, AT_COL[c], st[k]] * d for k in (m, "ready", "back", "contact", "finish", "whole",
                                                               "high" if d > 0 else "low", "spoken")]
                          for c, m, d in ms])
            ok = np.isfinite(v)
            out[i, -1] = ok[:, 0].sum()
            out[i, :-1] = np.where(ok.any(0), np.where(ok, v, 0).sum(0) / np.maximum(ok.sum(0), 1), np.nan)
    return out


def asked(lines: list[list]) -> np.ndarray:
    """What the lines say before any clip is looked at: which measurement, which way, how many."""
    out = np.zeros((len(lines), len(COLUMNS) + 2), np.float32)
    for i, ms in enumerate(lines):
        out[i, -2:] = len(ms), not ms
        for c, _, d in ms:
            out[i, AT_COL[c]] = d
    return out


def asked3(lines: list[list], usual: list[tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
    """What the two numbers of `lines3` say before any clip is looked at: which measurement, which way, how far apart
    the two numbers are, and whether the usual body is nearer to the fault or to the fix."""
    n = len(COLUMNS)
    out = np.zeros((len(lines), 3 * n + 4), np.float32)
    for i, (ms, (mid, wide)) in enumerate(zip(lines, usual)):
        out[i, -2:] = len(ms), not ms
        for c, m, fault, right, sure in ms:
            k, way = AT_COL[c], np.sign(fault - right)
            near = 0.0 if m == "moves" else float(np.clip((mid[k] - (fault + right) / 2) / wide[k], -4, 4)) * way
            out[i, [k, n + k, 2 * n + k]] = way, min(abs(fault - right) / wide[k], 4), near
            out[i, 3 * n:3 * n + 2] += near / len(ms), near * sure / sum(v[4] for v in ms)
    return out
