"""Say every fault in measurements: which angle or distance, at which moment, and which way it goes wrong. Owner: aryan.

"Elbow too close to the ribs" becomes (elbow_gap, hitting side, contact, lower). Claude writes that line from the
fault and the fix as text; it is never told which of the two the player in the clip is showing. Code then measures
the clip and says how far it sits in the fault's direction, compared with other people playing the same stroke.
Nothing is learned from the fault-or-fix labels up to that point, so it can be checked straight against them.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np

from coachyt import features, files
from coachyt.pack import AT, FPS, MIRROR, velocity

SIDED = {
    "elbow": "elbow angle in degrees, 180 is a straight arm",
    "wrist_bend": "angle at the wrist between forearm and hand, 180 is a straight wrist",
    "arm_lift": "angle between upper arm and the side of the trunk, 0 is hanging down, 90 is level with the shoulder",
    "elbow_gap": "distance from the elbow to the ribs",
    "hand_height": "height of the hand compared with the shoulder",
    "hand_forward": "how far the hand is in front of the chest",
    "hand_out": "how far the hand is out to its own side of the body, negative when it is across the body",
    "hand_speed": "speed of the hand",
    "knee": "knee angle in degrees, 180 is a straight leg",
    "hip_bend": "angle at the hip between trunk and thigh, 180 is standing up straight",
    "heel_lift": "height of the heel above the toes",
    "foot_forward": "how far the foot is in front of the hips",
}
PLAIN = {
    "hands_apart": "distance between the two hands",
    "head_height": "height of the head above the shoulders, lower when the chin is tucked or the neck bent",
    "head_forward": "how far the head is in front of the shoulders",
    "head_off_centre": "how far the head is sideways from the middle of the hips",
    "head_speed": "how fast the head moves, low when the head is still",
    "lean_forward": "how far the shoulders are in front of the hips",
    "lean_side": "how far the shoulders are sideways from the hips, either way",
    "shoulder_turn": "how far the shoulders are turned away from where the hips usually face",
    "hip_turn": "how far the hips are turned away from where they usually face",
    "turn_gap": "turn of the shoulders compared with the hips, the coil or separation",
    "shoulder_tilt": "difference in height between the two shoulders",
    "stance_width": "distance between the feet",
    "hip_height": "height of the hips above the feet, lower in a crouch",
    "hip_speed": "how fast the hips move or turn",
    "foot_speed": "how fast the feet move, low when the feet are still",
}
SIDES, MOMENTS = ("hitting", "other"), ("before", "contact", "after", "whole")
COLUMNS = tuple(f"{m}:{s}" for m in SIDED for s in SIDES) + tuple(PLAIN)
STATS = ("before", "contact", "after", "p10", "p50", "p90", "spoken")
_WINDOW = {"before": (-14, -5), "contact": (-1, 2), "after": (3, 10)}  # frames of 1/15 s around the fastest hand

SYSTEM = """You turn a coach's fault into body measurements that code can check on a skeleton.
Each item gives the sport, stroke, moment, body part, the fault, and what the coach asks for instead. For each item
list the one to three measurements that differ most directly between a player with the fault and a player doing what
the coach asks. For each measurement say the side, the moment, and whether the player WITH THE FAULT measures lower
or higher than the player who does it right.
side: hitting is the side of the hand that holds the racket, the rear hand on a golf club or a bat, or the hand that
punches, throws or bowls; other is the opposite side. Use none for measurements marked (no side).
moment: before is the set-up and backswing, contact is the hit, release or landing punch, after is the follow through,
whole is all the time.
Give an empty list when no listed measurement would show the difference: grip details, the face or angle of the
racket, club or bat, timing, feel, thoughts, breathing, ball flight. Do not force a match. Never answer from what is
usually good technique, only from the two texts."""


def menu() -> str:
    return "\n".join([*(f"- {k}: {v}" for k, v in SIDED.items()), *(f"- {k} (no side): {v}" for k, v in PLAIN.items())])


SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["items"],
    "properties": {"items": {"type": "array", "items": {
        "type": "object", "additionalProperties": False, "required": ["item", "measurements"],
        "properties": {"item": {"type": "integer"}, "measurements": {"type": "array", "maxItems": 3, "items": {
            "type": "object", "additionalProperties": False, "required": ["measure", "side", "moment", "with_fault"],
            "properties": {"measure": {"type": "string", "enum": [*SIDED, *PLAIN]},
                           "side": {"type": "string", "enum": [*SIDES, "none"]},
                           "moment": {"type": "string", "enum": list(MOMENTS)},
                           "with_fault": {"type": "string", "enum": ["lower", "higher"]}}}}}}}}}


def question(rows: list[dict]) -> str:
    """The text Claude sees. What the clip shows (fault or fix) is not in it, and must never be added."""
    lines = [f"{i}. {r['sport']}, {r['stroke']}, {str(r['phase']).replace('_', ' ')}, {r['body_part']}. "
             f"Fault: {str(r['fault'] or '').strip() or 'not doing what the coach asks.'} Coach asks: {r['cue']}"
             for i, r in enumerate(rows)]
    return f"Measurements:\n{menu()}\n\nItems:\n" + "\n".join(lines)


def read_answer(answer: dict, rows: list[dict]) -> dict[str, list]:
    """key -> [[column, moment, +1 when the fault measures higher or -1], ...]. Lines that make no sense are dropped."""
    out: dict[str, list] = {}
    for a in answer.get("items", []):
        i = a.get("item")
        if not isinstance(i, int) or not 0 <= i < len(rows) or rows[i]["key"] in out:
            continue
        kept = []
        for m in a.get("measurements", [])[:3]:
            name = m["measure"] if m["measure"] in PLAIN else f"{m['measure']}:{m['side']}"
            if name in COLUMNS and m["moment"] in MOMENTS and name not in [k[0] for k in kept]:
                kept.append([name, m["moment"], 1 if m["with_fault"] == "higher" else -1])
        out[rows[i]["key"]] = kept
    return out


def wanted(root: Path, out: Path, before: Path | None = None) -> list[dict]:
    """Usable fault-or-fix rows that have no line in `out` yet. Many rows name only the fix; those are asked too."""
    done = {r["key"] for r in files.read_jsonl(out)}
    return [r for r in files.load_rows(root, before=before) if r["key"] not in done and r["frames_show"] in
            ("fault", "fix") and str(r["cue"] or "").strip()]


def save(out: Path, got: dict[str, list]) -> None:
    with out.open("a", encoding="utf-8") as f:
        for k, v in got.items():
            f.write(json.dumps({"key": k, "measures": v, **files.PROVENANCE}) + "\n")


def clip_table(x: np.ndarray, mask: np.ndarray, advice: tuple[float, float] | None = None) -> np.ndarray:
    """Every column at every moment for one packed clip: (columns, stats). NaN where the clip cannot say.

    advice: seconds into the clip at which the coach says the cue. "spoken" is the middle value around that time,
    because a ten-second clip often shows the wrong way and the right way one after the other.
    """
    out = np.full((len(COLUMNS), len(STATS)), np.nan, np.float32)
    if mask.sum() < 8:
        return out
    x = x.astype(np.float32)
    speed = np.linalg.norm(velocity(x, mask), axis=2)
    if np.percentile(speed[mask, AT[15]], 95) > np.percentile(speed[mask, AT[16]], 95):
        x, speed = features.mirrored(x), speed[:, MIRROR]
    s = features.series(x)
    cols = {}
    for m in SIDED:
        for side, end in zip(SIDES, ("busy", "other")):
            if m == "hand_speed":
                cols[f"{m}:{side}"] = speed[:, AT[16 if end == "busy" else 15]]
            elif m == "hand_out":  # x points to the player's left; the hitting hand is the right one here
                cols[f"{m}:{side}"] = s[f"hand_across_{end}"] * (-1 if end == "busy" else 1)
            else:
                cols[f"{m}:{side}"] = s[f"{m}_{end}"]
    cols |= {k: s[k] for k in ("hands_apart", "head_height", "head_forward", "lean_forward", "stance_width",
                               "hip_height")}
    cols |= {k: np.abs(s[k]) for k in ("lean_side", "shoulder_turn", "hip_turn", "turn_gap", "shoulder_tilt")}
    cols |= {"head_off_centre": np.abs(s["head_side"]), "head_speed": speed[:, AT[0]],
             "hip_speed": speed[:, [AT[23], AT[24]]].mean(1),
             "foot_speed": speed[:, [AT[j] for j in (27, 28, 31, 32)]].mean(1)}
    v = np.stack([cols[c] for c in COLUMNS])
    peak = int(np.argmax(np.where(mask, speed[:, AT[16]], -1)))
    for k, (a, b) in enumerate(_WINDOW.values()):
        i = np.arange(max(0, peak + a), min(len(mask), peak + b))
        i = i[mask[i]]
        if len(i):
            out[:, k] = v[:, i].mean(1)
    out[:, 3:6] = np.percentile(v[:, mask], (10, 50, 90), axis=1).T
    if advice is not None:
        near = mask & (np.abs(np.arange(len(mask)) / FPS - sum(advice) / 2) <= (advice[1] - advice[0]) / 2 + 0.5)
        if near.sum() >= 4:
            out[:, 6] = np.median(v[:, near], axis=1)
    return out


def usual(table: np.ndarray, places: list[np.ndarray], train: np.ndarray, least: int = 40) -> np.ndarray:
    """Each value as "how far from the usual", in spreads, among training clips of the same stroke.

    places holds codes from specific to general. A stroke with under `least` training clips falls back to the next.
    """
    out = np.full(table.shape, np.nan, np.float32)
    todo = np.ones(len(table), bool)
    for code in [*places, np.zeros(len(table), int)]:
        for c in np.unique(code[todo]):
            ref = table[train & (code == c)]
            if len(ref) < least and code.any():
                continue
            with warnings.catch_warnings():  # a moment no clip of this stroke shows stays unknown
                warnings.simplefilter("ignore", RuntimeWarning)
                lo, mid, hi = np.nanpercentile(ref, (25, 50, 75), axis=0)
            use = todo & (code == c)
            out[use] = (table[use] - mid) / np.maximum((hi - lo) / 1.35, 1e-3)
            todo &= ~use
    return np.clip(out, -4, 4)


DIRECTED = ("at_moment", "contact", "middle", "extreme", "spoken", "measures")


def directed(z: np.ndarray, lines: list[list]) -> np.ndarray:
    """How far each clip sits in its own fault's direction (positive: towards the fault), and in how many measures."""
    at, st = {c: i for i, c in enumerate(COLUMNS)}, {s: i for i, s in enumerate(STATS)}
    out = np.full((len(z), len(DIRECTED)), np.nan, np.float32)
    for i, ms in enumerate(lines):
        out[i, -1] = len(ms)
        if ms:
            v = np.array([[z[i, at[c], st["p50" if m == "whole" else m]] * d, z[i, at[c], st["contact"]] * d,
                           z[i, at[c], st["p50"]] * d, z[i, at[c], st["p90" if d > 0 else "p10"]] * d,
                           z[i, at[c], st["spoken"]] * d]
                          for c, m, d in ms])
            ok = np.isfinite(v)
            out[i, :-1] = np.where(ok.any(0), np.where(ok, v, 0).sum(0) / np.maximum(ok.sum(0), 1), np.nan)
    return out


def average(d: np.ndarray) -> np.ndarray:
    """One number from the readings, NaN when no measurement was named or none could be read."""
    v = d[:, :-1]
    ok = np.isfinite(v)
    return np.where(ok.any(1), np.where(ok, v, 0).sum(1) / np.maximum(ok.sum(1), 1), np.nan)


def asked(lines: list[list]) -> np.ndarray:
    """Which measurements were named, which way, and how many: known without the clip, so every method gets it.

    The count matters. A fix is more often written down without the fault it cures, so having no measurement already
    hints at "fix", and that hint must not be credited to the movement.
    """
    at = {c: i for i, c in enumerate(COLUMNS)}
    out = np.zeros((len(lines), len(COLUMNS) + 2), np.float32)
    for i, ms in enumerate(lines):
        out[i, -2:] = len(ms), not ms
        for c, _, d in ms:
            out[i, at[c]] = d
    return out
