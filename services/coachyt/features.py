"""Simple movement measurements a coach could name, for the simple models. Owner: aryan.

About 230 numbers a clip: joint angles, leans, turns, heights and speeds, summarised over the clip and read at the
fastest moment of the busier hand. Clips where the left hand is busier are mirrored first, so "busy side" and
"other side" mean the same thing for left- and right-handers. Missing values stay missing (NaN).
"""

from __future__ import annotations

import numpy as np

from coachyt.pack import AT, FPS, JOINTS, MIRROR, velocity
from coachyt.vocab import PART_JOINTS


def _angle(a, b, c):
    u, v = a - b, c - b
    cos = (u * v).sum(-1) / np.maximum(np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1), 1e-6)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def _yaw(left, right):
    d = left - right
    return np.degrees(np.arctan2(-d[:, 2], d[:, 0]))


def mirrored(x: np.ndarray) -> np.ndarray:
    return x[..., MIRROR, :] * np.array([-1, 1, 1], x.dtype)


def series(p: np.ndarray) -> dict[str, np.ndarray]:
    """Named time series from packed positions (frames, joints, 3) whose busier hand is the right one."""
    g = {j: p[:, AT[j]] for j in JOINTS}
    sh, hip = (g[11] + g[12]) / 2, (g[23] + g[24]) / 2
    out = {}
    for side, (s, e, w, f, h, k, a, heel, toe) in {"busy": (12, 14, 16, 20, 24, 26, 28, 30, 32),
                                                   "other": (11, 13, 15, 19, 23, 25, 27, 29, 31)}.items():
        out[f"elbow_{side}"] = _angle(g[s], g[e], g[w])
        out[f"wrist_bend_{side}"] = _angle(g[e], g[w], g[f])
        out[f"arm_lift_{side}"] = _angle(g[h], g[s], g[e])
        out[f"knee_{side}"] = _angle(g[h], g[k], g[a])
        out[f"hip_bend_{side}"] = _angle(g[s], g[h], g[k])
        out[f"hand_height_{side}"] = g[w][:, 1] - g[s][:, 1]
        out[f"hand_forward_{side}"] = g[w][:, 2] - sh[:, 2]
        out[f"hand_across_{side}"] = g[w][:, 0] - sh[:, 0]
        out[f"elbow_gap_{side}"] = np.linalg.norm(g[e] - (g[s] + g[h]) / 2, axis=1)
        out[f"heel_lift_{side}"] = g[heel][:, 1] - g[toe][:, 1]
        out[f"foot_forward_{side}"] = g[a][:, 2] - hip[:, 2]
    turn_s, turn_h = _yaw(g[11], g[12]), _yaw(g[23], g[24])
    out |= {"hands_apart": np.linalg.norm(g[15] - g[16], axis=1), "head_height": g[0][:, 1] - sh[:, 1],
            "head_side": g[0][:, 0] - hip[:, 0], "head_forward": g[0][:, 2] - sh[:, 2],
            "lean_forward": sh[:, 2] - hip[:, 2], "lean_side": sh[:, 0] - hip[:, 0], "shoulder_turn": turn_s,
            "hip_turn": turn_h, "turn_gap": (turn_s - turn_h + 180) % 360 - 180,
            "shoulder_tilt": g[11][:, 1] - g[12][:, 1], "hip_tilt": g[23][:, 1] - g[24][:, 1],
            "stance_width": np.hypot(g[27][:, 0] - g[28][:, 0], g[27][:, 2] - g[28][:, 2]),
            "hip_height": hip[:, 1] - np.minimum(g[27][:, 1], g[28][:, 1])}
    return out


_ZERO = series(np.zeros((2, len(JOINTS), 3)))
SPEEDS = tuple(f"speed{q}_{j}" for j in JOINTS for q in ("50", "95"))
NAMES = tuple(f"{s}_{q}" for s in _ZERO for q in ("p10", "p50", "p90", "rate95", "at_peak")) + SPEEDS + (
    "posed_share", "peak_hand_speed", "busy_ratio")


def busy_right(x: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """The clips with the busier hand on the right: mirrored where the left wrist is the faster one."""
    out = x.copy()
    for i, (a, m) in enumerate(zip(x, mask)):
        if m.any():
            v = np.linalg.norm(velocity(a.astype(np.float32), m)[:, [AT[15], AT[16]]], axis=2)[m]
            if np.percentile(v[:, 0], 95) > np.percentile(v[:, 1], 95):
                out[i] = mirrored(a)
    return out


def clip_features(x: np.ndarray, mask: np.ndarray) -> np.ndarray:
    out = np.full(len(NAMES), np.nan, np.float32)
    if mask.sum() < 8:
        return out
    x = x.astype(np.float32)
    speed = np.linalg.norm(velocity(x, mask), axis=2)
    left, right = (np.percentile(speed[mask, AT[j]], 95) for j in (15, 16))
    if left > right:
        x, speed = mirrored(x), speed[:, MIRROR]
    peak = int(np.argmax(np.where(mask, speed[:, AT[16]], -1)))
    vals = []
    for v in series(x).values():
        d = np.abs(np.diff(v)) * FPS
        d = d[mask[1:] & mask[:-1]]
        near = slice(max(0, peak - 1), peak + 2)
        vals += [*np.percentile(v[mask], (10, 50, 90)), np.percentile(d, 95) if len(d) else np.nan,
                 float(v[near][mask[near]].mean())]
    for k in range(len(JOINTS)):
        vals += list(np.percentile(speed[mask, k], (50, 95)))
    vals += [mask.mean(), speed[peak, AT[16]], max(left, right) / max(min(left, right), 0.1)]
    out[:] = vals
    return out


def named_part(x: np.ndarray, mask: np.ndarray, group: str) -> np.ndarray:
    """The part the coach named, whichever it is, in the same columns: where it is against the hips, how wide its
    joints spread, and its speed. Read low, middle and high over the clip and at the hand's fastest moment."""
    out = np.full(7 * 4, np.nan, np.float32)
    if mask.sum() < 8:
        return out
    x = x.astype(np.float32)
    speed = np.linalg.norm(velocity(x, mask), axis=2)
    if np.percentile(speed[mask, AT[15]], 95) > np.percentile(speed[mask, AT[16]], 95):
        x, speed = mirrored(x), speed[:, MIRROR]
    at = [AT[j] for j in PART_JOINTS[group]]
    mid = x[:, at].mean(1)
    cols = np.c_[mid, np.abs(x[:, at] - mid[:, None]).mean(1), speed[:, at].mean(1)]
    peak = int(np.argmax(np.where(mask, speed[:, AT[16]], -1)))
    near = np.zeros(len(mask), bool)
    near[max(0, peak - 1):peak + 2] = True
    out[:] = np.r_[np.percentile(cols[mask], (10, 50, 90), axis=0).ravel(), cols[near & mask].mean(0)]
    return out


def table(x: np.ndarray, mask: np.ndarray) -> np.ndarray:
    return np.stack([clip_features(a, m) for a, m in zip(x, mask)]) if len(x) else np.zeros((0, len(NAMES)))
