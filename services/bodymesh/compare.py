"""Comparisons: refined joints against the truth (MOCK) or against MediaPipe on the same hit. Owner: aryan.

    joint_errors(A, B)         per-frame, per-joint 3D distance after both are hip-centred, metres
    bone_spread(X)             each bone's length sd / mean across the frames
    jitter(X, times)           mean squared third difference of a joint's path (fusion's R3 measure), m^2
    angle_table(X)             the joint angles (degrees) at elbows, shoulders, wrists and knees, every frame
    numbers(X, times, contact) the swing numbers the repo computes from a skeleton, with the repo's own functions

numbers() calls physics.metrics.measure (elbow, wrist angle, shoulder turn, wrist release, stance),
physics.metrics.hand_vs_front_foot, and measure.body.body_numbers (hand speed, contact height). The spec says
"the 12 numbers"; the repo defines no list of twelve, so these are the 8 skeleton numbers it does compute.
Each skeleton is read in its own metres (body_numbers is given the skeleton's own height, so its scale is 1).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from bodymesh.core import BONES, JOINTS, N_JOINTS, SLOT, root
from physics.skeleton import ARM, L_HIP, L_KNEE, L_SH, N_POINTS, R_HIP, R_KNEE, R_SH, L_ANKLE, R_ANKLE

NUMBERS: tuple[str, ...] = ("elbow_at_contact_deg", "wrist_at_contact_deg", "shoulder_turn_deg", "wrist_release_ms",
                            "stance_open_deg", "hand_vs_front_foot_m", "hand_speed_mps", "contact_height_m")
ANGLES: dict[str, tuple[int, int, int]] = {
    "left elbow": (L_SH, ARM["L"]["el"], ARM["L"]["wr"]), "right elbow": (R_SH, ARM["R"]["el"], ARM["R"]["wr"]),
    "left shoulder": (L_HIP, L_SH, ARM["L"]["el"]), "right shoulder": (R_HIP, R_SH, ARM["R"]["el"]),
    "left wrist": (ARM["L"]["el"], ARM["L"]["wr"], ARM["L"]["index"]),
    "right wrist": (ARM["R"]["el"], ARM["R"]["wr"], ARM["R"]["index"]),
    "left knee": (L_HIP, L_KNEE, L_ANKLE), "right knee": (R_HIP, R_KNEE, R_ANKLE),
}


def hip_centred(X: np.ndarray) -> np.ndarray:
    return X - root(X)[..., None, :]


def joint_errors(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """(T, N_JOINTS) distance between A and B after each is hip-centred. A and B must share axes."""
    return np.linalg.norm(hip_centred(A) - hip_centred(B), axis=-1)


def bone_spread(X: np.ndarray) -> np.ndarray:
    """(len(BONES),) each bone's length sd / mean across the frames, ignoring frames where it is missing."""
    out = np.full(len(BONES), np.nan)
    for b, (i, j) in enumerate(BONES):
        ln = np.linalg.norm(X[:, SLOT[i]] - X[:, SLOT[j]], axis=1)
        ln = ln[np.isfinite(ln)]
        if len(ln) >= 3 and np.mean(ln) > 0:
            out[b] = float(np.std(ln) / np.mean(ln))
    return out


def jitter(X: np.ndarray, joint: int) -> float:
    """Mean squared third difference of one joint's hip-centred path over evenly spaced frames, m^2."""
    p = hip_centred(X)[:, SLOT[joint]]
    d3 = np.diff(p, n=3, axis=0)
    s = np.sum(d3 * d3, axis=1)
    s = s[np.isfinite(s)]
    return float(np.mean(s)) if len(s) else float("nan")


def angle_table(X: np.ndarray) -> dict[str, np.ndarray]:
    """Joint angles in degrees at every frame (physics.metrics.joint_angle)."""
    from physics.metrics import joint_angle

    return {name: joint_angle(X[:, SLOT[a]], X[:, SLOT[b]], X[:, SLOT[c]]) for name, (a, b, c) in ANGLES.items()}


def to_points(X_swing: np.ndarray) -> np.ndarray:
    """(T, 35, 3) physics.skeleton's layout from refined-joint-layout arrays in the swing frame; NaN elsewhere."""
    P = np.full((len(X_swing), N_POINTS, 3), np.nan)
    P[:, list(JOINTS)] = X_swing
    return P


def numbers(X_swing: np.ndarray, times: np.ndarray, contact: int, hand: str = "R") -> dict[str, float]:
    """The swing numbers of one skeleton in the swing file's frame (hip-centred, y up, metres), NaN where the repo's
    functions give none. contact: the frame of contact."""
    from measure.body import CHAIN_PER_HEIGHT, Pose, body_numbers, chain_length_m
    from physics.metrics import hand_vs_front_foot, measure
    from physics.skeleton import up_vector

    P = to_points(X_swing)
    T = len(P)
    fps = float(1.0 / np.median(np.diff(times)))
    frames = [{"joints": np.nan_to_num(P[i, :33], nan=0.0).tolist()} for i in range(T)]
    swing = {"fps": fps, "contactFrame": int(contact), "hand": hand, "frames": frames}
    out = {k: float("nan") for k in NUMBERS}
    try:
        m = measure(swing, fps_real=fps, hand=hand)
        for k in NUMBERS[:5]:
            v = m.get(k)
            out[k] = float(v) if v is not None and math.isfinite(v) else float("nan")
    except ValueError:
        pass
    try:
        out["hand_vs_front_foot_m"] = float(hand_vs_front_foot(P, hand, contact, up_vector(P)))
    except ValueError:
        pass
    chain = chain_length_m(P)
    pose = Pose(index=np.arange(T), t=np.asarray(times, float), world=P[:, :33], vis=np.ones((T, 33)))
    body, _ = body_numbers(pose, float(times[contact]), hand, None if chain is None else chain / CHAIN_PER_HEIGHT,
                           fps=fps)
    for k in ("hand_speed_mps", "contact_height_m"):
        v = body.get(k)
        out[k] = float(v) if v is not None else float("nan")
    return out


def interp_mesh(mesh: np.ndarray, mesh_times: np.ndarray, times: np.ndarray) -> np.ndarray:
    """The raw mesh joints carried to every frame by straight lines between its frames (what you would have at
    240 fps without the smoother). Held flat outside the mesh frames."""
    out = np.empty((len(times), N_JOINTS, 3))
    for j in range(N_JOINTS):
        for a in range(3):
            out[:, j, a] = np.interp(times, mesh_times, mesh[:, j, a])
    return out


def summary(values: list[float] | np.ndarray) -> dict[str, Any]:
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    if not len(v):
        return {"n": 0, "median": None}
    return {"n": int(len(v)), "median": float(np.median(v)), "p90": float(np.percentile(v, 90)),
            "max": float(np.max(v))}


__all__ = ["ANGLES", "NUMBERS", "angle_table", "bone_spread", "hip_centred", "interp_mesh", "jitter", "joint_errors",
           "numbers", "summary", "to_points"]
