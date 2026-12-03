"""The body's fixed shape: bone lengths made exact, and the other 21 landmarks carried along. Owner: aryan.

    project(P, L)            the nearest pose whose 12 bones are exactly L long (walks out from the hip centre)
    raw_bone_lengths(P)      every bone's length in every frame, as the pose model gave it
    carry(raw33, P_raw, P)   the 21 landmarks the estimator doesn't solve, moved rigidly with their segment
    segment_frames(P)        where each of those landmarks hangs: a point and a set of axes on its segment

P is (..., 12, 3) in the order of config.SOLVED. Everything here is pure array maths with no file reading.
"""

from __future__ import annotations

import numpy as np

from fusion.config import (BONES, CARRIED, L_ANKLE, L_EL, L_HIP, L_KNEE, L_SH, L_WR, N_LANDMARKS, R_ANKLE, R_EL,
                          R_HIP, R_KNEE, R_SH, R_WR, SLOT, SOLVED)

BONE_A = np.array([SLOT[a] for a, _ in BONES])
BONE_B = np.array([SLOT[b] for _, b in BONES])
# The limbs, from the trunk outwards: (parent joint, child joint, bone number in BONES).
LIMBS: tuple[tuple[int, int, int], ...] = (
    (L_SH, L_EL, 4), (L_EL, L_WR, 5), (R_SH, R_EL, 6), (R_EL, R_WR, 7),
    (L_HIP, L_KNEE, 8), (L_KNEE, L_ANKLE, 9), (R_HIP, R_KNEE, 10), (R_KNEE, R_ANKLE, 11),
)
UP = np.array([0.0, 1.0, 0.0])


def _unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.where(n > 0, n, 1.0)


def raw_bone_lengths(P: np.ndarray) -> np.ndarray:
    """Every bone's length (..., 12) from joints (..., 12, 3). NaN joints give NaN lengths."""
    return np.linalg.norm(P[..., BONE_A, :] - P[..., BONE_B, :], axis=-1)


def project(P: np.ndarray, L: np.ndarray, iterations: int = 6) -> np.ndarray:
    """The pose nearest P (..., 12, 3) whose bones have exactly the lengths L ((12,), or (..., 12) one set per pose).

    It walks out from the hip centre, which stays where it is. The hips go L[1] apart along their own line. The
    two shoulders must satisfy three lengths at once (each trunk side and the shoulder line), so they take the
    smallest move that does: a few Newton steps on the three lengths. Each limb joint then moves along the line
    from its (already placed) parent to itself until the bone is right."""
    P = np.asarray(P, dtype=float)
    L = np.asarray(L, dtype=float)[..., None]  # (..., 12, 1): L[..., i, :] is one bone, ready to scale a vector
    out = P.copy()
    lh, rh, ls, rs = SLOT[L_HIP], SLOT[R_HIP], SLOT[L_SH], SLOT[R_SH]
    centre = 0.5 * (P[..., lh, :] + P[..., rh, :])
    line = _unit(P[..., rh, :] - P[..., lh, :])
    out[..., lh, :] = centre - 0.5 * L[..., 1, :] * line
    out[..., rh, :] = centre + 0.5 * L[..., 1, :] * line
    sl, sr = P[..., ls, :].copy(), P[..., rs, :].copy()
    hl, hr = out[..., lh, :], out[..., rh, :]
    for _ in range(iterations):
        dl, dr, dw = sl - hl, sr - hr, sl - sr
        nl, nr, nw = (np.linalg.norm(d, axis=-1, keepdims=True) for d in (dl, dr, dw))
        c = np.concatenate([nl - L[..., 2, :], nr - L[..., 3, :], nw - L[..., 0, :]], axis=-1)  # the lengths' errors
        J = np.zeros(c.shape + (6,))  # d(errors) / d(left shoulder, right shoulder)
        J[..., 0, :3] = dl / nl
        J[..., 1, 3:] = dr / nr
        J[..., 2, :3] = dw / nw
        J[..., 2, 3:] = -dw / nw
        step = np.swapaxes(J, -1, -2) @ np.linalg.solve(J @ np.swapaxes(J, -1, -2), c[..., None])
        sl, sr = sl - step[..., :3, 0], sr - step[..., 3:, 0]
    out[..., ls, :], out[..., rs, :] = sl, sr
    for parent, child, bone in LIMBS:
        a, b = SLOT[parent], SLOT[child]
        out[..., b, :] = out[..., a, :] + L[..., bone, :] * _unit(P[..., b, :] - out[..., a, :])
    return out


def _trunk_frame(P: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(the middle of the shoulders, the chest's axes): x along the shoulder line, y up the spine, z = x cross y."""
    ls, rs = P[..., SLOT[L_SH], :], P[..., SLOT[R_SH], :]
    mid = 0.5 * (ls + rs)
    x = _unit(rs - ls)
    spine = mid - 0.5 * (P[..., SLOT[L_HIP], :] + P[..., SLOT[R_HIP], :])
    y = _unit(spine - np.sum(spine * x, axis=-1, keepdims=True) * x)
    return mid, np.stack([x, y, np.cross(x, y)], axis=-1)


def _limb_frame(a: np.ndarray, b: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Axes on the bone from a to b: x along it, z across it and the reference direction, y = z cross x."""
    x = _unit(b - a)
    z = _unit(np.cross(x, ref))
    return np.stack([x, np.cross(z, x), z], axis=-1)


def segment_frames(P: np.ndarray) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray]]:
    """For each of the 21 other landmarks: (the point it hangs from, the axes of its segment), from joints P.

    The head hangs from the middle of the shoulders in the chest's axes. A hand hangs from its wrist and a foot
    from its ankle, in axes made from the bone and a second direction (straight up for a forearm, the hip line
    for a shank). The simulator places its extra landmarks with these; the estimator's carry() needs no second
    direction because it turns a hand or a foot by the smallest rotation that moves the bone."""
    mid, chest = _trunk_frame(P)
    hip_line = P[..., SLOT[R_HIP], :] - P[..., SLOT[L_HIP], :]
    anchor: dict[int, np.ndarray] = {}
    frame: dict[int, np.ndarray] = {}
    for j, (kind, (a, b)) in CARRIED.items():
        if kind == "trunk":
            anchor[j], frame[j] = mid, chest
        else:
            pa, pb = P[..., SLOT[a], :], P[..., SLOT[b], :]
            anchor[j] = pb
            frame[j] = _limb_frame(pa, pb, UP if b in (L_WR, R_WR) else hip_line)
    return anchor, frame


def smallest_turn(u: np.ndarray, w: np.ndarray) -> np.ndarray:
    """The smallest rotation (..., 3, 3) that turns the unit vectors u onto the unit vectors w."""
    axis = np.cross(u, w)
    c = np.sum(u * w, axis=-1)[..., None, None]
    K = np.zeros(axis.shape[:-1] + (3, 3))
    K[..., 0, 1], K[..., 0, 2] = -axis[..., 2], axis[..., 1]
    K[..., 1, 0], K[..., 1, 2] = axis[..., 2], -axis[..., 0]
    K[..., 2, 0], K[..., 2, 1] = -axis[..., 1], axis[..., 0]
    return np.eye(3) + K + (K @ K) / (1.0 + np.where(c > -1.0 + 1e-9, c, -1.0 + 1e-9))


def carry(raw: np.ndarray, fused: np.ndarray) -> np.ndarray:
    """All 33 landmarks (..., 33, 3): the 12 solved joints from `fused` (..., 12, 3), and the other 21 moved
    rigidly with their segment from where the raw landmarks `raw` (..., 33, 3) had them.

    A landmark stays missing (NaN) when it is missing in the raw frame or its segment's raw joints are."""
    raw = np.asarray(raw, dtype=float)
    out = np.full(raw.shape, np.nan)
    solved = list(SOLVED)
    out[..., solved, :] = fused
    raw12 = raw[..., solved, :]
    raw_mid, raw_chest = _trunk_frame(raw12)
    mid, chest = _trunk_frame(fused)
    trunk_turn = chest @ np.swapaxes(raw_chest, -1, -2)
    for j, (kind, (a, b)) in CARRIED.items():
        if kind == "trunk":
            moved = mid + (trunk_turn @ (raw[..., j, :] - raw_mid)[..., None])[..., 0]
        else:
            ra, rb = raw12[..., SLOT[a], :], raw12[..., SLOT[b], :]
            turn = smallest_turn(_unit(rb - ra), _unit(fused[..., SLOT[b], :] - fused[..., SLOT[a], :]))
            moved = fused[..., SLOT[b], :] + (turn @ (raw[..., j, :] - rb)[..., None])[..., 0]
        out[..., j, :] = moved
    return out


__all__ = ["BONE_A", "BONE_B", "LIMBS", "carry", "project", "raw_bone_lengths", "segment_frames", "smallest_turn"]
