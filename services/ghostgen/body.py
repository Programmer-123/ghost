"""The body a swing model sees: which joints, in what coordinates, and the player's bone lengths. Owner: aryan.

A swing file (measure/hit_files.py) holds 33 joints a frame, hip-centred, y up, in metres. The model works on
16 points taken from them, each divided by the swing's torso length (hip centre to shoulder centre, the
median over the window, proshape.joints.torso_length):

    nose, both shoulders, elbows and wrists, HALF THE HIP LINE, both knees, ankles, heels and toes

The two hips are one point because the file is hip-centred: the left hip is always minus the right hip, and
a model with independent noise on each coordinate must not be shown the same number twice. These are the
joints measure.body reads for the hit table's body numbers, so a rebuilt skeleton can be re-measured by the
same code. BODY_JOINTS (11 to 16 and 23 to 28) are the ones an error is averaged over.

A swing's weights are a (16 points, 3 axes, k bumps) block, flattened point by point: index
(point * 3 + axis) * k + bump.

Joints the model does not cover (the face, the hand points and the racket) are carried from the base
swing: each moves by exactly as much as the joint it hangs from (nose, wrist, hitting wrist), so those
bones never stretch. The player's bone lengths are the medians over their training swings
(coach.own_swing.bone_medians), and project_bones is coach.own_swing.rescale: every bone in
physics.skeleton.BONES set to that length, walking outwards from the hips and shoulders.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from coach.own_swing import bone_medians, rescale
from ghostgen.basis import Basis, BasisError, max_gap_s
from physics.skeleton import ARM, BONES, L_HIP, L_SH, N_POINTS, NOSE, R_HIP, R_SH, RACKET_THROAT, RACKET_TIP, to_array
from physics.skeleton import racket_bones
from proshape.dense import MAX_GAP_S

N_JOINTS = 33
BODY_JOINTS = (11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28)
# The model's points, in order. None is half the hip line: (right hip - left hip) / 2.
POINT_JOINTS: tuple[int | None, ...] = (0, 11, 12, 13, 14, 15, 16, None, 25, 26, 27, 28, 29, 30, 31, 32)
POINT_NAMES = ("nose", "left shoulder", "right shoulder", "left elbow", "right elbow", "left wrist", "right wrist",
               "hips", "left knee", "right knee", "left ankle", "right ankle", "left heel", "right heel",
               "left toes", "right toes")
N_PTS = len(POINT_JOINTS)
HIP_POINT = POINT_JOINTS.index(None)
# joint -> (point, sign): where a modelled joint's position comes from.
JOINT_POINT: dict[int, tuple[int, float]] = {j: (p, 1.0) for p, j in enumerate(POINT_JOINTS) if j is not None}
JOINT_POINT[L_HIP] = (HIP_POINT, -1.0)
JOINT_POINT[R_HIP] = (HIP_POINT, 1.0)
MODEL_JOINTS = tuple(sorted(JOINT_POINT))
# How much each point counts in a mean over BODY_JOINTS (the hip point stands for two joints).
BODY_WEIGHT = np.array([0.0 if j is not None and j not in BODY_JOINTS else (2.0 if j is None else 1.0)
                        for j in POINT_JOINTS]) / len(BODY_JOINTS)
MIN_FRAMES = 12  # real frames a swing needs inside the window: about 18 a second
FACE = tuple(range(1, 11))


class BodyError(ValueError):
    """A swing can't be put into the model's coordinates (too few frames, a joint lost for too long)."""


def parents(hand: str) -> dict[int, int]:
    """Each carried point -> the modelled joint it moves with."""
    out = {j: NOSE for j in FACE}
    for side in ("L", "R"):
        a = ARM[side]
        out.update({a["pinky"]: a["wr"], a["index"]: a["wr"], a["thumb"]: a["wr"]})
    out[RACKET_TIP] = out[RACKET_THROAT] = ARM[hand]["wr"]
    return out


def hip_centred(P: np.ndarray) -> np.ndarray:
    """The frames with the hip centre at the origin (a frame with a hip missing becomes all missing)."""
    return P - ((P[:, L_HIP] + P[:, R_HIP]) / 2)[:, None, :]


def torso_m(P: np.ndarray) -> float:
    """Median hip-centre to shoulder-centre distance over the frames."""
    d = np.linalg.norm((P[:, L_SH] + P[:, R_SH]) / 2 - (P[:, L_HIP] + P[:, R_HIP]) / 2, axis=1)
    d = d[np.isfinite(d) & (d > 0)]
    if not d.size:
        raise BodyError("the shoulders or the hips are never seen in this swing, so its size can't be measured")
    return float(np.median(d))


def to_points(P: np.ndarray, torso: float) -> np.ndarray:
    """(frames, 33 or more, 3) hip-centred joints -> (frames, 16, 3) model points in torso lengths."""
    out = np.empty((len(P), N_PTS, 3))
    for p, j in enumerate(POINT_JOINTS):
        out[:, p] = (P[:, R_HIP] - P[:, L_HIP]) / 2 if j is None else P[:, j]
    return out / float(torso)


def to_joints(points: np.ndarray, torso: float = 1.0, width: int = N_POINTS) -> np.ndarray:
    """(frames, 16, 3) model points -> (frames, width, 3) joints, missing (NaN) where the model has none."""
    out = np.full((len(points), width, 3), np.nan)
    for j, (p, sign) in JOINT_POINT.items():
        out[:, j] = sign * float(torso) * points[:, p]
    return out


def rebuild(basis: Basis, w: np.ndarray, tau: np.ndarray, phi: np.ndarray | None = None) -> np.ndarray:
    """(frames, 16, 3): the points a weight vector draws at these times."""
    phi = basis.phi(tau) if phi is None else phi
    return np.einsum("nk,pck->npc", phi, np.asarray(w, dtype=float).reshape(N_PTS, 3, basis.k))


def size(basis: Basis) -> int:
    """How many numbers one swing's weight vector has."""
    return N_PTS * 3 * basis.k


@dataclass
class Prepared:
    """One swing in the model's coordinates."""

    id: str
    w: np.ndarray  # (16 * 3 * k,) the fitted weights
    tau: np.ndarray  # (frames,) seconds from contact, inside the window
    points: np.ndarray  # (frames, 16, 3) torso lengths, NaN where a joint is missing
    torso_m: float
    P: np.ndarray  # (frames, 35, 3) the same frames as the file has them (hip-centred, metres, NaN = missing)
    t: np.ndarray  # (frames,) the file's own clock
    t_hit: float
    index: np.ndarray  # which of the file's frames these are
    hand: str = "R"


def prepare(swing: dict[str, Any], t_hit: float, basis: Basis, hand: str = "R",
            min_frames: int = MIN_FRAMES, max_gap: float = MAX_GAP_S) -> Prepared:
    """A swing file as fitted weights. Raises BodyError, saying why, when the swing can't be used."""
    name = str(swing.get("id"))
    frames = swing.get("frames") or []
    if len(frames) < 2:
        raise BodyError(f"swing {name} has no frames")
    t = np.array([float(f["t"]) for f in frames])
    if not np.isfinite(t_hit):
        raise BodyError(f"swing {name} has no moment of contact")
    if not np.all(np.diff(t) > 0):
        raise BodyError(f"swing {name} has frame times that do not increase")
    tau = t - float(t_hit)
    keep = np.flatnonzero(basis.inside(tau))
    if keep.size < min_frames:
        raise BodyError(f"swing {name} has {keep.size} frames inside the window ({min_frames} needed)")
    P = hip_centred(to_array(swing)[keep])
    tau = tau[keep]
    torso = torso_m(P)
    pts = to_points(P, torso)
    ok = np.isfinite(pts).all(axis=2)  # (frames, points)
    for p in range(N_PTS):
        if ok[:, p].all() and p > 0:
            continue  # seen in every frame, like the point before it that was checked
        if ok[:, p].sum() < min_frames or max_gap_s(tau[ok[:, p]], basis.tau_min, basis.tau_max) > max_gap + 1e-9:
            raise BodyError(f"swing {name}: the {POINT_NAMES[p]} is missing for more than {max_gap:g} s of the window")
    w = np.empty((N_PTS, 3, basis.k))
    try:
        if ok.all():
            w[:] = basis.fit(tau, pts.reshape(len(tau), -1)).T.reshape(N_PTS, 3, basis.k)
        else:
            for p in range(N_PTS):
                w[p] = basis.fit(tau[ok[:, p]], pts[ok[:, p], p]).T
    except (BasisError, np.linalg.LinAlgError) as exc:
        raise BodyError(f"swing {name} can't be fitted: {exc}") from exc
    return Prepared(id=name, w=w.reshape(-1), tau=tau, points=pts, torso_m=torso, P=P, t=t[keep],
                    t_hit=float(t_hit), index=keep, hand=hand)


# ---- bones --------------------------------------------------------------------------------------------

def bone_pairs(hand: str, racket: bool) -> list[tuple[int, int]]:
    return list(BONES) + (racket_bones(hand) if racket else [])


def player_bones(arrays: list[np.ndarray], hand: str) -> dict[tuple[int, int], float]:
    """The player's bone lengths in metres: the median of each bone over these swings' frames."""
    racket = any(np.isfinite(P[:, RACKET_TIP]).any() and np.isfinite(P[:, RACKET_THROAT]).any() for P in arrays)
    return bone_medians(arrays, bone_pairs(hand, racket))


def project_bones(P: np.ndarray, bones: dict[tuple[int, int], float], hand: str) -> np.ndarray:
    """Every bone set to the player's length, joint directions kept (coach.own_swing.rescale)."""
    return rescale(P, bones, hand)


def bone_error_m(P: np.ndarray, bones: dict[tuple[int, int], float]) -> float:
    """The largest difference between any bone in any frame and the player's length, metres."""
    worst = 0.0
    for (a, b), length in bones.items():
        d = np.linalg.norm(P[:, b] - P[:, a], axis=1)
        d = d[np.isfinite(d)]
        if d.size:
            worst = max(worst, float(np.max(np.abs(d - length))))
    return worst


def carry(P_new: np.ndarray, P_base: np.ndarray, hand: str) -> np.ndarray:
    """Fill the points the model does not cover: each keeps its place against the joint it hangs from."""
    out = P_new.copy()
    for child, parent in parents(hand).items():
        out[:, child] = P_base[:, child] + (P_new[:, parent] - P_base[:, parent])
    return out
