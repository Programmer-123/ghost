"""The names, labels, joint layout and mapping table the bodymesh package shares. Owner: aryan.

    JOINTS, BONES, SWAP_GROUPS   the 15 joints the smoother refines, the 14 bones between them, left-right pairs
    MAPPING                      the mesh models' joints to the repo's layout (physics/skeleton.py), one table
    Intrinsics                   a pinhole camera: focal lengths and principal point in pixels
    BodymeshError                bad input, said in plain words (a ValueError)

Joint numbers are MediaPipe's (physics/skeleton.py). The smoother works in the camera frame: metres, x right,
y down, z forward along the lens axis (OpenCV's convention, and the frame the mesh models write).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from physics.skeleton import (L_ANKLE, L_EL, L_HIP, L_INDEX, L_KNEE, L_SH, L_WR, NOSE, R_ANKLE, R_EL, R_HIP, R_INDEX,
                              R_KNEE, R_SH, R_WR)

REPORT_ONLY = True  # nothing in this package feeds the coach, the trial runner, the hit table or the model
MEASURED, PREDICTED, MOCK, ASSUMED = "MEASURED", "PREDICTED", "MOCK", "ASSUMED"
REPORT_ONLY_LINE = "report only: nothing here changes the counted skeleton or any number in the hit table"


class BodymeshError(ValueError):
    """Input this package can't use: a damaged file, a missing joint, a folder it must not open."""


def refined_label(inputs_label: str) -> str:
    """A refined joint is the smoother's output: PREDICTED for a real recording, MOCK for simulated input."""
    return MOCK if inputs_label == MOCK else PREDICTED


# The joints the smoother refines, in the order their unknowns are stored.
JOINTS: tuple[int, ...] = (NOSE, L_SH, R_SH, L_EL, R_EL, L_WR, R_WR, L_INDEX, R_INDEX, L_HIP, R_HIP, L_KNEE, R_KNEE,
                           L_ANKLE, R_ANKLE)
SLOT: dict[int, int] = {j: i for i, j in enumerate(JOINTS)}
N_JOINTS = len(JOINTS)
NAMES: dict[int, str] = {
    NOSE: "nose", L_SH: "left shoulder", R_SH: "right shoulder", L_EL: "left elbow", R_EL: "right elbow",
    L_WR: "left wrist", R_WR: "right wrist", L_INDEX: "left index", R_INDEX: "right index", L_HIP: "left hip",
    R_HIP: "right hip", L_KNEE: "left knee", R_KNEE: "right knee", L_ANKLE: "left ankle", R_ANKLE: "right ankle",
}

# Bones held at one length through a clip: fusion's twelve (fusion/config.py BONES, the trunk sides included)
# plus wrist to index on each hand. The nose has no bone: the head turns on the neck.
BONES: tuple[tuple[int, int], ...] = (
    (L_SH, R_SH), (L_HIP, R_HIP), (L_SH, L_HIP), (R_SH, R_HIP),
    (L_SH, L_EL), (L_EL, L_WR), (R_SH, R_EL), (R_EL, R_WR),
    (L_HIP, L_KNEE), (L_KNEE, L_ANKLE), (R_HIP, R_KNEE), (R_KNEE, R_ANKLE),
    (L_WR, L_INDEX), (R_WR, R_INDEX),
)
BONE_NAMES: tuple[str, ...] = tuple(f"{NAMES[a]} - {NAMES[b]}" for a, b in BONES)

# A left-right swap exchanges the labels of a group's pairs. Arms (with the shoulders) and legs (with the hips)
# are tested apart, because a pose model can swap the legs and keep the arms.
SWAP_GROUPS: dict[str, tuple[tuple[int, int], ...]] = {
    "arms": ((L_SH, R_SH), (L_EL, R_EL), (L_WR, R_WR), (L_INDEX, R_INDEX)),
    "legs": ((L_HIP, R_HIP), (L_KNEE, R_KNEE), (L_ANKLE, R_ANKLE)),
}
GROUP_NAMES: tuple[str, ...] = tuple(SWAP_GROUPS)


def swap_permutation(groups: tuple[str, ...] | list[str]) -> np.ndarray:
    """(N_JOINTS,) slot order that swaps left and right in the named groups: X[:, perm] is the swapped clip."""
    perm = np.arange(N_JOINTS)
    for g in groups:
        if g not in SWAP_GROUPS:
            raise BodymeshError(f"unknown swap group {g!r}; the groups are {', '.join(GROUP_NAMES)}")
        for a, b in SWAP_GROUPS[g]:
            perm[SLOT[a]], perm[SLOT[b]] = SLOT[b], SLOT[a]
    return perm


def root(X: np.ndarray) -> np.ndarray:
    """The hip centre (..., 3) of joints (..., N_JOINTS, 3)."""
    return 0.5 * (X[..., SLOT[L_HIP], :] + X[..., SLOT[R_HIP], :])


# ---- the mapping table ---------------------------------------------------------------------------------------------
# One row per refined joint: (repo joint, SMPL / SMPL-X body joint, SAM 3D Body keypoint name, note).
# SMPL and SMPL-X share their first 22 body joints and their order (0 pelvis, 1 left_hip, 2 right_hip, 4 left_knee,
# 5 right_knee, 7 left_ankle, 8 right_ankle, 16 left_shoulder, 17 right_shoulder, 18 left_elbow, 19 right_elbow,
# 20 left_wrist, 21 right_wrist); SMPL's 22 and 23 are left_hand and right_hand. GVHMR writes SMPL-X or SMPL
# parameters, and the joints come from the body model's own joint regressor on the Mac. SAM 3D Body writes
# named keypoints: the runner looks each name up in the model's own keypoint list at run time and stops when one
# is missing, so no index is typed here. The SAM 3D Body names below are COCO-style names, NOT CHECKED against the
# release. A mesh joint is not the same point as MediaPipe's landmark (a body model's hip joint sits inside the
# pelvis); check X2 in validate shows what a fixed offset the 2D joints cannot see does to the result.
MAPPING: tuple[tuple[int, str, str, str], ...] = (
    (NOSE, "SMPL-X nose landmark; SMPL has none (15 head is the skull centre)", "nose",
     "SMPL head is a different point: use SMPL-X, or leave the nose to the 2D joints"),
    (L_SH, "16 left_shoulder", "left_shoulder", ""),
    (R_SH, "17 right_shoulder", "right_shoulder", ""),
    (L_EL, "18 left_elbow", "left_elbow", ""),
    (R_EL, "19 right_elbow", "right_elbow", ""),
    (L_WR, "20 left_wrist", "left_wrist", ""),
    (R_WR, "21 right_wrist", "right_wrist", ""),
    (L_INDEX, "SMPL 22 left_hand; SMPL-X left_index1", "the left index finger's base keypoint (name NOT CHECKED)",
     "approximate: MediaPipe's index point is further along the finger"),
    (R_INDEX, "SMPL 23 right_hand; SMPL-X right_index1", "the right index finger's base keypoint (name NOT CHECKED)",
     "approximate: MediaPipe's index point is further along the finger"),
    (L_HIP, "1 left_hip", "left_hip", "a body model's hip joint sits inside the pelvis"),
    (R_HIP, "2 right_hip", "right_hip", "a body model's hip joint sits inside the pelvis"),
    (L_KNEE, "4 left_knee", "left_knee", ""),
    (R_KNEE, "5 right_knee", "right_knee", ""),
    (L_ANKLE, "7 left_ankle", "left_ankle", ""),
    (R_ANKLE, "8 right_ankle", "right_ankle", ""),
)
SAM3D_NAMES: dict[int, str] = {j: sam for j, _, sam, _ in MAPPING}
SMPL_BODY_INDEX: dict[int, int] = {L_SH: 16, R_SH: 17, L_EL: 18, R_EL: 19, L_WR: 20, R_WR: 21, L_HIP: 1, R_HIP: 2,
                                   L_KNEE: 4, R_KNEE: 5, L_ANKLE: 7, R_ANKLE: 8}
MODELS: tuple[str, ...] = ("sam3d_body", "gvhmr")


@dataclass(frozen=True)
class Intrinsics:
    """A pinhole camera in pixels. u = fx x / z + cx, v = fy y / z + cy for a point (x, y, z) in the camera frame."""

    fx: float
    fy: float
    cx: float
    cy: float
    width: int = 1920
    height: int = 1080

    def __post_init__(self) -> None:
        vals = (self.fx, self.fy, self.cx, self.cy)
        if not all(isinstance(v, (int, float)) and np.isfinite(v) for v in vals) or self.fx <= 0 or self.fy <= 0:
            raise BodymeshError(f"intrinsics need finite fx, fy > 0 and finite cx, cy, not {vals}")

    def project(self, X: np.ndarray) -> np.ndarray:
        """(..., 2) pixels of points (..., 3) in the camera frame. NaN for a point at or behind the camera."""
        X = np.asarray(X, float)
        z = X[..., 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            u = self.fx * X[..., 0] / z + self.cx
            v = self.fy * X[..., 1] / z + self.cy
        out = np.stack([u, v], axis=-1)
        out[~(z > 1e-6)] = np.nan
        return out

    def back_project(self, uv: np.ndarray, z: np.ndarray) -> np.ndarray:
        """(..., 3) the camera-frame point at depth z that projects to pixels uv (..., 2)."""
        uv, z = np.asarray(uv, float), np.asarray(z, float)
        return np.stack([(uv[..., 0] - self.cx) / self.fx * z, (uv[..., 1] - self.cy) / self.fy * z, z], axis=-1)

    def as_dict(self) -> dict[str, float]:
        return {"fx": self.fx, "fy": self.fy, "cx": self.cx, "cy": self.cy, "width": self.width,
                "height": self.height}


# The swing file's frame (hip-centred, y up, z away from the phone) is the camera frame turned half a turn about
# the lens axis: x and y change sign (measure/hit_files.py, fusion/io.py Y_UP).
CAM_TO_SWING = np.array([-1.0, -1.0, 1.0])


def to_swing_frame(X: np.ndarray) -> np.ndarray:
    """Camera-frame joints (..., N_JOINTS, 3) -> the swing file's frame: hip-centred, y up, metres."""
    return (X - root(X)[..., None, :]) * CAM_TO_SWING


__all__ = ["ASSUMED", "BONES", "BONE_NAMES", "BodymeshError", "CAM_TO_SWING", "GROUP_NAMES", "Intrinsics", "JOINTS",
           "MAPPING", "MEASURED", "MOCK", "MODELS", "NAMES", "N_JOINTS", "PREDICTED", "REPORT_ONLY",
           "REPORT_ONLY_LINE", "SAM3D_NAMES", "SLOT", "SMPL_BODY_INDEX", "SWAP_GROUPS", "refined_label", "root",
           "swap_permutation", "to_swing_frame"]
