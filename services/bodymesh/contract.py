"""The model-output contract: one JSON per hit, written by the Mac runner, read by validate --real. Owner: aryan.

    MeshOutput                 one hit's mesh joints on the frames where the model ran
    to_json(out) / from_json(d, source)   the file's form, checked field by field
    from_named_keypoints(...)  SAM 3D Body style output (named keypoints) -> the repo's layout
    from_smpl_joints(...)      GVHMR style output (SMPL / SMPL-X joints from the body model) -> the repo's layout

The file (data/processed/frontier/bodymesh/outputs/<session>/<hit_id>.json, git-ignored):

    {"contract": 1, "report_only": true, "label": "PREDICTED" (a real clip) or "MOCK",
     "session": ..., "hit_id": ..., "model": "sam3d_body" or "gvhmr", "model_version": "...",
     "joint_layout": [0, 11, 12, ...] (core.JOINTS, MediaPipe numbers),
     "intrinsics": {"fx", "fy", "cx", "cy", "width", "height"} (pixels, the camera given to the model),
     "intrinsics_source": "given" (the swing file's), "ASSUMED" (the runner's guess) or "model" (its own estimate),
     "frames": [{"t": s on the swing file's clock, "clip_frame": n, "joints": 15 x [x, y, z] metres in the camera
                 frame (x right, y down, z along the lens), "confidence": 15 numbers in [0, 1], read and checked
                 but not used by the smoother}, ...],
     "root_world": optional [{"t": s, "p": [x, y, z]}, ...] (GVHMR's world-frame path; not used by the smoother)}

Every joint must be three finite numbers: a mesh model gives the whole body, so a null joint is a damaged file.
How each model's output is converted, without importing either: SAM 3D Body gives named 3D keypoints per frame
in the camera frame plus the camera it assumed, so from_named_keypoints picks core.SAM3D_NAMES by name. GVHMR
gives SMPL-X (or SMPL) parameters in the camera frame and the world frame; the body model's joint regressor
(on the Mac, with the body model files aryan has accepted the terms of) turns them into joints, and
from_smpl_joints picks core.SMPL_BODY_INDEX plus the nose and index points. Both are NOT CHECKED against the
released code: the runner checks the names at run time and stops when one is missing.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

from bodymesh.core import (JOINTS, MOCK, MODELS, N_JOINTS, PREDICTED, REPORT_ONLY, SAM3D_NAMES, SLOT,
                           SMPL_BODY_INDEX, BodymeshError, Intrinsics)
from physics.skeleton import L_INDEX, NOSE, R_INDEX

CONTRACT = 1
INTRINSICS_SOURCES = ("given", "ASSUMED", "model")


@dataclass(frozen=True)
class MeshOutput:
    """One hit's mesh model output in the repo's layout."""

    session: str
    hit_id: str
    model: str
    model_version: str
    label: str  # PREDICTED for a real clip, MOCK for a simulated one
    intrinsics: Intrinsics
    times: np.ndarray  # (M,) s, on the swing file's clock
    clip_frames: np.ndarray  # (M,) frame numbers in the phone clip
    joints: np.ndarray  # (M, N_JOINTS, 3) camera frame, metres
    confidence: np.ndarray  # (M, N_JOINTS), checked but not used by the smoother
    root_world: np.ndarray | None = None  # (n, 4): t, x, y, z
    intrinsics_source: str = "ASSUMED"  # "given", "ASSUMED" or "model": where the intrinsics came from


def _num(v: Any, what: str) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise BodymeshError(f"{what} must be a finite number, not {v!r}")
    return float(v)


def to_json(out: MeshOutput) -> dict[str, Any]:
    frames = [{"t": float(t), "clip_frame": int(f), "joints": np.round(j, 5).tolist(),
               "confidence": np.round(c, 4).tolist()}
              for t, f, j, c in zip(out.times, out.clip_frames, out.joints, out.confidence)]
    d: dict[str, Any] = {"contract": CONTRACT, "report_only": REPORT_ONLY, "label": out.label, "session": out.session,
                         "hit_id": out.hit_id, "model": out.model, "model_version": out.model_version,
                         "joint_layout": list(JOINTS), "intrinsics": out.intrinsics.as_dict(),
                         "intrinsics_source": out.intrinsics_source, "frames": frames}
    if out.root_world is not None:
        d["root_world"] = [{"t": float(r[0]), "p": [float(x) for x in r[1:4]]} for r in out.root_world]
    return d


def from_json(d: Any, source: str = "model output") -> MeshOutput:
    """A contract file's dict, checked. Raises BodymeshError saying what is wrong."""
    if not isinstance(d, Mapping):
        raise BodymeshError(f"{source}: the file must hold a JSON object")
    if d.get("contract") != CONTRACT:
        raise BodymeshError(f"{source}: contract must be {CONTRACT}, not {d.get('contract')!r}")
    if d.get("report_only") is not True:
        raise BodymeshError(f'{source}: every bodymesh file says "report_only": true; this one does not')
    if d.get("label") not in (PREDICTED, MOCK):
        raise BodymeshError(f"{source}: label must be PREDICTED or MOCK, not {d.get('label')!r}")
    if d.get("model") not in MODELS:
        raise BodymeshError(f"{source}: model must be one of {', '.join(MODELS)}, not {d.get('model')!r}")
    if list(d.get("joint_layout") or []) != list(JOINTS):
        raise BodymeshError(f"{source}: joint_layout must be {list(JOINTS)} (bodymesh.core.JOINTS)")
    for key in ("session", "hit_id"):
        if not isinstance(d.get(key), str) or not d[key].strip():
            raise BodymeshError(f"{source}: {key} must be a non-empty string")
    k = d.get("intrinsics")
    if not isinstance(k, Mapping):
        raise BodymeshError(f"{source}: intrinsics must be an object with fx, fy, cx, cy")
    K = Intrinsics(*(_num(k.get(n), f"{source}: intrinsics.{n}") for n in ("fx", "fy", "cx", "cy")),
                   width=int(_num(k.get("width", 1920), f"{source}: intrinsics.width")),
                   height=int(_num(k.get("height", 1080), f"{source}: intrinsics.height")))
    frames = d.get("frames")
    if not isinstance(frames, list) or len(frames) < 2:
        raise BodymeshError(f"{source}: frames must be a list of at least 2 processed frames")
    times, cf, J, C = [], [], [], []
    for i, f in enumerate(frames):
        where = f"{source}: frame {i}"
        if not isinstance(f, Mapping):
            raise BodymeshError(f"{where} must be an object")
        times.append(_num(f.get("t"), f"{where} t"))
        cf.append(int(_num(f.get("clip_frame"), f"{where} clip_frame")))
        joints = f.get("joints")
        if not isinstance(joints, list) or len(joints) != N_JOINTS:
            raise BodymeshError(f"{where}: joints must be {N_JOINTS} entries of [x, y, z]")
        row = []
        for j, p in enumerate(joints):
            if not isinstance(p, list) or len(p) != 3:
                raise BodymeshError(f"{where}: joint {j} must be [x, y, z], not {p!r} (a null joint is a damaged file)")
            row.append([_num(v, f"{where} joint {j}") for v in p])
        J.append(row)
        conf = f.get("confidence")
        if not isinstance(conf, list) or len(conf) != N_JOINTS:
            raise BodymeshError(f"{where}: confidence must be {N_JOINTS} numbers")
        c = [_num(v, f"{where} confidence") for v in conf]
        if not all(0.0 <= v <= 1.0 for v in c):
            raise BodymeshError(f"{where}: confidence must lie in [0, 1]")
        C.append(c)
    t = np.array(times)
    if np.any(np.diff(t) <= 0):
        raise BodymeshError(f"{source}: frame times must increase")
    joints_a = np.array(J)
    if np.any(joints_a[..., 2] <= 0):
        raise BodymeshError(f"{source}: every joint must be in front of the camera (z > 0 in the camera frame)")
    root = None
    if d.get("root_world") is not None:
        rw = d["root_world"]
        if not isinstance(rw, list):
            raise BodymeshError(f"{source}: root_world must be a list of {{t, p}}")
        try:
            root = np.array([[_num(r["t"], "root_world t")] + [_num(v, "root_world p") for v in r["p"]] for r in rw])
        except (KeyError, TypeError, ValueError) as err:  # ValueError: entries of different lengths
            raise BodymeshError(f"{source}: root_world entries need t and p [x, y, z] ({err})") from err
        if root.ndim != 2 or root.shape[1] != 4:
            raise BodymeshError(f"{source}: root_world entries need t and p [x, y, z]")
    source_k = d.get("intrinsics_source", "ASSUMED")  # files from before the field: the runner always assumed
    if source_k not in INTRINSICS_SOURCES:
        raise BodymeshError(f"{source}: intrinsics_source must be one of {', '.join(INTRINSICS_SOURCES)}")
    return MeshOutput(session=d["session"], hit_id=d["hit_id"], model=d["model"],
                      model_version=str(d.get("model_version", "")), label=d["label"], intrinsics=K, times=t,
                      clip_frames=np.array(cf), joints=joints_a, confidence=np.array(C), root_world=root,
                      intrinsics_source=source_k)


# ---- converting each model's output (pure numpy; the runner calls these on the Mac) ---------------------------------

def from_named_keypoints(names: list[str], keypoints: np.ndarray, scores: np.ndarray | None = None
                         ) -> tuple[np.ndarray, np.ndarray]:
    """(F, N_JOINTS, 3) and (F, N_JOINTS) confidence from a model's named keypoints (F, K, 3) in the camera frame.
    names: the model's own keypoint list, in its order. Raises BodymeshError naming any keypoint it lacks."""
    kp = np.asarray(keypoints, float)
    if kp.ndim != 3 or kp.shape[1] != len(names) or kp.shape[2] != 3:
        raise BodymeshError(f"keypoints must be (frames, {len(names)}, 3), not {kp.shape}")
    index = {n: i for i, n in enumerate(names)}
    missing = [SAM3D_NAMES[j] for j in JOINTS if SAM3D_NAMES[j] not in index]
    if missing:
        raise BodymeshError(f"the model's keypoint list lacks {missing}: fix core.MAPPING from its own names")
    pick = [index[SAM3D_NAMES[j]] for j in JOINTS]
    sc = np.ones(kp.shape[:2]) if scores is None else np.asarray(scores, float)
    return kp[:, pick], np.clip(sc[:, pick], 0.0, 1.0)


def from_smpl_joints(joints: np.ndarray, extras: Mapping[str, np.ndarray] | None = None) -> np.ndarray:
    """(F, N_JOINTS, 3) from body-model joints (F, >= 22, 3) in the camera frame. The body joints come from
    core.SMPL_BODY_INDEX (the first 22 joints of SMPL and SMPL-X share their order). The nose and the index points
    need extras {"nose", "left_index1", "right_index1"} (SMPL-X's own points), or SMPL's joints 22 and 23
    (left_hand, right_hand) stand in for the index points when joints has exactly 24 (SMPL's count; in SMPL-X's
    longer list those places hold other joints, so SMPL-X needs the extras)."""
    J = np.asarray(joints, float)
    if J.ndim != 3 or J.shape[1] < 22 or J.shape[2] != 3:
        raise BodymeshError(f"body-model joints must be (frames, >= 22, 3), not {J.shape}")
    ex = dict(extras or {})
    out = np.full((len(J), N_JOINTS, 3), np.nan)
    for j, i in SMPL_BODY_INDEX.items():
        out[:, SLOT[j]] = J[:, i]
    if "nose" not in ex:
        raise BodymeshError("no nose point: SMPL has none (its head joint is the skull centre); give SMPL-X's nose")
    out[:, SLOT[NOSE]] = np.asarray(ex["nose"], float)
    for j, key, smpl in ((L_INDEX, "left_index1", 22), (R_INDEX, "right_index1", 23)):
        if key in ex:
            out[:, SLOT[j]] = np.asarray(ex[key], float)
        elif J.shape[1] == 24:
            out[:, SLOT[j]] = J[:, smpl]
        else:
            raise BodymeshError(f"no {key} point: give SMPL-X's {key}, or exactly SMPL's 24 joints")
    if not np.isfinite(out).all():
        raise BodymeshError("the converted joints hold a missing value")
    return out


__all__ = ["CONTRACT", "MeshOutput", "from_json", "from_named_keypoints", "from_smpl_joints", "to_json"]
