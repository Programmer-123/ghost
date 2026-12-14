"""Helpers for the bodymesh tests: fake session folders and files made from MOCK clips. Owner: aryan.

Every file written here goes under pytest's tmp_path and is MOCK.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from bodymesh.contract import MeshOutput, to_json
from bodymesh.core import JOINTS, MOCK, to_swing_frame
from bodymesh.sim import SimClip


def swing_dict(s: SimClip) -> dict:
    """A swing file (measure/hit_files.py's shape) from a MOCK clip: MediaPipe-style joints and the 2D pixels."""
    T = len(s.clip.times)
    frames = []
    for i in range(T):
        joints = np.zeros((33, 3))
        joints[list(JOINTS)] = np.nan_to_num(s.mp[i], nan=0.0)
        px = [None] * 33
        for k, j in enumerate(JOINTS):
            if np.isfinite(s.clip.uv[i, k]).all():
                px[j] = [float(s.clip.uv[i, k, 0]), float(s.clip.uv[i, k, 1])]
        frames.append({"t": float(s.clip.times[i]), "joints": joints.tolist(), "px": px, "clipFrame": i})
    return {"fps": 240, "contactFrame": int(s.contact), "frames": frames,
            "metadata": {"hand": "R", "mock": True, "full_rate_frames": [0, T - 1]}}


def contract_dict(s: SimClip, session: str, hit_id: str) -> dict:
    mf = s.clip.mesh_frames
    out = MeshOutput(session=session, hit_id=hit_id, model="sam3d_body", model_version="mock", label=MOCK,
                     intrinsics=s.clip.intrinsics, times=s.clip.times[mf], clip_frames=mf, joints=s.clip.mesh,
                     confidence=np.ones((len(mf), len(JOINTS))))
    return to_json(out)


def fake_session(tmp: Path, s: SimClip, name: str = "2026-12-05-data1", hit_id: str = "h001",
                 with_output: bool = True) -> tuple[Path, Path]:
    """(sessions dir, outputs dir) holding one hit's swing file and, optionally, its model output."""
    sessions, outputs = tmp / "sessions", tmp / "outputs"
    (sessions / name / "swings").mkdir(parents=True)
    (sessions / name / "swings" / f"{hit_id}.json").write_text(json.dumps(swing_dict(s)))
    if with_output:
        (outputs / name).mkdir(parents=True)
        (outputs / name / f"{hit_id}.json").write_text(json.dumps(contract_dict(s, name, hit_id)))
    return sessions, outputs


def truth_swing(s: SimClip) -> np.ndarray:
    return to_swing_frame(s.truth)
