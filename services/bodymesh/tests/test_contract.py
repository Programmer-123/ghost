"""Tests for the model-output contract and the two conversions. Owner: aryan."""

from __future__ import annotations

import copy

import numpy as np
import pytest

from bodymesh.contract import from_json, from_named_keypoints, from_smpl_joints, to_json
from bodymesh.core import JOINTS, SAM3D_NAMES, SLOT, BodymeshError
from bodymesh.tests.helpers import contract_dict
from physics.skeleton import L_INDEX, L_WR, NOSE


def test_round_trip(clips):
    d = contract_dict(clips[0], "2026-12-05-data1", "h001")
    out = from_json(d)
    assert np.allclose(out.joints, clips[0].clip.mesh, atol=1e-5)
    assert to_json(out)["report_only"] is True


@pytest.mark.parametrize("damage", ["null_joint", "label", "layout", "times", "nan", "report_only", "behind"])
def test_damaged_files_are_refused(clips, damage):
    d = copy.deepcopy(contract_dict(clips[0], "2026-12-05-data1", "h001"))
    if damage == "null_joint":
        d["frames"][1]["joints"][3] = None
    elif damage == "label":
        d["label"] = "MEASURED"
    elif damage == "layout":
        d["joint_layout"] = d["joint_layout"][::-1]
    elif damage == "times":
        d["frames"][1]["t"] = d["frames"][0]["t"]
    elif damage == "nan":
        d["frames"][0]["joints"][0][0] = float("nan")
    elif damage == "report_only":
        d.pop("report_only")
    elif damage == "behind":
        d["frames"][0]["joints"][0][2] = -1.0
    with pytest.raises(BodymeshError):
        from_json(d)


def test_named_keypoints_pick_by_name_and_refuse_a_missing_name():
    names = ["junk"] + [SAM3D_NAMES[j] for j in JOINTS][::-1]
    kp = np.random.default_rng(0).normal(size=(2, len(names), 3))
    joints, conf = from_named_keypoints(names, kp)
    k = names.index(SAM3D_NAMES[L_WR])
    assert np.allclose(joints[:, SLOT[L_WR]], kp[:, k])
    assert conf.shape == (2, len(JOINTS))
    with pytest.raises(BodymeshError, match="lacks"):
        from_named_keypoints(names[:-1], kp[:, :-1])


def test_smpl_joints_need_a_nose_and_use_the_shared_body_order():
    J = np.arange(2 * 24 * 3, dtype=float).reshape(2, 24, 3)
    with pytest.raises(BodymeshError, match="nose"):
        from_smpl_joints(J)
    out = from_smpl_joints(J, {"nose": np.ones((2, 3))})
    assert np.allclose(out[:, SLOT[L_WR]], J[:, 20])  # SMPL's left_wrist is joint 20
    assert np.allclose(out[:, SLOT[L_INDEX]], J[:, 22])  # SMPL's left_hand stands in for the index
    assert np.allclose(out[:, SLOT[NOSE]], 1.0)
    with pytest.raises(BodymeshError, match="left_index1"):
        from_smpl_joints(J[:, :22], {"nose": np.ones((2, 3))})
