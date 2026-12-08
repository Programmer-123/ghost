"""Tests for the joint layout, the mapping table and the camera. Owner: aryan."""

from __future__ import annotations

import numpy as np
import pytest

from bodymesh.core import (BONES, GROUP_NAMES, JOINTS, MAPPING, N_JOINTS, SLOT, BodymeshError, Intrinsics,
                           refined_label, swap_permutation, to_swing_frame)
from physics.skeleton import BONES as REPO_BONES
from physics.skeleton import L_EL, L_SH, NOSE, R_EL, R_SH


def test_mapping_table_covers_every_refined_joint_once():
    assert [row[0] for row in MAPPING] == list(JOINTS)
    assert len(set(JOINTS)) == N_JOINTS


def test_bones_join_refined_joints_and_arm_bones_match_the_repo():
    for a, b in BONES:
        assert a in SLOT and b in SLOT
    arms = {(L_SH, L_EL), (R_SH, R_EL)}
    assert arms <= set(REPO_BONES) and arms <= set(BONES)


def test_swap_permutation_is_its_own_inverse_and_leaves_the_nose():
    for groups in (["arms"], ["legs"], list(GROUP_NAMES)):
        p = swap_permutation(groups)
        assert (p[p] == np.arange(N_JOINTS)).all()
        assert p[SLOT[NOSE]] == SLOT[NOSE]
    assert swap_permutation(["arms"])[SLOT[L_SH]] == SLOT[R_SH]
    with pytest.raises(BodymeshError):
        swap_permutation(["head"])


def test_projection_and_back_projection_agree():
    K = Intrinsics(fx=1400.0, fy=1390.0, cx=960.0, cy=540.0)
    X = np.array([[0.3, -0.2, 4.0], [-1.0, 0.5, 6.0]])
    uv = K.project(X)
    # independent: the pinhole formula written out
    assert np.allclose(uv[0], [960 + 1400 * 0.3 / 4.0, 540 + 1390 * -0.2 / 4.0])
    assert np.allclose(K.back_project(uv, X[:, 2]), X)
    assert np.isnan(K.project(np.array([0.0, 0.0, -1.0]))).all()
    with pytest.raises(BodymeshError):
        Intrinsics(fx=0.0, fy=1.0, cx=0.0, cy=0.0)


def test_swing_frame_is_hip_centred_and_y_up():
    X = np.zeros((1, N_JOINTS, 3))
    X[0, :, 2] = 5.0
    X[0, SLOT[NOSE], 1] = -0.7  # above the hips in the camera frame (y down)
    S = to_swing_frame(X)
    assert S[0, SLOT[NOSE], 1] == pytest.approx(0.7)


def test_labels():
    assert refined_label("MEASURED") == "PREDICTED"
    assert refined_label("MOCK") == "MOCK"
