"""Small, fast versions of the pass bars M1 to M4 on three development clips (validate runs the full ones).
Owner: aryan. Every number is MOCK."""

from __future__ import annotations

import numpy as np
import pytest

from bodymesh.compare import angle_table, bone_spread, joint_errors
from bodymesh.core import to_swing_frame


def test_m1_refined_beats_the_raw_mesh_on_its_own_frames(clips, refined):
    ref = np.concatenate([joint_errors(r.X[s.clip.mesh_frames], s.truth[s.clip.mesh_frames]).ravel()
                          for s, r in zip(clips, refined)])
    raw = np.concatenate([joint_errors(s.clip.mesh, s.truth[s.clip.mesh_frames]).ravel() for s in clips])
    assert np.median(ref) <= 0.8 * np.median(raw)


def test_m1_mediapipe_style_error_is_computed_in_the_same_frame(clips):
    for s in clips:
        e = np.linalg.norm(s.mp - to_swing_frame(s.truth), axis=2)
        assert 0.005 < np.nanmedian(e) < 0.06  # it is noisy, and not off by a frame change


@pytest.mark.xfail(strict=True, reason="M1b is a registered FAIL in validate; this fast version fails as well")
def test_m1b_refined_beats_the_mediapipe_style_joints(clips, refined):
    # added after the review: the registered FAIL, kept visible as a strict xfail (it must keep failing to pass)
    ref = np.concatenate([joint_errors(r.X, s.truth).ravel() for s, r in zip(clips, refined)])
    mp = np.concatenate([np.linalg.norm(s.mp - to_swing_frame(s.truth), axis=2).ravel() for s in clips])
    assert np.nanmedian(ref) <= 0.8 * np.nanmedian(mp)


def test_m2_bones(clips, refined):
    # a fast version on three clips only: in validate M2 fails on 60 clips (the 12-step solve stops early)
    assert max(np.nanmax(bone_spread(r.X)) for r in refined) <= 0.01


def test_m4_elbow_at_contact_is_close(clips, refined):
    err = [abs(angle_table(r.X)["right elbow"][s.contact] - angle_table(s.truth)["right elbow"][s.contact])
           for s, r in zip(clips, refined)]
    assert np.median(err) <= 10.0  # a loose, fast version; validate holds the 5 degree bar on 60 clips


def test_x3_world_swaps_only_the_2d_joints():
    # added after the review: the 2D swap world changes the 2D joints and nothing else of a clip
    from bodymesh.sim import SWAPPED_2D, WORLD, make_clip

    a, b = make_clip(50_300, WORLD), make_clip(50_300, SWAPPED_2D)
    assert np.array_equal(a.clip.mesh, b.clip.mesh) and np.array_equal(a.mp, b.mp, equal_nan=True)
    differs = ~np.all(np.isclose(a.clip.uv, b.clip.uv, equal_nan=True), axis=(1, 2))
    assert 0 < differs.sum() < len(differs)
