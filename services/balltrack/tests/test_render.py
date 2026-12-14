"""render.py: the MOCK renderer is seeded, in memory, and its truth is consistent. Owner: aryan."""

from __future__ import annotations

import numpy as np
import pytest

from balltrack import render
from balltrack.core import BALL_R_M, DEV_BASE, TEST_BASE, VALIDATE_BASE, clip_seed
from balltrack.render import ABSENT, MISMATCH, VERDICT, VISIBLE, render_clip


def test_the_same_seed_gives_the_same_clip_and_another_seed_another():
    a = render_clip(VERDICT, clip_seed(TEST_BASE, 0, "test", 3))
    b = render_clip(VERDICT, clip_seed(TEST_BASE, 0, "test", 3))
    c = render_clip(VERDICT, clip_seed(TEST_BASE, 0, "test", 4))
    assert np.array_equal(a.frames, b.frames) and a.frames.dtype == np.uint8
    assert not np.array_equal(a.frames, c.frames)
    assert a.frames.shape == (2 * render.WINDOW + 1, render.CROP_H, render.CROP_W)


def test_seed_bases_and_roles_never_collide():
    seen = set()
    for base in (DEV_BASE, TEST_BASE, VALIDATE_BASE):
        for k in (0, 1):
            for role in ("train", "calibrate", "test", "mismatch"):
                for i in range(3):
                    seen.add(tuple(clip_seed(base, k, role, i).generate_state(4)))
    assert len(seen) == 3 * 2 * 4 * 3


def test_the_truth_is_the_camera_s_projection_and_the_impact_maps_back_to_the_wall():
    c = render_clip(VERDICT, clip_seed(TEST_BASE, 0, "test", 1), ball=True)
    back = c.camera.to_plane(c.impact_px, z=BALL_R_M)[0]
    assert np.allclose(back, c.impact_m, atol=1e-9)
    assert 0 <= c.impact_px[0] < render.CROP_W and 0 <= c.impact_px[1] < render.CROP_H
    assert 0.4 < c.cm_per_px < 1.0 and 4.0 < c.ball_px < 9.0  # a 1080p phone about 9 m from the wall (ASSUMED)
    k = int(np.argmin(np.abs(c.times)))
    assert np.hypot(*(c.truth[k] - c.impact_px)) < 6.0  # the frame nearest the impact shows the ball near it


def test_a_visible_ball_is_darker_than_the_wall_at_its_centre():
    c = render_clip(VERDICT, clip_seed(TEST_BASE, 0, "test", 1), ball=True)
    ks = np.nonzero(c.state == VISIBLE)[0]
    assert ks.size > 0
    k = int(ks[0])
    x, y = np.round(c.truth[k]).astype(int)
    others = np.median(c.frames[:, y, x])
    assert float(c.frames[k, y, x]) < float(others) - 15


def test_a_clip_without_a_ball_has_only_ball_free_frames():
    c = render_clip(VERDICT, clip_seed(TEST_BASE, 0, "test", 2), ball=False)
    assert not c.has_ball and np.all(c.state == ABSENT) and np.all(np.isnan(c.truth))


def test_the_mismatch_world_is_lighter_blurrier_and_noisier():
    assert MISMATCH.ball_contrast[1] < VERDICT.ball_contrast[0]
    assert MISMATCH.exposure_frames[0] > VERDICT.exposure_frames[1]
    assert MISMATCH.noise_sd[1] > VERDICT.noise_sd[1]


def test_rendering_reads_and_writes_no_file(monkeypatch):
    import builtins

    import cv2

    def refuse(*a, **k):
        raise AssertionError("the renderer must not touch a file")

    monkeypatch.setattr(builtins, "open", refuse)
    for name in ("imwrite", "imread", "VideoWriter", "VideoCapture"):
        monkeypatch.setattr(cv2, name, refuse)
    c = render_clip(VERDICT, clip_seed(TEST_BASE, 0, "test", 5))
    assert c.frames.size > 0


def test_render_set_refuses_no_seeds():
    with pytest.raises(ValueError):
        render.render_set(VERDICT, [])
