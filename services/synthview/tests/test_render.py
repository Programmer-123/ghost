"""The renderer: determinism, truth, and that what is drawn sits where the truth says. Owner: aryan."""

from __future__ import annotations

import cv2
import numpy as np

from synthview.render import background, light_map, render_clip
from synthview.scene import WRIST_SLOT, make_scene
from synthview.settings import HELD_OUT, TRAIN, dev_seeds
from synthview.tests.conftest import QUIET, SMALL


def test_same_seed_same_frames_and_truth():
    s = dev_seeds(1, offset=700)[0]
    a, b = render_clip(s, TRAIN, SMALL), render_clip(s, TRAIN, SMALL)
    assert np.array_equal(a.frames, b.frames)
    assert np.array_equal(a.truth.joints2d, b.truth.joints2d)
    c = render_clip(s + 1, TRAIN, SMALL)
    assert not np.array_equal(a.frames, c.frames)


def test_truth_is_consistent(small_clips):
    for clip in small_clips:
        tr = clip.truth
        assert SMALL.contact_lo <= tr.contact_frame < SMALL.contact_hi
        assert int(np.argmin(np.abs(tr.frame_times))) == tr.contact_frame
        assert np.allclose(tr.wrist2d, tr.joints2d[tr.contact_frame, WRIST_SLOT])
        assert tr.joints3d.shape == (SMALL.n_frames, 12, 3) and tr.label == "MOCK"
        assert clip.frames.shape == (SMALL.n_frames, SMALL.height, SMALL.width, 3)
        ref, _ = cv2.projectPoints(tr.joints3d.reshape(-1, 3), clip.scene.camera.rvec(),
                                   clip.scene.camera.t.astype(np.float64), clip.scene.camera.K,
                                   clip.scene.camera.dist)
        assert np.max(np.abs(ref.reshape(-1, 2) - tr.joints2d.reshape(-1, 2))) < 0.5  # V1, fast version


def test_the_body_is_drawn_where_the_truth_says():
    seed = dev_seeds(1, offset=710)[0]
    scene = make_scene(seed, QUIET)
    clip = render_clip(seed, QUIET, scene=scene)
    empty = np.clip(background(scene).astype(np.float32) * light_map(scene) + 0.5, 0, 255).astype(np.uint8)
    hits = 0
    for k in range(0, 32, 4):
        u, v = np.round(clip.truth.joints2d[k, WRIST_SLOT]).astype(int)
        if 2 <= u < 638 and 2 <= v < 358:
            diff = np.abs(clip.frames[k, v - 1:v + 2, u - 1:u + 2].astype(int) - empty[v - 1:v + 2, u - 1:u + 2])
            hits += int(diff.max() > 8)
    assert hits >= 6  # the wrist (or what covers it) is drawn at its projected place
    assert np.abs(clip.frames[0, :3, :3].astype(int) - empty[:3, :3]).max() <= 3  # a corner far from the body


def test_held_out_look_never_overlaps_training():
    for name in ("floor_hue", "light_gain", "light_warmth", "cam_height_m"):
        a, b = getattr(TRAIN, name), getattr(HELD_OUT, name)
        assert a[1] < b[0] or b[1] < a[0]
    look = make_scene(dev_seeds(1, offset=720)[0], HELD_OUT).look
    assert 1.9 <= look["cam_height_m"] <= 2.1


def test_every_render_setting_and_colour_draw_is_printed_with_a_source():
    from dataclasses import fields

    from synthview.settings import COLOURS, RenderSettings, describe

    text = "\n".join(describe())
    for f in fields(RenderSettings()):
        assert f"{f.name} = " in text
    for f in fields(COLOURS):
        assert f"colour {f.name}: " in text
    assert all(line.rstrip().endswith(")") for line in describe())  # every line ends with its source
