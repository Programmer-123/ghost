"""compare.py: wall_point.py's own detector and turn fit on MOCK frames. Owner: aryan."""

from __future__ import annotations

import math

import numpy as np

from balltrack import compare, detector
from balltrack.core import TEST_BASE, clip_seed
from balltrack.render import VERDICT, World, render_clip

CLEAN = World("clean-test", no_ball_share=0.0, player_share=0.0, spots_mean=0.0, marks_mean=0.0, flicker=(0.0, 0.0),
              noise_sd=(2.0, 2.0))


def test_wall_point_s_detector_and_turn_fit_find_a_clean_impact_within_a_centimetre():
    c = render_clip(CLEAN, clip_seed(TEST_BASE, 0, "test", 20))
    assert compare.turn_in_view(c)
    wp = compare.wall_point_frames(c)
    assert wp.any.mean() > 0.5
    hit = compare.impact(c, wp.cands)
    assert hit.ok, hit.why
    assert hit.error_cm < 1.0


def test_the_learned_finds_go_through_the_same_turn_fit(trained):
    c = render_clip(CLEAN, clip_seed(TEST_BASE, 0, "test", 21))
    fr = detector.detect(trained.model, c.frames, c.ball_px)
    cands = compare.learned_cands(c, fr)
    assert sum(len(x) for x in cands) == int(fr.found.sum())
    hit = compare.impact(c, cands)
    assert hit.ok, hit.why
    assert hit.error_cm < 1.0


def test_no_ball_means_no_turn_and_a_failure_counts_as_infinite():
    c = render_clip(VERDICT, clip_seed(TEST_BASE, 0, "test", 22), ball=False)
    assert not compare.turn_in_view(c)
    hit = compare.impact(c, [[] for _ in range(c.frames.shape[0])])
    assert not hit.ok and math.isinf(hit.error_cm)
    assert compare.median_with_failures([1.0, math.inf, math.inf]) == math.inf
    assert compare.median_with_failures([1.0, 2.0, math.inf]) == 2.0
    assert math.isinf(compare.median_with_failures([]))
    assert np.isfinite(compare.median_with_failures([0.5]))
