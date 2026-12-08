"""features.py and detector.py: spots, labels, training, calibration and "not found". Owner: aryan.

Everything is MOCK. The full bars B1 to B4 are checked at full size by validate; here the same readings run on
the tests' small training set (core.TEST_SIZES), with the bounds stated in each test, and each can fail.
"""

from __future__ import annotations

import numpy as np
import pytest

from balltrack import detector, features
from balltrack.core import B3_CM, B4_SHARE, BalltrackError
from balltrack.render import VERDICT, render_clip


def _window(n=9, h=48, w=64, ball=True, seed=0):
    rng = np.random.default_rng(seed)
    f = np.full((n, h, w), 170.0) + rng.normal(0, 2.0, (n, h, w))
    truth = []
    for k in range(n):
        cx, cy = 10.0 + 4.3 * k, 20.0 + 0.7 * k
        truth.append((cx, cy))
        if ball:
            yy, xx = np.mgrid[0:h, 0:w]
            f[k] -= 90.0 * np.clip(3.0 + 0.5 - np.hypot(xx - cx, yy - cy), 0, 1)
    return np.clip(f, 0, 255).astype(np.uint8), np.array(truth)


def test_a_dark_moving_disc_gives_a_spot_at_its_centre():
    frames, truth = _window()
    win = features.prepare(frames, 6.0)
    sp = features.find_spots(win)
    for k in range(frames.shape[0]):
        on = sp.k == k
        assert on.any()
        d = np.hypot(*(sp.xy[on] - truth[k]).T)
        assert d.min() < 0.5
    assert sp.X.shape[1] == features.N_FEATURES


def test_a_blank_window_has_no_spots_and_bad_inputs_are_refused():
    frames, _ = _window(ball=False)
    sp = features.find_spots(features.prepare(frames, 6.0))
    assert sp.k.size <= 2  # noise alone rarely clears 3 sds
    with pytest.raises(BalltrackError):
        features.prepare(frames[:2], 6.0)
    with pytest.raises(BalltrackError):
        features.prepare(frames, 0.2)


def test_a_spot_inside_a_big_dark_region_is_far_from_nothing_and_a_ball_beside_it_is_near():
    frames, _ = _window(ball=False)
    f = frames.astype(float)
    f[4, 10:40, 30:60] -= 80  # a player-sized dark block in one frame
    win = features.prepare(np.clip(f, 0, 255).astype(np.uint8), 6.0)
    assert win.big_dist[4][25, 45] == 0.0 and win.big_dist[4][25, 5] > 10
    assert np.all(win.big_dist[0] == 60.0)  # no big region: capped at 10 balls


def test_labels_leave_out_spots_between_2_and_4_px(trained):
    c = trained.train[0]
    _, sp = detector.clip_spots(c)
    y = detector.labels(c, sp)
    for m in range(sp.k.size):
        if y[m] == -1:
            d = np.hypot(*(sp.xy[m] - c.truth[sp.k[m]]))
            assert detector.POS_PX < d <= detector.NEG_PX


def test_training_refuses_a_clip_on_both_sides_and_an_uncalibrated_model(trained):
    with pytest.raises(BalltrackError):
        detector.train(trained.train[:2], trained.train[1:3], 0)
    raw = detector.Model(trees=trained.model.trees)
    with pytest.raises(BalltrackError):
        detector.detect(raw, trained.test[0].frames, trained.test[0].ball_px)


def test_confidence_rises_with_the_tree_score(trained):
    s = np.linspace(0, 1, 101)
    c = trained.model.iso.predict(s)
    assert np.all(np.diff(c) >= -1e-12) and c[0] < 0.5 < c[-1]


def test_small_b1_b2_and_b4(trained):
    """B1, B2 and B4's readings on the tests' 10 held-out clips. Bounds at this size: B1 at least 80% (the full
    bar, 90%, is validate's), B2 below 6% (full bar 2%), B4 the full bar, at least 85%. Without the player and racket
    in the crop, B1 must meet the full bar here too."""
    s = trained.scored
    assert s.visible > 100 and s.absent > 50
    assert s.b1_ok / s.visible >= 0.80
    assert s.b2_false / s.absent < 0.06
    assert s.hi > 50 and s.hi_right / s.hi >= B4_SHARE
    ok, vis = s.by_player["without"][:2]
    assert vis > 30 and ok / vis >= 0.90


def test_small_b3_through_the_turn_fit(trained):
    """B3's reading on the tests' held-out clips whose turn is in view, with the full bar (at most 5 cm)."""
    s = trained.scored
    assert s.in_view >= 3
    assert float(np.median(s.ours_cm)) <= B3_CM


def test_a_window_with_no_ball_mostly_says_not_found(trained):
    c = render_clip(VERDICT, 12345, ball=False)
    fr = detector.detect(trained.model, c.frames, c.ball_px)
    assert fr.found.mean() < 0.15
    assert np.all(fr.conf[~fr.found] < 0.5)


def test_click_rows_label_the_clicked_frame_only(trained):
    c = next(cl for cl in trained.test if cl.has_ball and (cl.state == 2).any())
    k = int(np.nonzero(c.state == 2)[0][0])
    _, sp = detector.clip_spots(c)
    X, y = detector.click_rows(sp, k, c.truth[k])
    on = sp.k == k
    d = np.hypot(*(sp.xy[on] - c.truth[k]).T)
    assert X.shape[0] == y.size == int(((d <= detector.POS_PX) | (d > detector.NEG_PX)).sum()) < int(sp.k.size)
    assert int(y.sum()) == int((d <= detector.POS_PX).sum()) >= 1  # only frame k's spots, labelled by distance


def test_the_trees_fit_and_score_on_one_thread():
    from threadpoolctl import threadpool_info

    with detector.one_thread():
        pools = threadpool_info()
    assert pools and all(p["num_threads"] == 1 for p in pools)
    assert any(p["user_api"] == "openmp" for p in pools)
