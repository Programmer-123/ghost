"""Tests for feasible.signals: the repo's hinge angles, the filter and the window. Owner: aryan."""

from __future__ import annotations

import numpy as np
import pytest

from feasible import sim
from feasible.core import FILTER_MS, FeasibleError
from feasible.signals import fill_gaps, hand_sign, joint_angles, smooth, swing_signals, window, window_frames


def test_measured_angles_equal_the_planted_motions():
    rng = np.random.default_rng(3)
    player = sim.draw_player(rng)
    motions = sim.draw_swing(player, rng)
    P, contact = sim.swing_array(motions, player.body)
    t, _ = sim.times()
    want = {k: m.at(t) for k, m in motions.items()}  # computed from the motions, not from the skeleton
    got = joint_angles(P, "R", contact)
    for joint, a in got.items():
        expect = want[joint] - want[joint][contact] if joint == "shoulder_turn" else want[joint]
        assert np.max(np.abs(a - expect)) < 1e-9, joint


def test_the_filter_gives_the_analytic_rates_of_a_smooth_curve():
    fps = 240.0
    t = np.arange(240) / fps
    x = 30.0 * np.sin(2 * np.pi * 2.0 * t)
    a, v, acc = smooth(x, fps)
    w = 2 * np.pi * 2.0
    mid = slice(20, -20)
    assert np.max(np.abs(a - x)[mid]) < 0.05
    assert np.max(np.abs(v - 30 * w * np.cos(w * t))[mid]) < 0.01 * 30 * w
    assert np.max(np.abs(acc + 30 * w * w * np.sin(w * t))[mid]) < 0.02 * 30 * w * w


def test_the_filter_window_is_odd_and_covers_its_length():
    for fps in (30.0, 120.0, 240.0):
        w = window_frames(fps)
        assert w % 2 == 1 and w >= 5 and (w / fps) * 1000 >= FILTER_MS


def test_short_gaps_are_filled_and_long_ones_drop_the_joint():
    x = np.arange(20, dtype=float)
    y = x.copy()
    y[5:8] = np.nan
    assert np.allclose(fill_gaps(y), x)
    y[5:10] = np.nan
    assert fill_gaps(y) is None
    z = x.copy()
    z[0] = np.nan
    assert fill_gaps(z) is None


def test_the_window_runs_150_ms_before_to_100_ms_after_contact():
    s = window(400, 240.0, 200)
    assert (s.start, s.stop) == (200 - 36, 200 + 24 + 1)
    s = window(10, 240.0, 2)
    assert (s.start, s.stop) == (0, 10)


def test_bad_hand_fps_and_contact_are_refused():
    with pytest.raises(FeasibleError):
        hand_sign("X")
    P, contact = sim.swing_array(sim.draw_swing(sim.draw_player(np.random.default_rng(0)), np.random.default_rng(1)),
                                 sim.BODY)
    with pytest.raises(FeasibleError):
        swing_signals(P, 0.0, contact, "R")
    with pytest.raises(FeasibleError):
        swing_signals(P, 240.0, len(P), "R")


def test_a_lost_hitting_wrist_drops_its_joints_but_not_the_legs():
    rng = np.random.default_rng(4)
    player = sim.draw_player(rng)
    P, contact = sim.swing_array(sim.draw_swing(player, rng), player.body)
    P[contact - 10:contact + 10, 16] = np.nan  # the right wrist, for 20 frames
    s = swing_signals(P, sim.FPS, contact, "R")
    assert s.angle["elbow"] is None and s.angle["wrist"] is None
    assert s.angle["knee"] is not None and s.power["elbow"] is None
