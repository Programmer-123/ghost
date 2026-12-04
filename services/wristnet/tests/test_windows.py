"""Cutting windows: alignment finer than a sample, units, gaps and clip flags. Owner: aryan."""

from __future__ import annotations

import numpy as np

from wristnet import windows as wn


def _recording(n: int = 400, rate: float = 100.0, t0: float = 3.0):
    t = t0 + np.arange(n) / rate
    gyro = np.column_stack([t, 2 * t, -t])  # straight lines: interpolation is exact
    acc = np.column_stack([t, t, t]) * wn.G
    return t, gyro, acc


def test_grid_is_71_samples_with_contact_at_50():
    assert wn.N_SAMPLES == 71 and wn.CONTACT_INDEX == 50
    assert wn.GRID_S[0] == -0.5 and wn.GRID_S[50] == 0.0 and abs(wn.GRID_S[-1] - 0.2) < 1e-12


def test_window_is_aligned_to_contact_between_samples_and_in_g():
    t, gyro, acc = _recording()
    w = wn.cut(t, gyro, acc, 4.2345)
    times = 4.2345 + wn.GRID_S
    assert w.usable and w.data.shape == (6, 71)
    assert np.allclose(w.data[0], times) and np.allclose(w.data[1], 2 * times) and np.allclose(w.data[3], times)
    assert w.clipped_samples == 0 and w.label == "MEASURED"


def test_gaps_and_the_recording_edge_make_a_window_unusable():
    t, gyro, acc = _recording()
    assert not wn.cut(t, gyro, acc, 3.2).usable  # starts before the recording
    w = wn.cut(t, gyro, acc, 5.0, gaps=[(4.7, 4.9)])
    assert w.gap and not w.usable and "gap" in w.reasons[0]


def test_clip_flags_mark_grid_samples_next_to_a_reading_at_98_percent_of_full_scale():
    t, gyro, acc = _recording()
    gyro[:] = 0.0
    acc[:] = 0.0
    i = int(np.searchsorted(t, 5.0))
    gyro[i, 2] = np.radians(0.985 * wn.GYRO_FULL_SCALE_DPS)  # one reading over 98%
    w = wn.cut(t, gyro, acc, 5.0)
    assert 1 <= w.clipped_samples <= 2 and w.clipped_gyro == w.clipped_samples and w.clipped_acc == 0
    gyro[i, 2] = np.radians(0.97 * wn.GYRO_FULL_SCALE_DPS)  # under 98%: no flag
    assert wn.cut(t, gyro, acc, 5.0).clipped_samples == 0
    acc[i, 0] = 0.99 * wn.ACC_FULL_SCALE_G * wn.G
    w = wn.cut(t, gyro, acc, 5.0)
    assert w.clipped_samples >= 1 and w.clipped_acc == w.clipped_samples and w.clipped_gyro == 0
