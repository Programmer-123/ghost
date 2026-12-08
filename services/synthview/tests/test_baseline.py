"""V3's baseline does what baseline.py says. Owner: aryan."""

from __future__ import annotations

import numpy as np

from synthview.baseline import blob_baseline


def test_baseline_takes_the_moving_blob_nearest_the_previous_point():
    a = np.full((180, 320, 3), 90, np.uint8)
    b = a.copy()
    b[40:50, 40:50] = 250  # a near blob, centre (44.5, 44.5)
    b[120:150, 200:260] = 250  # a far, bigger blob
    p = blob_baseline(a, b, np.array([60.0, 60.0]))
    assert np.allclose(p, [44.5, 44.5], atol=1.0)
    q = blob_baseline(a, b, np.array([250.0, 160.0]))
    assert np.allclose(q, [229.5, 134.5], atol=1.5)


def test_baseline_with_no_motion_keeps_the_previous_point():
    a = np.full((180, 320, 3), 90, np.uint8)
    assert np.allclose(blob_baseline(a, a.copy(), np.array([12.0, 34.0])), [12.0, 34.0])
