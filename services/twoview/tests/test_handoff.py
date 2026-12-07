"""The Points3D hand-off record and the swing files' frame, and the all-joints solve. Bars T9, T10. Owner: aryan."""

from __future__ import annotations

import numpy as np
import pytest

from physics.skeleton import court_axes

from twoview import checks
from twoview.errors import InputError
from twoview.handoff import Points3D, from_fits, hip_centres, swing_axes, to_court_frame, to_swing_frame


def _points(n_t=12):
    _, swing, cam_a, _ = checks.rig()
    times = np.linspace(swing.tc - 0.2, swing.tc + 0.1, n_t)
    joints = swing.state(times)["joints"]
    cov = np.tile(np.diag([1e-4, 2e-4, 9e-4]), (n_t * 33, 1, 1))
    return Points3D(np.repeat(times, 33), np.tile(np.arange(33), n_t), joints.reshape(-1, 3), cov), joints, cam_a


def test_t9_round_trip_loses_nothing():
    row = checks.check_handoff()[0]
    assert row.status == "PASS" and row.numbers["max_position_change_m"] <= 1e-12
    pts, _, _ = _points()
    back = to_court_frame(to_swing_frame(pts))
    assert back.frame == "court" and np.allclose(back.xyz, pts.xyz, atol=1e-12) and np.allclose(back.cov, pts.cov)


def test_the_swing_frame_is_the_repos_hip_centred_y_up_frame():
    pts, joints, cam_a = _points()
    sw = to_swing_frame(pts)
    P = sw.xyz.reshape(-1, 33, 3)
    assert sw.frame == "swing" and np.allclose(0.5 * (P[:, 23] + P[:, 24]), 0.0, atol=1e-12)  # hip-centred
    assert np.allclose(P[..., 1], joints[..., 1] - 0.5 * (joints[:, 23, 1] + joints[:, 24, 1])[:, None])  # y stays up
    hips = 0.5 * (joints[:, 23] + joints[:, 24])
    assert np.allclose(court_axes(P), joints - hips[:, None, :])  # physics.skeleton turns it back to face the wall
    assert np.allclose(swing_axes(cam_a.R), swing_axes())  # the phone looks straight down the court
    assert sw.cov[0, 2, 2] == pytest.approx(9e-4) and sw.cov[0, 0, 0] == pytest.approx(1e-4)
    t, h = hip_centres(pts)
    assert len(t) == 12 and np.allclose(h, hips)


def test_bad_records_are_refused_in_plain_words():
    pts, _, _ = _points(3)
    with pytest.raises(InputError, match="needs times"):
        Points3D(pts.times, pts.joints[:5], pts.xyz, pts.cov)
    with pytest.raises(InputError, match="both hips"):
        to_swing_frame(pts.joint(16))
    with pytest.raises(InputError, match="to_swing_frame"):
        to_court_frame(pts)
    wrist = to_swing_frame(pts.joint(16), *hip_centres(pts))  # the hip centres can be passed in
    assert len(wrist) == 3 and np.allclose(to_court_frame(wrist).xyz, pts.joint(16).xyz, atol=1e-12)


def test_t10_all_joints_from_two_views_in_time():
    secs, fits, notes, swing = checks.all_joints()
    assert secs <= 5.0 and len(fits) >= 28
    pts = from_fits(fits, np.array([swing.tc - 0.05, swing.tc]))
    assert len(pts) == 2 * len(fits) and pts.report_only and pts.label == "MOCK"
    truth = swing.state(np.array([swing.tc]))["joints"][0]
    err = np.linalg.norm(pts.xyz[1::2] - truth[sorted(fits)], axis=1)
    assert np.median(err) < 0.03 and np.all(np.linalg.eigvalsh(pts.cov) > 0)
