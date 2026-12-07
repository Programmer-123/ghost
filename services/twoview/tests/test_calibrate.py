"""Calibration from clicked court landmarks, with and without the two priors. Bar T1. Owner: aryan."""

from __future__ import annotations

import numpy as np
import pytest

from twoview import checks
from twoview.calibrate import (SIDECAR_PRIOR, CalibPrior, calibrate, design_cov, focal_from_fov, line_thickness_px,
                               visible_landmarks)
from twoview.camera import IPAD, look_at
from twoview.court import landmark_array
from twoview.errors import CalibrationError, InputError

_, _, CAM_A, CAM_B = checks.rig()


def _clicks(cam, names, rng=None, sd=2.0):
    uv = cam.project(landmark_array(names)[1])
    if rng is not None:
        uv = uv + sd * rng.standard_normal(uv.shape)
    return dict(zip(names, map(tuple, uv)))


def test_exact_clicks_give_back_the_camera():
    names = visible_landmarks(CAM_A)[:12]
    start = look_at(CAM_A.C + [0.3, -0.2, 0.2], [3.0, 1.0, 0.0])
    cal = calibrate(_clicks(CAM_A, names), CAM_A.width, CAM_A.height, CAM_A.f * 1.05, start=start)
    assert np.linalg.norm(cal.cam.C - CAM_A.C) < 1e-3 and cal.cam.f == pytest.approx(CAM_A.f, rel=1e-3)
    assert cal.rms_px < 0.05 and cal.report_only and cal.cov.shape == (11, 11)


def test_t1_small_phone_view_ten_points_two_pixels():
    r = checks.calib_trials(CAM_A, 10, 16, 1, 0.15, None)
    assert np.nanmedian(r["pos_cm"]) <= 5.0 and np.nanmedian(r["focal_pct"]) <= 1.5
    assert 0.6 <= np.nanstd(r["z"]) <= 1.6  # the full bar, [0.8, 1.3], is checked by validate on 120 calibrations


def test_the_two_priors_help_the_second_camera_and_show_a_bad_tape_reading():
    rng = np.random.default_rng(0)
    names = visible_landmarks(CAM_B)[:8]
    clicks = _clicks(CAM_B, names, rng)
    tape = CAM_B.C + 0.02 * rng.standard_normal(3)
    cal = calibrate(clicks, CAM_B.width, CAM_B.height, CAM_B.f, SIDECAR_PRIOR, position_prior=(tape, 0.03))
    assert np.linalg.norm(cal.cam.C - CAM_B.C) < 0.08 and cal.lines_only_gap_cm is not None
    assert np.all(cal.position_sd_m < 0.031)  # the tape prior bounds the stated doubt
    wrong = calibrate(clicks, CAM_B.width, CAM_B.height, CAM_B.f, SIDECAR_PRIOR,
                      position_prior=(CAM_B.C + [0.6, 0.0, 0.0], 0.03))
    assert wrong.lines_only_gap_cm > 30.0  # a tape reading 60 cm out is flagged, not averaged in quietly
    loose = design_cov(CAM_B, landmark_array(names)[1], prior=CalibPrior())
    tight = design_cov(CAM_B, landmark_array(names)[1], prior=SIDECAR_PRIOR, position_sd_m=0.03)
    assert np.all(np.diag(tight)[[0, 8, 9, 10]] < np.diag(loose)[[0, 8, 9, 10]])


def test_focal_from_the_sidecars_field_of_view():
    assert focal_from_fov(1920, 1080, 90.0) == pytest.approx(960.0)
    assert focal_from_fov(1080, 1920, 90.0) == pytest.approx(960.0)  # the long side, however the device is held
    assert IPAD.focal_px == pytest.approx(focal_from_fov(IPAD.width, IPAD.height, IPAD.fov_deg))


def test_floor_lines_cannot_be_clicked_from_a_lens_on_the_floor():
    low = look_at([0.3, 0.1, 0.3], [4.7, 1.0, 5.0], IPAD)
    high = look_at([0.3, 1.5, 0.3], [4.7, 1.0, 5.0], IPAD)
    names, X = landmark_array(["t_left", "floor_back_right"])
    assert line_thickness_px(low, names, X)[0] < 1.0 < line_thickness_px(high, names, X)[0]
    assert np.isinf(line_thickness_px(low, names, X)[1])  # a corner of the building needs no line
    assert len(visible_landmarks(low)) < 6 <= len(visible_landmarks(high))
    assert len(visible_landmarks(low, min_line_px=0.0)) > len(visible_landmarks(low))


def test_too_few_or_wrong_clicks_are_refused_in_plain_words():
    names = visible_landmarks(CAM_A)[:5]
    with pytest.raises(CalibrationError, match="at least 6"):
        calibrate(_clicks(CAM_A, names), CAM_A.width, CAM_A.height, CAM_A.f)
    with pytest.raises(InputError, match="unknown court landmark"):
        calibrate({f"nowhere_{k}": (1.0, 2.0) for k in range(6)}, 1920, 1080, 1400.0)
    names = visible_landmarks(CAM_A)[:8]
    rng = np.random.default_rng(3)
    junk = {n: (float(rng.uniform(0, 1920)), float(rng.uniform(0, 1080))) for n in names}
    with pytest.raises(CalibrationError, match="do not fit any camera"):
        calibrate(junk, 1920, 1080, CAM_A.f, start=CAM_A)
