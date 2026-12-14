"""The court homography: exact clicks, errors, uncertainty and the camera behind it. Owner: aryan."""

from __future__ import annotations

import numpy as np
import pytest

from serve import camera as cm
from serve import court as ct
from serve import homography as hg
from serve.errors import NotEnoughDataError
from serve.validate import exact_court


def test_exact_clicks_map_any_court_point_to_under_a_centimetre():
    cam = cm.mock_camera()
    cal = hg.calibrate(exact_court(cam), (cam.width, cam.height))
    rng = np.random.default_rng(0)
    pts = np.column_stack([rng.uniform(-5.4, 5.4, 300), rng.uniform(0.5, 23.7, 300)])
    uv = cam.project(np.c_[pts, np.zeros(300)])
    ok = (uv[:, 0] >= 0) & (uv[:, 0] < cam.width) & (uv[:, 1] >= 0) & (uv[:, 1] < cam.height)
    assert ok.sum() > 150
    assert np.linalg.norm(cal.to_court(uv[ok]) - pts[ok], axis=1).max() < 0.01
    assert cal.resid_px.max() < 1e-6 and np.nanmax(cal.loo_m) < 1e-6


def test_four_points_fit_exactly_and_three_are_refused():
    cam = cm.mock_camera()
    pts = exact_court(cam)
    four = {k: pts[k] for k in ("far_service_L", "far_service_R", "near_service_L", "near_service_R")}
    cal = hg.calibrate(four, (cam.width, cam.height))
    assert cal.click_sd_basis.startswith("ASSUMED") and np.isnan(cal.loo_m).all()
    xy = cal.to_court(cam.project(np.array([[-2.0, 15.0, 0.0]])))[0]
    assert np.allclose(xy, [-2.0, 15.0], atol=1e-6)
    with pytest.raises(NotEnoughDataError):
        hg.calibrate(dict(list(four.items())[:3]), (cam.width, cam.height))
    with pytest.raises(ValueError):
        hg.calibrate({"nowhere": [1.0, 2.0], **four}, (cam.width, cam.height))


def test_noisy_clicks_give_a_click_sd_and_a_homography_spread():
    cam = cm.mock_camera()
    rng = np.random.default_rng(5)
    pts = {k: (None if v is None else (np.array(v) + rng.normal(0, 1.5, 2)).tolist())
           for k, v in exact_court(cam).items()}
    cal = hg.calibrate(pts, (cam.width, cam.height), n_draws=200)
    assert cal.click_sd_basis.startswith("MEASURED") and 0.7 < cal.click_sd_px < 2.5
    uv = cal.to_pixels(np.array([[-2.0, 15.0]]))[0]
    sd = np.sqrt(np.diag(cal.h_cov(uv)))
    assert 0.002 < sd[1] < 0.2 and sd[0] < sd[1]
    J = hg.jacobian(cal.H_inv, uv)
    assert np.allclose(cal.point_cov(uv, 2.0), cal.h_cov(uv) + 4.0 * J @ J.T)
    again = hg.calibrate(pts, (cam.width, cam.height), n_draws=200)
    assert np.allclose(again.h_cov(uv), cal.h_cov(uv))  # seeded


def test_far_box_costs_about_five_centimetres_of_depth_per_pixel_at_4k():
    cam = cm.mock_camera()
    pp = hg.per_pixel(hg.calibrate(exact_court(cam), (cam.width, cam.height)))
    assert 0.04 < pp["depth_m_per_px"] < 0.07 and pp["side_m_per_px"] < pp["depth_m_per_px"]
    assert pp["at_y_m"] == pytest.approx((ct.NET_Y_M + 18.285) / 2)


def test_the_camera_comes_back_from_the_homography():
    for kw in ({}, {"x_m": 0.0, "height_m": 2.0}, {"x_m": -1.5, "behind_m": 4.0, "height_m": 3.5}):
        cam = cm.mock_camera(**kw)
        c2 = cm.from_homography(hg.calibrate(exact_court(cam), (cam.width, cam.height)).H, cam.width, cam.height)
        assert c2.f == pytest.approx(cam.f, rel=1e-3) and np.allclose(c2.C, cam.C, atol=0.01)
        p = cm.on_plane_y(c2, cam.project(np.array([[0.4, -0.3, 2.6]])), -0.3)[0]
        assert np.allclose(p, [0.4, -0.3, 2.6], atol=0.01)
