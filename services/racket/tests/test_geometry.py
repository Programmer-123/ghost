"""Rotation maths, the camera, the racket model, observability (bar R1) and one-frame pose (bar R2). Owner: aryan."""

from __future__ import annotations

import numpy as np

from racket import observe, so3, validate
from racket.camera import Camera
from racket.model import RacketModel, face_angles, normal_from_angles, tape_cost


def test_exp_log_round_trip_and_right_jacobian():
    rng = np.random.default_rng(0)
    phi = rng.normal(0.0, 1.0, (20, 3))
    assert np.allclose(so3.log(so3.exp(phi)), phi, atol=1e-9)
    d = 1e-6 * rng.normal(size=3)
    lhs = so3.exp(phi[0] + d)
    rhs = so3.exp(phi[0]) @ so3.exp(so3.jr(phi[0]) @ d)
    assert np.allclose(lhs, rhs, atol=1e-11)


def test_camera_jacobian_matches_finite_differences():
    cam = Camera.look_at(np.array([3.2, 1.3, 9.5]), np.array([5.4, 0.6, 5.0]))
    X = np.array([5.3, 0.7, 5.1])
    _, J = cam.project_jac(X)
    h = 1e-6
    num = np.stack([(cam.project(X + h * e) - cam.project(X - h * e)) / (2 * h) for e in np.eye(3)], axis=1)
    assert np.allclose(J, num, rtol=1e-5, atol=1e-3)


def test_face_angles_round_trip_and_tape_cost_is_small():
    for o, s in ((8.0, -3.0), (-5.0, 12.0)):
        assert np.allclose(face_angles(normal_from_angles(o, s)), [o, s], atol=1e-9)
    cost = tape_cost()
    assert cost["label"] == "ASSUMED" and 0.0 < cost["swing_weight_added_pct"] < 1.0
    assert RacketModel().array(("butt", "tip"))[1, 0] == RacketModel().length_m


def test_r1_flat_on_sensitivity_is_zero_and_crb_matches_monte_carlo():
    flat = observe.flat_on(9.5, 1400.0, 1.0)
    assert flat["first_order_sensitivity"] <= 1e-6
    model = RacketModel()
    pts = model.array(observe.SIX)
    cam, R, t = observe.view_scene(45.0, 0.0, 9.5)
    crb = observe.crb_single(cam, R, t, pts, 1.0)
    mc = observe.monte_carlo_single(cam, R, t, pts, 1.0, 200, seed=4)
    for key in ("sd_open_deg", "sd_side_deg"):
        assert 0.8 <= mc[key] / crb[key] <= 1.2


def test_r2_one_frame_pose_returns_both_mirrors():
    checks = {c.id: c for c in validate.check_r2(n=100, seed=5)}
    assert checks["R2"].status == "PASS", checks["R2"].value
    assert checks["R2b"].status == "PASS", checks["R2b"].value
