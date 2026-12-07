"""The court, the camera, the spline, the noise model and the occlusion test. Owner: aryan."""

from __future__ import annotations

import numpy as np
import pytest

from twoview.body import CAPSULES, R_WRIST, SwingSpec, face_angles, make_swing, normal_from_angles
from twoview.camera import IPAD, PHONE, look_at, rodrigues
from twoview.court import LANDMARKS, W, from_tape, landmark_array, parse_xzh, to_tape
from twoview.errors import InputError
from twoview.noise import JOINT_NOISE
from twoview.occlusion import hidden, nearest_part, segment_distance, sight_clearance
from twoview.spline import basis, fit_control, jerk_penalty, n_control


def test_tape_conversions_round_trip_for_both_hands():
    for hand in ("R", "L"):
        p = from_tape(1.0, 5.0, 0.6, hand)
        t = to_tape(p, hand)
        assert t["from_forehand_wall_m"] == pytest.approx(1.0) and t["from_front_wall_m"] == pytest.approx(5.0)
        assert t["from_backhand_wall_m"] == pytest.approx(W - 1.0) and t["height_m"] == pytest.approx(0.6)
    assert from_tape(1.0, 5.0, 0.6, "R")[0] == pytest.approx(W - 1.0)
    assert from_tape(1.0, 5.0, 0.6, "L")[0] == pytest.approx(1.0)
    assert np.allclose(parse_xzh("3.2,9.5,1.3"), [3.2, 1.3, 9.5])


def test_bad_tape_input_says_what_to_do():
    with pytest.raises(InputError, match="three numbers"):
        parse_xzh("3.2,9.5")
    with pytest.raises(InputError, match="outside the court"):
        from_tape(7.0, 5.0, 1.0)
    with pytest.raises(InputError, match="unknown court landmark"):
        landmark_array(["the_t"])
    assert len(LANDMARKS) >= 30 and all(len(v) == 3 for v in LANDMARKS.values())


def test_camera_jacobians_match_finite_differences():
    cam = look_at([0.3, 1.0, 0.3], [4.7, 1.0, 5.0], IPAD)
    cam = cam.shifted(np.array([0, 5.0, -3.0, 0.03, -0.01, 0, 0, 0, 0, 0, 0]))
    X = np.array([[4.9, 0.8, 5.0], [5.4, 0.6, 5.2], [3.0, 1.9, 7.0], [6.0, 0.1, 3.0]])
    uv, JX, Jp = cam.project_jac(X, True)
    for a in range(3):
        d = np.zeros(3)
        d[a] = 1e-6
        assert np.allclose((cam.project(X + d) - cam.project(X - d)) / 2e-6, JX[:, :, a], rtol=1e-5, atol=1e-5)
    for k, h in enumerate([1e-3, 1e-3, 1e-3, 1e-6, 1e-6, 1e-7, 1e-7, 1e-7, 1e-6, 1e-6, 1e-6]):
        d = np.zeros(11)
        d[k] = h
        num = (cam.shifted(d).project(X) - cam.shifted(-d).project(X)) / (2 * h)
        assert np.allclose(num, Jp[:, :, k], rtol=1e-4, atol=1e-3), k
    back = cam.C + cam.rays(uv) * np.linalg.norm(X - cam.C, axis=1)[:, None]
    assert np.allclose(back, X, atol=1e-6)  # rays undo the projection, distortion included


def test_look_at_and_rolling_shutter_row_time():
    cam = look_at([3.2, 1.3, 9.5], [3.2, 1.3, 0.0], PHONE, readout_s=0.004)
    assert np.allclose(cam.project(np.array([[3.2, 1.3, 2.0]])), [[cam.cx, cam.cy]])
    assert cam.project(np.array([[6.0, 1.3, 2.0]]))[0, 0] > cam.cx  # the right wall is on the picture's right
    assert cam.project(np.array([[3.2, 0.2, 2.0]]))[0, 1] > cam.cy  # the floor is at the bottom
    assert cam.row_time(1.0, cam.height / 2) == pytest.approx(1.002)
    assert cam.row_time(1.0, 0.0) == pytest.approx(1.0)
    tall = look_at([3.2, 1.3, 9.5], [3.2, 1.3, 0.0], PHONE, portrait=True)
    assert (tall.width, tall.height) == (PHONE.height, PHONE.width)
    assert np.allclose(rodrigues(np.array([0.0, 0.0, np.pi / 2])) @ [1.0, 0.0, 0.0], [0.0, 1.0, 0.0])


def test_spline_basis_sums_to_one_and_its_slope_is_right():
    n = n_control(0.0, 0.5, 0.0125)
    t = np.linspace(0.0, 0.5, 201)
    B, Bd = basis(t, 0.0, 0.0125, n), basis(t, 0.0, 0.0125, n, 1)
    assert np.allclose(B.sum(1), 1.0) and np.allclose(Bd.sum(1), 0.0, atol=1e-9)
    c = fit_control(t, np.sin(6 * t)[:, None], 0.0, 0.0125, n)
    assert np.allclose(B @ c, np.sin(6 * t)[:, None], atol=1e-5)
    assert np.allclose(Bd @ c, 6 * np.cos(6 * t)[:, None], atol=2e-3)
    quad = fit_control(t, (t ** 2)[:, None], 0.0, 0.0125, n, ridge=0.0)[:, 0]
    assert quad @ jerk_penalty(n, 0.0125, 1.0) @ quad < 1e-6 * (c[:, 0] @ jerk_penalty(n, 0.0125, 1.0) @ c[:, 0])


def test_noise_whitening_is_the_inverse_square_root_of_the_covariance():
    vel = np.array([[3000.0, -500.0], [0.0, 0.0], [10.0, 4000.0]])
    depth = np.array([4.0, 6.0, 9.0])
    L = JOINT_NOISE.whiten(1500.0, depth, vel, 1 / 240)
    C = JOINT_NOISE.covariance(1500.0, depth, vel, 1 / 240)
    assert np.allclose(L @ C @ L, np.eye(2)[None], atol=1e-9)
    speed = np.linalg.norm(vel[0])
    along, across = vel[0] / speed, np.array([vel[0, 1], -vel[0, 0]]) / speed
    streak = speed / 240  # pixels the point moves while the shutter is open
    assert along @ C[0] @ along - across @ C[0] @ across == pytest.approx(streak ** 2 / 12)  # along the motion only
    assert C[1][0, 0] == pytest.approx(1.5 ** 2 + (0.012 * 1500.0 / 6.0) ** 2) and C[1][0, 1] == 0.0  # still: no streak


def test_segment_distance_and_the_body_hiding_the_hand():
    z = np.zeros(3)
    gap = segment_distance(z, np.array([1.0, 0, 0]), np.array([0.5, 1.0, -1]), np.array([0.5, 1.0, 1]))
    assert gap == pytest.approx(1.0)
    swing = make_swing(SwingSpec())
    st = swing.state(np.array([swing.tc]))
    wrist = st["joints"][:, R_WRIST]
    from_forehand_wall = np.array([6.3, 1.0, 5.0])  # the chest side: the hand is in plain view
    behind_the_back = np.array([0.3, 1.0, 5.0])  # straight across the body from the hand
    assert not hidden(from_forehand_wall, wrist, st["joints"], ("racket forearm",))[0]
    assert hidden(behind_the_back, wrist, st["joints"], ("racket forearm",))[0]
    assert sight_clearance(from_forehand_wall, wrist, st["joints"], ("racket forearm",))[0] > 0.2
    gap, part = nearest_part(behind_the_back, wrist, st["joints"], ("racket forearm",))  # which part is in the way
    assert gap == sight_clearance(behind_the_back, wrist, st["joints"], ("racket forearm",))[0] < 0
    assert part in [name for name, *_ in CAPSULES] and part != "racket forearm"


def test_the_mock_swing_holds_what_was_planted():
    swing = make_swing(SwingSpec(wrist_speed=9.0, face_tilt_deg=-4.0, face_lr_deg=7.0, launch_elev_deg=12.0))
    tr = swing.truth()
    assert tr["wrist_speed"] == pytest.approx(9.0, rel=0.02)
    assert tr["face_tilt_deg"] == pytest.approx(-4.0, abs=1e-6) and tr["face_lr_deg"] == pytest.approx(7.0, abs=1e-6)
    assert tr["launch_elev_deg"] == pytest.approx(12.0, abs=1e-6)
    assert np.allclose(face_angles(normal_from_angles(5.0, -3.0)), (5.0, -3.0))
    st = swing.state(np.array([swing.tc]))
    assert np.allclose(st["hoop"][0].mean(0), swing.spec.contact, atol=1e-6)  # the strings are at the contact point
    assert st["joints"][0, :, 1].min() > -0.02  # the feet are on the floor
    assert swing.ball_xyz[-1, 2] < 0.1 and swing.ball_xyz[-1, 1] > 0.48  # the drive reaches the front wall over the tin
