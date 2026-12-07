"""The ball labels the face (R7), the contact point (R8) and the tape detector (R9). Owner: aryan."""

from __future__ import annotations

import numpy as np

from racket import ball, contact, render, sim, tape, validate
from racket.model import hitting_normal


def test_impact_turned_round_gives_back_the_normal():
    n = hitting_normal(np.array([0.1, 0.15, -0.98]) / np.linalg.norm([0.1, 0.15, -0.98]))
    v_cp, v_in = np.array([2.0, 0.5, -25.0]), np.array([0.3, -1.0, 2.0])
    launch = ball.launch_of(ball.strike(v_in, v_cp, n))
    assert np.allclose(ball.implied_normal(launch, v_cp, v_in), n, atol=1e-9)


def test_held_out_calibration_never_uses_its_own_block():
    rng = np.random.default_rng(1)
    x = rng.normal(0.0, 3.0, 60)
    y = 4.0 + x + rng.normal(0.0, 0.5, 60)
    blocks = np.repeat(np.arange(6), 10)
    est, _ = ball.held_out(x, y, blocks)
    y2 = y.copy()
    y2[blocks == 0] += 50.0  # block 0's own balls change; its scores must not
    est2, _ = ball.held_out(x, y2, blocks)
    assert np.allclose(est[blocks == 0], est2[blocks == 0])


def test_r7_ball_implied_normal_and_planted_zero():
    checks = {c.id: c for c in validate.check_r7(n_hits=36, seed=8)}
    assert checks["R7"].status == "PASS", checks["R7"].value
    assert checks["R7c"].status == "PASS", checks["R7c"].value


class _Pose:
    """The parts of a ReadOff the contact point needs, at the planted truth."""

    def __init__(self, truth, model):
        R, butt = truth.racket(np.array([-1e-6]), -1)
        self.R, self.v_head = R[0], truth.v_head
        self.centre = butt[0] + R[0] @ model.point("string_centre")
        self.pose_cov = np.diag([1e-4] * 3 + [1e-6] * 3)


def test_r8_contact_point_from_the_back_camera():
    ses = sim.make_session(12, 10)
    err = []
    for s in ses.swings:
        cp = contact.camera_contact_point(s.data.ball, _Pose(s.truth, ses.model), s.data.camera, s.data.t_contact)
        err.append(np.linalg.norm(cp.uv - s.truth.uv))
        assert cp.report_only and cp.label == "PREDICTED"
    assert np.median(err) <= 0.015


def test_r9_tape_detector_with_blur_noise_and_a_distractor():
    checks = {c.id: c for c in validate.check_r9(n_frames=30, seed=3)}
    assert checks["R9"].status == "PASS", checks["R9"].value
    assert checks["R9b"].status == "PASS", checks["R9b"].value


def test_tape_marker_hidden_by_the_body_is_unseen():
    rng = np.random.default_rng(2)
    fr = render.tape_frame(rng, blur_px=4.0, hide=1)
    _, _, seen = tape.detect(fr.image, render.TAPE_RGB, fr.centres)
    assert seen[0] and seen[2] and not seen[1]
