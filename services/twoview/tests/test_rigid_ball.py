"""The racket's pose and the ball's flight. Bars T7 and T8. Owner: aryan."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from physics.ball import GRAVITY

from twoview import checks
from twoview.body import HOOP_NAMES
from twoview.design import truth_pose_start
from twoview.errors import FitError
from twoview.flight import fit_ball, fly, launch_numbers
from twoview.noise import TWO_PX
from twoview.pipeline import track_views
from twoview.rigid import fit_rigid, kabsch, so3_exp, so3_right_jacobian
from twoview.simulate import Clock, SimSetup, film

SCENE, SWING, CAM_A, CAM_B = checks.rig()
CFG = SimSetup()


def test_rotation_helpers_agree_with_scipy():
    rng = np.random.default_rng(0)
    phi = np.vstack([rng.standard_normal((5, 3)), [[1e-9, 0, 0]]])
    assert np.allclose(so3_exp(phi), Rotation.from_rotvec(phi).as_matrix(), atol=1e-12)
    d = 1e-6 * rng.standard_normal(3)
    lhs = so3_exp((phi[0] + d)[None])[0]
    rhs = so3_exp(phi[:1])[0] @ so3_exp((so3_right_jacobian(phi[:1])[0] @ d)[None])[0]
    assert np.allclose(lhs, rhs, atol=1e-10)
    model = rng.standard_normal((4, 3))
    R_true = Rotation.from_rotvec([0.3, -0.5, 0.8]).as_matrix()
    R, T = kabsch(model, model @ R_true.T + [1.0, 2.0, 3.0])
    assert np.allclose(R, R_true, atol=1e-9) and np.allclose(T, [1.0, 2.0, 3.0], atol=1e-9)


def test_exact_hoop_points_give_back_the_planted_face():
    tr = SWING.truth()
    raw_a, _ = film(SWING, CAM_A, Clock(), CFG, None, joints=(), ball=False)
    raw_b, _ = film(SWING, CAM_B, Clock(a=3.0), CFG, None, joints=(), ball=False)
    views = track_views(raw_a, raw_b, HOOP_NAMES, (3.0, 1.0))
    t0, t1 = SWING.tc + CFG.hoop_window[0], SWING.tc + CFG.hoop_window[1]
    fit = fit_rigid(views, SWING.model_points, t0, t1, CFG.hoop_noise, robust=False)  # its own start, from both views
    f = fit.face(SWING.tc)
    assert f["tilt_deg"] == pytest.approx(tr["face_tilt_deg"], abs=0.3)
    assert f["lr_deg"] == pytest.approx(tr["face_lr_deg"], abs=0.3)
    assert f["cov"].shape == (2, 2) and f["tilt_sd_deg"] > 0 and fit.report_only
    one = fit_rigid(views[:1], SWING.model_points, t0, t1, CFG.hoop_noise, robust=False,
                    start=truth_pose_start(SWING, CFG))
    assert one.face(SWING.tc)["tilt_sd_deg"] > f["tilt_sd_deg"]  # one camera sees less of the face
    with pytest.raises(FitError, match="both cameras"):
        fit_rigid(views[:1], SWING.model_points, t0, t1, CFG.hoop_noise)  # one camera needs a start


def test_t8_small_the_face_is_recovered_from_noisy_hoop_points():
    r = checks.face_trials(SWING, CAM_A, CAM_B, 24, 9)
    assert abs(np.nanmedian(r["tilt"])) < 1.5 and abs(np.nanmedian(r["lr"])) < 1.5  # 0.5 deg on 400 swings in validate
    assert np.isfinite(r["tilt"]).all() and 0.5 < np.nanstd(r["tilt"] / r["tilt_sd"]) < 1.6


def test_flight_matches_the_repos_ball_model():
    b0, b1 = SWING.ball_window
    tau = np.linspace(0.0, b1 - b0 - 1e-3, 25)
    pos, vel = fly(np.asarray(SWING.spec.contact, float), SWING.ball_v0, tau)
    assert np.allclose(pos[0], SWING.ball_pos(b0 + tau), atol=2e-4)  # the truth was stepped by physics.ball._rk4
    assert vel[0][-1, 1] < vel[0][0, 1] - 0.5 * GRAVITY * tau[-1]  # gravity and drag both pull the climb down
    val, G = launch_numbers(SWING.ball_v0)
    tr = SWING.truth()
    assert val[1] == pytest.approx(tr["launch_elev_deg"]) and val[2] == pytest.approx(tr["launch_dir_deg"])
    d = np.array([1e-4, -2e-4, 3e-4])
    assert np.allclose(launch_numbers(SWING.ball_v0 + d)[0] - val, G @ d, atol=1e-6)


def test_ball_fit_from_two_views_and_from_one_with_a_known_contact():
    cfg = SimSetup(ball_noise=TWO_PX)
    raw_a, _ = film(SWING, CAM_A, Clock(), cfg, None, joints=(), racket=False)
    raw_b, _ = film(SWING, CAM_B, Clock(a=3.0), cfg, None, joints=(), racket=False)
    two = fit_ball(track_views(raw_a, raw_b, ["ball"], (3.0, 1.0)), SWING.tc, TWO_PX, robust=False)
    tr = SWING.truth()
    b = two.launch()
    assert b["elev_deg"] == pytest.approx(tr["launch_elev_deg"], abs=0.02) and not b["weaker"]
    assert b["speed_ms"] == pytest.approx(tr["ball_speed"], rel=2e-3)
    one_view = track_views(raw_a, None, ["ball"], (0.0, 1.0))
    with pytest.raises(FitError, match="known contact point"):
        fit_ball(one_view, SWING.tc, TWO_PX)
    known = (np.asarray(SWING.spec.contact, float), 0.02)
    one = fit_ball(one_view, SWING.tc, TWO_PX, contact_prior=known, robust=False)
    assert one.weaker and one.launch()["weaker"] and one.launch()["dir_sd_deg"] > 3 * b["dir_sd_deg"]


def test_t7_small():
    r = checks.ball_trials(SWING, CAM_A, CAM_B, 30, 8)
    assert np.nanmedian(np.abs(r["elev"])) <= 0.5 and np.nanmedian(np.abs(r["dir"])) <= 0.5
    assert 0.6 < np.nanstd(r["elev"] / r["elev_sd"]) < 1.5
