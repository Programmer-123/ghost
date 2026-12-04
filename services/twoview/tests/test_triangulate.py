"""Continuous-time triangulation and the motion refinement of the clock. Bars T3, T4, T5. Owner: aryan."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from twoview import checks
from twoview.body import R_WRIST
from twoview.errors import FitError
from twoview.noise import TWO_PX
from twoview.pipeline import track_views
from twoview.simulate import Clock, SimSetup, film
from twoview.triangulate import View, crossing_angle_deg, fit_track

SCENE, SWING, CAM_A, CAM_B = checks.rig()
CFG = SimSetup(joint_noise=TWO_PX, use_occlusion=False, p_miss_joint=0.0)
T0, T1 = SWING.tc + CFG.window[0], SWING.tc + CFG.window[1]


def _views(cam_b=CAM_B, clock=Clock(a=5.0, b=1 + 2e-5), late=0.0, rng=None, cfg=CFG):
    raw_a, _ = film(SWING, CAM_A, Clock(), cfg, rng, racket=False, ball=False)
    raw_b, _ = film(SWING, cam_b, clock, cfg, rng, racket=False, ball=False)
    return track_views(raw_a, raw_b, [str(R_WRIST)], (clock.a + late, clock.b))


def test_exact_detections_give_back_the_path_and_the_clock_offset():
    fit = fit_track(_views(late=0.003), T0, T1, TWO_PX, delta_prior=(0.0, 0.005), robust=False)
    t = np.linspace(SWING.tc - 0.1, SWING.tc + 0.05, 30)
    assert np.max(np.linalg.norm(fit.position(t) - SWING.joint_pos(R_WRIST, t), axis=1)) < 2e-3
    assert fit.delta == pytest.approx(-0.003, abs=5e-5)  # the tie ran 3 ms late and the motion found it
    assert np.linalg.norm(fit.velocity(np.array([SWING.tc]))[0]) == pytest.approx(10.0, rel=0.03)
    assert fit.converged and fit.report_only and fit.position_cov(t).shape == (30, 3, 3)


def test_unlocked_cameras_at_different_rates_are_never_paired():
    slow = replace(CAM_B, fps=60.0)
    views = _views(slow)
    assert len(views[1].t) < len(views[0].t) / 3  # a quarter of the frames, at their own times
    fit = fit_track(views, T0, T1, TWO_PX, delta_prior=(0.0, 0.002), robust=False)
    at = np.array([SWING.tc])
    assert np.linalg.norm(fit.position(at)[0] - SWING.joint_pos(R_WRIST, at)[0]) < 3e-3


def test_missing_detections_and_wild_ones_are_survived():
    rng = np.random.default_rng(4)
    cfg = replace(CFG, p_miss_joint=0.3, outliers=0.05)
    fit = fit_track(_views(rng=rng, cfg=cfg), T0, T1, TWO_PX, delta_prior=(0.0, 0.002))
    at = np.array([SWING.tc])
    assert np.linalg.norm(fit.position(at)[0] - SWING.joint_pos(R_WRIST, at)[0]) < 0.03
    few = [View(v.cam, v.t[:1], v.uv[:1], v.shift) for v in _views()]
    with pytest.raises(FitError, match="too few"):
        fit_track(few, T0, T1)


def test_the_stated_sd_grows_where_the_two_sight_lines_are_alike():
    wide = fit_track(_views(), T0, T1, TWO_PX, robust=False)
    alike = SCENE.camera_b(np.array([1.5, 1.0, 9.3]), np.array([4.7, 1.0, 5.0]))
    hand = SWING.joint_pos(R_WRIST, SWING.tc)[0]
    assert crossing_angle_deg(CAM_A, alike, hand) < 30 < crossing_angle_deg(CAM_A, CAM_B, hand)
    narrow = fit_track(_views(alike), T0, T1, TWO_PX, robust=False)
    at = np.array([SWING.tc])
    assert narrow.position_cov(at)[0, 2, 2] > 2 * wide.position_cov(at)[0, 2, 2]  # depth along the court suffers


def test_t3_and_t4_small():
    r = checks.wrist_trials(SWING, CAM_A, CAM_B, 30, 3)
    assert np.nanmedian(np.abs(r["delta_err"])) <= 0.0005  # T3: 0.5 ms
    assert np.nanmedian(np.linalg.norm(r["err"], axis=1)) <= 0.015  # T4: 1.5 cm
    assert np.all((np.nanstd(r["z"], axis=0) > 0.55) & (np.nanstd(r["z"], axis=0) < 1.6))  # [0.8, 1.3] in validate


def test_t5_small_rolling_shutter():
    row = checks.check_rolling_shutter(n=12)[0]
    assert row.status == "PASS" and row.numbers["removed_share"] >= 0.8
    assert row.numbers["rms_cm_ignored"] > 2 * row.numbers["rms_cm_modelled"]
