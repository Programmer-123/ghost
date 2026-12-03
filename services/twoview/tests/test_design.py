"""The error propagation behind the placement tool, held against Monte Carlo. Bar T6. Owner: aryan."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from twoview import checks
from twoview.body import R_WRIST
from twoview.design import (FLOOR_LENS_M, Scene, aim_point, cam_sensitivity, candidates, evaluate, floor_aim, propagate,
                            stand_for, stress, survey)
from twoview.montecarlo import truth_numbers
from twoview.pipeline import QUANTITIES
from twoview.triangulate import fit_track

SCENE, SWING, CAM_A, CAM_B = checks.rig()
SOL, SD = propagate(SWING, CAM_A, CAM_B, SCENE.setup, 0.002)


def test_the_noise_free_solve_lands_on_the_truth():
    truth, num = truth_numbers(SWING), SOL.numbers()
    assert num["hand_z_m"][0] == pytest.approx(truth["hand_z_m"], abs=1e-3)
    assert num["face_tilt_deg"][0] == pytest.approx(truth["face_tilt_deg"], abs=0.3)
    assert num["launch_elev_deg"][0] == pytest.approx(truth["launch_elev_deg"], abs=0.02)
    assert all(np.isfinite(SD[k]) and SD[k] > 0 for k in QUANTITIES) and 0 < SD["delta_s"] < 0.002


def test_t6_small_prediction_against_monte_carlo():
    r = checks.placement_ratios(checks.RECOMMENDED, 30, 7)
    assert r["failed"] == 0
    for k in QUANTITIES:  # the bar itself, [0.75, 1.25] on 150 swings at five placements, is validate's T6
        assert 0.6 <= r["ratio"][k] <= 1.6, (k, r["ratio"][k])


def test_calibration_sensitivity_matches_a_refit_with_a_moved_camera():
    views, cfg = SOL.views["wrist"], SCENE.setup
    S = cam_sensitivity(SOL.wrist, views, cfg.joint_noise, [CAM_A, CAM_B])
    row = SOL.wrist.read_row(SWING.tc, 2)
    t0, t1 = SWING.tc + cfg.window[0], SWING.tc + cfg.window[1]
    for k, step in ((11 + 0, 3.0), (11 + 8, 0.01), (11 + 6, 0.002)):  # camera B's focal, x position, a small turn
        d = np.zeros(11)
        d[k - 11] = step
        moved = [v if v.cam is CAM_A else v.with_cam(CAM_B.shifted(d)) for v in views]
        fit = fit_track(moved, t0, t1, cfg.joint_noise, delta_prior=(0.0, 0.002), robust=False)
        got = fit.position(np.array([SWING.tc]))[0, 2] - SOL.wrist.position(np.array([SWING.tc]))[0, 2]
        assert got == pytest.approx(float(row @ S[:, k]) * step, rel=0.15, abs=2e-5), k


def test_seen_share_reads_the_named_cameras_own_view(ranked):
    from twoview.design import seen_share
    from twoview.triangulate import View

    t = np.arange(10, dtype=float)
    view_a = View(CAM_A, t, np.zeros((10, 2)), 0.0, np.ones(10))
    view_b = View(CAM_B, t[:4], np.zeros((4, 2)), 1.0, np.array([1.0, 0.9, 0.0, 0.5]))
    assert seen_share([view_a], CAM_B, 10) == 0.0  # camera B saw nothing: camera A's view must not stand in for it
    assert seen_share([view_a, view_b], CAM_B, 10) == pytest.approx(0.3)
    assert seen_share([view_b, view_a], CAM_A, 20) == pytest.approx(0.5)
    assert ranked[1][(2.4, 1.0, 0.3)]["hand_seen_share"] >= 0.6


def test_a_slow_shutter_and_a_low_frame_rate_cost_precision():
    def sd_for(**change):
        scene = replace(SCENE, **change)
        cam_b = scene.camera_b(np.asarray(checks.RECOMMENDED, float), aim_point(SWING, scene.setup.window))
        return propagate(SWING, CAM_A, cam_b, scene.setup, 0.002)[1]

    slow, low = sd_for(shutter_b=1 / 240), sd_for(fps_b=60.0)
    assert slow["face_tilt_deg"] > 1.1 * SD["face_tilt_deg"] and slow["launch_dir_deg"] > SD["launch_dir_deg"]
    assert low["hand_z_m"] > 1.2 * SD["hand_z_m"] and low["delta_s"] > SD["delta_s"]


def test_the_floor_rule_and_what_each_height_stands_on():
    aim = np.array([4.7, 1.0, 5.0])
    wall, corner, chair = np.array([2.4, 0.1, 0.3]), np.array([0.3, 0.1, 0.3]), np.array([2.4, 0.5, 0.3])
    assert np.allclose(floor_aim(wall, aim), [2.4, 1.0, 5.0])  # on the floor it looks straight out from the wall
    assert np.allclose(floor_aim(corner, aim), aim) and np.allclose(floor_aim(chair, aim), aim)
    assert np.allclose(floor_aim(np.array([0.3, 0.1, 6.0]), aim), [4.7, 1.0, 6.0])  # a side wall: straight across
    assert stand_for(0.1).startswith("the floor") and stand_for(0.5) == "a chair" and "tripod" in stand_for(1.0)
    assert FLOOR_LENS_M < 0.5 and len(candidates()) == 135


SPOTS = [("front wall", np.array([2.4, 1.0, 0.3])), ("front corner, backhand side", np.array([0.3, 1.0, 0.3])),
         ("backhand side wall", np.array([0.3, 1.0, 5.0])), ("front wall", np.array([2.4, 0.1, 0.3])),
         ("front wall", np.array([5.6, 1.0, 0.3])), ("backhand side wall", np.array([0.3, 1.0, 8.0]))]


@pytest.fixture(scope="module")
def ranked():
    """Six positions surveyed once: the ranked rows, and the same rows by position."""
    rows = survey(SCENE, spots=SPOTS)
    return rows, {tuple(np.round(r["position"], 2)): r for r in rows}


def test_evaluate_names_what_is_wrong_with_a_position(ranked):
    by_pos = ranked[1]
    good = by_pos[(2.4, 1.0, 0.3)]
    assert good["eligible"] and good["stand"] == "a tripod or a high stool" and good["margin"] > 0.9
    assert good["margin"] == pytest.approx(min(good["ratios"].values())) and good["limited_by"] in good["ratios"]
    assert len(good["stress"]) == 7 and not good["portrait"]
    alone = evaluate(SCENE, SWING, np.asarray(checks.RECOMMENDED, float), False, "front wall")  # without the survey
    assert alone["margin"] == pytest.approx(good["margin"]) and alone["score"] == pytest.approx(good["score"])
    assert len(stress(SCENE, SWING, np.asarray(checks.RECOMMENDED, float), False)) == 7
    floor = by_pos[(2.4, 0.1, 0.3)]
    assert not floor["eligible"] and any("on the floor" in w for w in floor["why_not"])
    assert any("landmarks can be clicked" in w for w in floor["why_not"])
    assert any("straight drive" in w for w in by_pos[(5.6, 1.0, 0.3)]["why_not"])
    assert any("too like the phone" in w for w in by_pos[(0.3, 1.0, 8.0)]["why_not"])
    hidden = by_pos[(0.3, 1.0, 5.0)]
    assert not hidden["hand_seen"] and any("hides the racket hand" in w for w in hidden["why_not"])


def test_survey_ranks_usable_positions_first_by_margin(ranked):
    rows = ranked[0]
    assert [r["eligible"] for r in rows] == [True, True, False, False, False, False]
    assert rows[0]["zone"] == "front wall" and rows[0]["margin"] > rows[1]["margin"]
    assert rows[1]["zone"] == "front corner, backhand side"
    assert rows[1]["clearance_m"] > rows[0]["clearance_m"]  # the corner is farther from the ball
    assert rows[1]["stress_clear_m"] < rows[0]["stress_clear_m"]  # but the body nearly covers the hand from there
    assert SWING.joint_pos(R_WRIST, SWING.tc).shape == (1, 3)
