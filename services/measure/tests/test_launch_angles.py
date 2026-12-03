"""Launch angles on real rows (measure/launch.py through measure.build.ball_numbers).

Before this, a hit with a measured wall point (a hand click or the video) got the flag "launch angles not
measured yet" and both angle columns stayed empty, so coach/rules_fix.py could back no fix on real data.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from acoustic.flight import estimate_flight, solve_launch
from coach import rules_fix
from coach.tools import CONDITION_WORDS
from measure import launch
from measure.build import ball_numbers
from measure.fixes import HAND, apply_one, wall_map
from measure.frames import FrameClock
from measure.launch import (LAUNCH_COLUMNS, LAUNCH_TAPED, NO_LAUNCH_SOLVE, NO_LAUNCH_TIME, launch_angles)
from measure.tests.test_fixes import FPS, WALL_PX, _fix, _geo, _px, _row

T_CONTACT, T_WALL = 1.0, 1.125  # heard times: a firm drive from the taped spot


def _wall(geo, dx: float = 0.5, dy: float = -0.4) -> np.ndarray:
    return geo.target + np.array([dx, dy, 0.0])


def test_no_wall_point_means_no_angles_and_nothing_else_changes(tmp_path):
    geo = _geo(tmp_path)
    nums, why = ball_numbers(geo, T_CONTACT, 0.0002, T_WALL, 0.0003)
    assert set(nums) == {"flight_time_s", "speed_launch_mps", "speed_launch_unc_mps", "speed_wall_mps"}
    assert why == ["speed uses the taped hitting spot", "speed assumes the ball hit the target"]


def test_a_measured_wall_point_gives_both_angles_beside_an_unchanged_speed(tmp_path):
    geo = _geo(tmp_path)
    wall = _wall(geo)
    nums, why = ball_numbers(geo, T_CONTACT, 0.0002, T_WALL, 0.0003, wall_xyz=wall, wall_unc_m=0.03)
    est = estimate_flight(T_CONTACT, T_WALL, geo, 0.0002, 0.0003, wall_point=wall, wall_point_unc_m=0.03)
    assert nums["speed_launch_mps"] == pytest.approx(est.speed_launch_mps, abs=1e-4)  # the speed is not replaced
    assert nums["speed_launch_unc_mps"] == pytest.approx(est.speed_launch_unc_mps, abs=1e-4)
    sol = solve_launch(geo.contact, wall, est.flight_time_s)  # the solver at its own default step
    assert nums["launch_elev_deg"] == pytest.approx(sol["launch_elev_deg"], abs=2e-3)
    assert nums["launch_dir_deg"] == pytest.approx(sol["launch_dir_deg"], abs=2e-3)
    assert why == ["speed uses the taped hitting spot", LAUNCH_TAPED]
    # The solved launch, flown by the coach's own flight, lands on the measured wall point.
    landed = rules_fix.fly_to_front_wall(geo.contact, sol["speed_launch_mps"], nums["launch_elev_deg"],
                                         nums["launch_dir_deg"])
    assert np.hypot(*(landed - wall)[:2]) < 0.01


def test_the_angles_point_where_the_ball_went(tmp_path):
    geo = _geo(tmp_path)
    x0, y0 = geo.contact[0], geo.contact[1]

    def angles(dx: float, y: float) -> dict:
        wall = np.array([x0 + dx, y, 0.0])
        nums, _ = ball_numbers(geo, T_CONTACT, 0.0, T_WALL, 0.0, wall_xyz=wall)
        return nums

    right, left = angles(+1.0, 1.0), angles(-1.0, 1.0)
    assert right["launch_dir_deg"] > 0 > left["launch_dir_deg"]  # + = towards the right wall
    assert right["launch_dir_deg"] == pytest.approx(-left["launch_dir_deg"], abs=1e-2)
    assert angles(0.0, y0 + 1.5)["launch_elev_deg"] > angles(0.0, y0 + 0.2)["launch_elev_deg"]


def test_a_contact_point_from_the_video_drops_the_taped_spot_flag(tmp_path):
    geo = _geo(tmp_path)
    contact = geo.contact + np.array([0.3, 0.1, -0.4])
    nums, why = ball_numbers(geo, T_CONTACT, 0.0002, T_WALL, 0.0003, contact_xyz=contact, wall_xyz=_wall(geo))
    assert why == [] and all(c in nums for c in LAUNCH_COLUMNS)
    sol = solve_launch(contact, _wall(geo), nums["flight_time_s"])
    assert nums["launch_dir_deg"] == pytest.approx(sol["launch_dir_deg"], abs=2e-3)


def test_a_flight_the_solver_cannot_fit_keeps_the_speed_and_says_why(tmp_path, monkeypatch):
    geo = _geo(tmp_path)

    def broken(*args, **kwargs):
        raise ValueError("no launch found that reaches the front wall within a second")

    monkeypatch.setattr("acoustic.flight.solve_launch", broken)
    nums, why = ball_numbers(geo, T_CONTACT, 0.0002, T_WALL, 0.0003, wall_xyz=_wall(geo))
    assert "speed_launch_mps" in nums and not any(c in nums for c in LAUNCH_COLUMNS)
    assert NO_LAUNCH_SOLVE in why and LAUNCH_TAPED not in why


def test_a_loose_fit_is_refused(monkeypatch):
    def loose(contact, wall, t, dt=0.00025):
        return {"speed_launch_mps": 20.0, "launch_elev_deg": 5.0, "launch_dir_deg": 1.0, "speed_wall_mps": 18.0,
                "residual_m": 0.2, "residual_s": 0.0}

    monkeypatch.setattr("acoustic.flight.solve_launch", loose)
    assert launch_angles([5.0, 0.6, 5.0], [5.5, 1.0, 0.0], 0.2) == ({}, [NO_LAUNCH_SOLVE])


def test_real_failures_are_caught_not_raised():
    assert launch_angles([5.0, 0.6, 5.0], [5.5, 1.0, 0.0], 0.0) == ({}, [NO_LAUNCH_SOLVE])
    assert launch_angles([5.0, 0.6, 5.0], [5.5, 1.0, 0.0], float("nan")) == ({}, [NO_LAUNCH_SOLVE])
    assert launch_angles([5.0, 0.6, 5.0], [5.5, 1.0, 0.0], 1.5) == ({}, [NO_LAUNCH_SOLVE])  # never reaches in 1 s
    assert launch_angles([5.0, 0.6, 5.0], [5.0, 0.6, 5.0], 0.2) == ({}, [NO_LAUNCH_SOLVE])


def test_no_ball_speed_means_no_angles(tmp_path):
    geo = _geo(tmp_path)
    nums, why = ball_numbers(geo, T_CONTACT, 0.0, 0.99, 0.0, wall_xyz=_wall(geo))  # wall before the racket
    assert nums == {} and why[0].startswith("no ball speed") and why[-1] == NO_LAUNCH_TIME


def test_the_new_flags_hold_no_trial_condition_word():
    for reason in (launch.LAUNCH_TAPED, launch.NO_LAUNCH, launch.NO_LAUNCH_TIME, launch.NO_LAUNCH_SOLVE):
        assert not CONDITION_WORDS.search(reason), reason  # coach/tools.py withholds any result that holds one


# ---- a hand click (measure/fixes.py) -----------------------------------------------------------------------

def test_a_hand_clicked_wall_point_gets_its_angles(tmp_path):
    geo = _geo(tmp_path)
    frames = FrameClock(t=np.arange(600) / FPS + 0.002, fps=FPS, source="test")
    wm, _ = wall_map({"wall_px": {"A": WALL_PX}}, "A")
    row = _row(1.0, None)
    fix = _fix("f", 1.0, contact=236, wall={"frame": 266, "ball_px": _px(5.4, 1.5), "time": HAND})
    changed = apply_one(row, fix, frames, geo, wm, "")
    assert row["src_wall_point"] == HAND and set(LAUNCH_COLUMNS) <= set(changed)
    wall = np.array([5.4, 1.5, 0.0])
    sol = solve_launch(geo.contact, wall, row["flight_time_s"])
    assert row["launch_elev_deg"] == pytest.approx(sol["launch_elev_deg"], abs=0.02)  # the click maps to +-1 mm
    assert row["launch_dir_deg"] == pytest.approx(sol["launch_dir_deg"], abs=0.02)
    assert LAUNCH_TAPED in row["_reasons"] and "launch angles not measured yet" not in row["_reasons"]


def test_a_contact_click_alone_gives_no_angles(tmp_path):
    geo = _geo(tmp_path)
    frames = FrameClock(t=np.arange(600) / FPS, fps=FPS, source="test")
    row = _row(1.0, 1.125)
    apply_one(row, _fix("f", 1.0, contact=236), frames, geo, None, "")
    assert row["speed_launch_mps"] is not None and row["launch_elev_deg"] is None and row["launch_dir_deg"] is None
    assert not any(r.startswith("no launch angles") or r == LAUNCH_TAPED for r in row["_reasons"])


def test_a_wall_click_with_no_wall_time_says_the_angles_need_one(tmp_path):
    geo = _geo(tmp_path)
    frames = FrameClock(t=np.arange(600) / FPS, fps=FPS, source="test")
    wm, _ = wall_map({"wall_px": {"A": WALL_PX}}, "A")
    row = _row(1.0, None)
    apply_one(row, _fix("f", 1.0, contact=None, wall={"frame": 9999, "ball_px": _px(5.4, 1.5), "time": HAND}),
              frames, geo, wm, "")
    assert row["src_wall_point"] == HAND and row["t_wall_s"] is None and row["launch_elev_deg"] is None
    assert NO_LAUNCH_TIME in row["_reasons"]


# ---- what the coach can do with them ------------------------------------------------------------------------

def test_the_rules_finder_can_now_predict_a_change_on_such_a_row(tmp_path):
    geo = _geo(tmp_path)
    frames = FrameClock(t=np.arange(600) / FPS + 0.002, fps=FPS, source="test")
    wm, _ = wall_map({"wall_px": {"A": WALL_PX}}, "A")
    row = _row(1.0, None)
    apply_one(row, _fix("f", 1.0, contact=236, wall={"frame": 266, "ball_px": _px(5.4, 1.5), "time": HAND}),
              frames, geo, wm, "")
    table = SimpleNamespace(geometry=geo)
    for fix, size in (("close_face", 5.0), ("contact_forward", 0.1), ("turn_shoulders_more", 5.0)):
        pred = rules_fix.hit_prediction(table, row, rules_fix.change_for(fix, size))
        assert pred["available"] is True, (fix, pred)
        assert all(np.isfinite(pred[k]["gain_cm"]) for k in rules_fix.K_NAMES)
    assert rules_fix._aim_error_deg(table, row) is not None and rules_fix._height_error_deg(table, row) is not None
    # Without the angles (as every real row was before), the same row predicts nothing.
    bare = {**row, "launch_elev_deg": None, "launch_dir_deg": None}
    assert rules_fix.hit_prediction(table, bare, rules_fix.change_for("close_face", 5.0))["available"] is False


def test_a_recompute_clears_an_earlier_angle_and_its_flag(tmp_path):
    geo = _geo(tmp_path)
    frames = FrameClock(t=np.arange(600) / FPS, fps=FPS, source="test")
    row = _row(1.0, 1.125)
    row.update(launch_elev_deg=9.9, launch_dir_deg=-9.9)
    row["_reasons"] += [NO_LAUNCH_SOLVE, LAUNCH_TAPED]
    apply_one(row, _fix("f", 1.0, contact=236), frames, geo, None, "")  # a contact click: no wall point, no angles
    assert row["launch_elev_deg"] is None and row["launch_dir_deg"] is None
    assert NO_LAUNCH_SOLVE not in row["_reasons"] and LAUNCH_TAPED not in row["_reasons"]
