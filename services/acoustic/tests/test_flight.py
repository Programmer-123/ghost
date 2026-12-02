"""Flight-time arithmetic, drag-corrected speed and the launch solver."""

from __future__ import annotations

import math

import numpy as np
import pytest

from acoustic.flight import ball_speed, estimate_flight, flight_time, solve_launch
from acoustic.geometry import Geometry, geometry_from_dict
from physics.ball import predict_ball_path


def _geometry_with(d2: float, d3: float) -> Geometry:
    """A geometry whose racket-to-phone and wall-to-phone distances are exactly d2 and d3."""
    phone = np.array([3.2, 1.3, 9.75])
    target = np.array([3.2, 1.3, phone[2] - d3])  # straight ahead of the phone
    contact = np.array([3.2, 1.3, phone[2] - d2])
    # Shift so the target sits on the front wall (z = 0).
    shift = np.array([0.0, 0.0, target[2]])
    return Geometry(hand="right", phone=phone - shift, contact=contact - shift, target=target - shift)


def test_worked_example_from_the_plan():
    # Gap 140 ms; wall sound travels 10.0 m, racket sound 5.2 m: correction 4.8 / 343 = 14.0 ms.
    g = _geometry_with(d2=5.2, d3=10.0)
    assert g.distances()["d3_m"] == pytest.approx(10.0)
    assert g.distances()["d2_m"] == pytest.approx(5.2)
    t = flight_time(0.0, 0.140, g)
    assert t == pytest.approx(0.140 - 4.8 / 343.0)
    assert 1000 * t == pytest.approx(126.0, abs=0.05)


def test_drag_speed_matches_the_worked_example():
    v0, vw = ball_speed(0.126, 5.1)
    assert v0 == pytest.approx(42.1, abs=0.2)  # about 152 km/h
    assert 3.6 * v0 == pytest.approx(152, abs=1)
    assert vw < 5.1 / 0.126 < v0  # average speed sits between launch and wall speed


def test_no_drag_gives_average_speed():
    v0, vw = ball_speed(0.1, 4.0, k=1e-7)
    assert v0 == pytest.approx(40.0, rel=1e-5) and vw == pytest.approx(40.0, rel=1e-5)


def test_bad_inputs_raise():
    with pytest.raises(ValueError):
        ball_speed(0.0, 5.0)
    with pytest.raises(ValueError):
        ball_speed(0.1, -1.0)


def test_solver_round_trip_through_ball_py():
    # Fly a PREDICTED ball with ball.py, then recover its launch from contact, wall point and time.
    contact = (5.4, 0.6, 5.0)
    path = predict_ball_path(racket_speed_ms=33.0, elevation_deg=10.0, azimuth_deg=-2.0, contact=contact)
    front = next(e for e in path["events"] if e["type"] == "front_wall")
    sol = solve_launch(np.array(contact), np.array(front["point"]), front["t"])
    assert sol["speed_launch_mps"] == pytest.approx(path["speedKmh"] / 3.6, rel=0.01)
    assert sol["launch_elev_deg"] == pytest.approx(10.0, abs=0.3)
    assert sol["launch_dir_deg"] == pytest.approx(-2.0, abs=0.3)
    assert sol["residual_m"] < 0.01


def test_uncertainty_shrinks_when_video_gives_the_wall_point():
    g = geometry_from_dict({
        "hand": "right", "tape_unc_m": 0.05,
        "phone": {"from_front_wall_m": 9.5, "from_forehand_wall_m": 3.2, "height_m": 1.3},
        "hitting_spot": {"from_front_wall_m": 5.0, "from_forehand_wall_m": 1.0},
        "temperature_c": 15,
    })
    rough = estimate_flight(0.0, 0.140, g, 0.0005, 0.001)
    fine = estimate_flight(0.0, 0.140, g, 0.0005, 0.001, wall_point=g.target)
    assert fine.speed_launch_unc_mps < rough.speed_launch_unc_mps
    assert fine.wall_point_source == "video" and rough.wall_point_source == "assumed target"
    # With a 5 cm tape, a known wall point and sub-ms timing, the 5% target is reachable.
    assert fine.speed_unc_pct < 5.0
    assert math.isfinite(fine.flight_time_unc_s)
