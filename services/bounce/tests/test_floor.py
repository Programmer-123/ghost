"""The floor map: a camera recovered from clicks, its labels, its refusals and the autocal path (MOCK). Owner: aryan."""

from __future__ import annotations

import numpy as np
import pytest

from bounce import court
from bounce import floor as fl
from bounce.camera import Camera, aim, focal_from_fov, look_at


def _cam() -> Camera:
    C = np.array([4.6, 1.45, 9.5])
    return Camera(focal_from_fov(960, 540, 64.0), 479.5, 269.5, look_at(C, np.array([3.2, 0.0, 3.4])), C, 960, 540)


def _clicks(cam: Camera, noise: float = 0.0, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    out = {}
    for k, X in court.POINTS.items():
        if cam.in_frame(np.array([X]), 4.0)[0]:
            out[k] = list(cam.project(np.array([X]))[0] + rng.normal(0, noise, 2))
    return out


def test_exact_clicks_give_the_camera_back():
    cam = _cam()
    pts, lines = fl.parse_clicks(_clicks(cam))
    fm = fl.solve_clicks(pts, lines, 960, 540)
    assert abs(fm.cam.f / cam.f - 1) < 0.005
    assert np.linalg.norm(fm.cam.C - cam.C) < 0.02
    X = np.array([[5.5, 0.02, 6.0]])
    assert np.linalg.norm(fm.cam.project(X) - cam.project(X)) < 0.2
    # the floor homography maps floor (x, z) to the same pixels as the camera
    from bounce.camera import apply_h
    assert np.allclose(apply_h(fm.cam.floor_homography(0.0), [[5.5, 6.0]]), fm.cam.project([[5.5, 0.0, 6.0]]))


def test_labels_need_four_floor_clicks_from_the_session():
    cam = _cam()
    pts, lines = fl.parse_clicks(_clicks(cam, 1.0))
    assert sum(court.is_floor(k) for k in pts) >= 4
    assert fl.solve_clicks(pts, lines, 960, 540).label == fl.MEASURED_OK
    assert fl.solve_clicks(pts, lines, 960, 540, from_session=False).label == "PREDICTED"
    few = {k: v for k, v in pts.items() if not court.is_floor(k)}
    few.update(dict([(k, v) for k, v in pts.items() if court.is_floor(k)][:1]))
    assert fl.solve_clicks(few, lines, 960, 540).label == "PREDICTED"


def test_lines_and_noise_and_zone_report():
    cam = _cam()
    clicks = _clicks(cam, 1.5, seed=3)
    uv = cam.project(np.array([[6.4, 0.0, 3.0], [6.4, 0.0, 5.0]]))
    clicks["lines"] = {"right_floor": [list(uv[0]), list(uv[1])]}
    pts, lines = fl.parse_clicks(clicks)
    fm = fl.solve_clicks(pts, lines, 960, 540)
    z = fl.zone_report(fm)
    assert z["zone_points_in_view"] > 0 and z["cm_per_px_along"]["median"] > z["cm_per_px_across"]["median"]
    assert 0 < z["map_sd_cm_along"]["median"] < 10
    sd = fm.pixel_sd_m(cam.project(np.array([[5.0, 0.02, 6.0]])))
    assert np.all(np.isfinite(sd)) and sd[0, 1] < 0.1


def test_refusals():
    with pytest.raises(fl.FloorMapError, match="unknown point"):
        fl.parse_clicks({"nowhere": [1, 2]})
    with pytest.raises(fl.FloorMapError, match="unknown line"):
        fl.parse_clicks({"lines": {"diagonal": [[1, 2]]}})
    with pytest.raises(fl.FloorMapError, match="constraints"):
        fl.solve_clicks({"front_right": np.array([1.0, 2.0])}, {}, 960, 540)
    with pytest.raises(fl.FloorMapError, match="autocal found no camera"):
        fl.from_autocal({"found": False, "why": "lines in 1 direction"})


def test_autocal_report_is_read_as_a_file_and_predicted():
    cam = _cam()
    yaw = float(np.degrees(np.arctan2(cam.R[2][0], -cam.R[2][2])))
    pitch = float(np.degrees(np.arcsin(cam.R[2][1])))
    rep = {"found": True, "camera": {"focal_px": cam.f, "cx": cam.cx, "cy": cam.cy, "yaw_deg": yaw, "pitch_deg": pitch,
                                     "roll_deg": 0.0, "k1": 0.0},
           "phone": {"from_front_wall_m": 9.5, "from_forehand_wall_m": 6.4 - 4.6, "height_m": 1.45,
                     "sd_m": {"from_front_wall_m": 0.1, "from_forehand_wall_m": 0.05, "height_m": 0.03}},
           "focal_prior": {"rel_sd": 0.05}}
    fm = fl.from_autocal(rep, "right")
    assert fm.label == "PREDICTED" and fm.source == "autocal"
    assert np.allclose(fm.cam.R, aim(yaw, pitch, 0.0)) and np.allclose(fm.cam.C, cam.C)
    X = np.array([[5.0, 0.0, 6.0]])
    assert np.linalg.norm(fm.cam.project(X) - cam.project(X)) < 1.0
