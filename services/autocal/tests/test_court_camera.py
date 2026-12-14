"""The court model against the repo's own numbers, and the camera's conventions. Owner: aryan."""

from __future__ import annotations

import numpy as np
import pytest

from acoustic.geometry import SERVICE_LINE_M, geometry_from_dict
from autocal import court as ct
from autocal.camera import Camera, aim, angles, focal_from_fov, look_at, rotation_gap_deg
from measure.pilot import KNOWN_WALL_POINTS
from physics.ball import BACK_OUT_M, COURT_LENGTH_M, COURT_WIDTH_M, FRONT_OUT_M, SHORT_LINE_M, TIN_M


def test_court_sizes_are_the_repos_own():
    d = ct.DIMENSIONS
    assert (d["court_length_m"], d["court_width_m"]) == (COURT_LENGTH_M, COURT_WIDTH_M) == (9.75, 6.40)
    assert (d["tin_top_m"], d["front_out_m"], d["back_out_m"]) == (TIN_M, FRONT_OUT_M, BACK_OUT_M) == (0.48, 4.57, 2.13)
    assert d["service_line_m"] == SERVICE_LINE_M == 1.78
    assert d["short_line_front_edge_m"] == SHORT_LINE_M == 5.44
    assert d["short_line_from_back_wall_m"] == pytest.approx(4.26, abs=1e-9)  # the spec's WSF number


def test_wall_points_are_measure_pilots():
    for name, (x_left, h) in KNOWN_WALL_POINTS.items():
        assert ct.WALL_XYZ[name] == (x_left, h, 0.0)
    assert ct.FOUR_WALL_POINTS == ("tin_left", "tin_right", "service_left", "service_right")


@pytest.mark.parametrize("hand", ["right", "left"])
def test_phone_block_round_trips_through_acoustic_geometry(hand):
    xyz = np.array([1.7, 1.25, 9.3])
    block = ct.to_phone_block(xyz, hand)
    geo = geometry_from_dict({"hand": hand, "phone": block,
                              "hitting_spot": {"from_front_wall_m": 5.0, "from_forehand_wall_m": 1.0}})
    assert np.allclose(geo.phone, xyz)
    assert np.allclose(ct.from_phone_block(block, hand), xyz)


def test_bands_sit_where_the_lines_say():
    for ln in ct.LINES:
        if ln.kind != ct.RIDGE:
            continue
        centre = ct.BANDS[ln.name].mean(axis=0)
        mid = (np.asarray(ln.a) + np.asarray(ln.b)) / 2
        side = ct.band_side(ln.name)
        assert abs(float((centre - mid) @ side)) < 1e-9, ln.name  # the line runs down the band's middle
    assert ct.BANDS["tin"][:, 1].max() == pytest.approx(TIN_M)  # the tin's top edge is at 0.48 (ASSUMED edge)
    assert ct.BANDS["service"][:, 1].min() == pytest.approx(SERVICE_LINE_M)


def test_focal_and_aim_conventions():
    assert focal_from_fov(1920, 1080, 90.0) == pytest.approx(960.0)
    R = aim(np.zeros(3), 0.0, 0.0)
    assert np.allclose(R, [[1, 0, 0], [0, -1, 0], [0, 0, -1]])  # right = +x, down = -y, forward = to the front wall
    for yaw, pitch, roll in [(20.0, -10.0, 3.0), (-35.0, 5.0, -2.0)]:
        got = angles(aim(np.zeros(3), yaw, pitch, roll))
        assert np.allclose(got, (yaw, pitch, roll), atol=1e-6)
    C = np.array([3.0, 1.2, 9.0])
    cam = Camera(f=1400.0, cx=959.5, cy=539.5, R=look_at(C, [2.0, 1.0, 2.0]), C=C)
    assert np.allclose(cam.project(np.array([[2.0, 1.0, 2.0]]))[0], [959.5, 539.5])
    # the right wall's front corner is to the right of the left wall's when facing the front wall
    uv = cam.project(np.array([[0.0, 1.0, 0.0], [6.4, 1.0, 0.0]]))
    assert uv[0, 0] < uv[1, 0]
    q = cam.scaled(0.25)
    assert np.allclose(q.project(np.array([[2.0, 1.0, 2.0]]))[0], [(959.5 + 0.5) / 4 - 0.5, (539.5 + 0.5) / 4 - 0.5])
    assert rotation_gap_deg(cam.R, cam.R) == pytest.approx(0.0, abs=1e-6)
