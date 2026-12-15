"""Geometry: projection of known points, the field of view's edges, aim, the floor seen. Owner: aryan."""

from __future__ import annotations

import math

import numpy as np
import pytest

from placement import validate
from placement.camera import OUTSIDE, aim, aim_many, camera, focal_from_hfov, insets, vfov_deg


def test_validate_geometry_rows_pass():
    rows = validate.geometry()
    assert [r["id"] for r in rows] == ["G1", "G2", "G3", "G4", "G5"]
    assert all(r["result"] == "PASS" for r in rows), rows


def test_known_points_project_where_hand_maths_puts_them():
    cam = camera(np.array([3.2, 1.0, 10.0]), 0.0, 0.0, 90.0)  # f = 960 px, square to the front wall
    assert cam.f == pytest.approx(960.0)
    uv = cam.project(np.array([[3.2, 1.0, 0.0], [6.4, 1.0, 0.0], [3.2, 0.0, 0.0]]))
    assert uv[0] == pytest.approx([959.5, 539.5])
    assert uv[1] == pytest.approx([959.5 + 960.0 * 3.2 / 10.0, 539.5])  # right is +u
    assert uv[2] == pytest.approx([959.5, 539.5 + 960.0 * 1.0 / 10.0])  # down is +v
    assert np.all(np.isnan(cam.project(np.array([3.2, 1.0, 12.0]))))  # behind the lens


def test_fov_edges_and_vertical_fov():
    for hf in (62.0, 69.0, 106.0):
        f = focal_from_hfov(1920, 1080, hf)
        assert 2 * math.degrees(math.atan(960.0 / f)) == pytest.approx(hf)
        assert vfov_deg(1920, 1080, hf) == pytest.approx(2 * math.degrees(math.atan(540.0 / f)))
    with pytest.raises(ValueError, match="field of view"):
        focal_from_hfov(1920, 1080, 0.5)


def test_insets_and_aim_many():
    cam = camera(np.array([3.2, 1.0, 10.0]), 0.0, 0.0, 90.0)
    ins = cam.inset(np.array([[3.2, 1.0, 0.0], [3.2 + 9.995 * 959.5 / 960.0, 1.0, 0.0], [3.2, 1.0, 11.0]]))
    assert ins[0] == pytest.approx(539.5)
    assert abs(ins[1]) < 1.0  # on the right edge
    assert ins[2] == OUTSIDE
    assert cam.in_frame(np.array([3.2, 1.0, 0.0]), 20.0)[0]
    yaws, pitches = np.array([-30.0, 0.0, 17.0]), np.array([-20.0, 5.0, 0.0])
    Rs = aim_many(yaws, pitches)
    for k in range(3):
        assert np.allclose(Rs[k], aim(yaws[k], pitches[k]))
    d = np.array([[0.0, 0.0, -5.0]])
    assert insets(d, Rs[1:2], 960.0, 1920, 1080).shape == (1, 1)


def test_floor_seen_level_and_tilted():
    lvl = camera(np.array([3.2, 1.6, 9.0]), 0.0, 0.0, 69.0)
    half_v = math.atan(539.5 / lvl.f)
    assert lvl.floor_seen_to_z() == pytest.approx(9.0 - 1.6 / math.tan(half_v))
    up = camera(np.array([3.2, 1.6, 9.0]), 0.0, 40.0, 69.0)
    assert up.floor_seen_to_z() is None  # the bottom row looks above the horizon
