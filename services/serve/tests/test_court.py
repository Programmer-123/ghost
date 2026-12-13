"""The court model: ITF numbers, boxes, targets and in or out. Owner: aryan."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pytest

from serve import court as ct

STRIKE_WORLD = Path(__file__).resolve().parents[2] / "strike" / "packs" / "tennis_serve_world.py"


def test_dimensions_agree_with_the_strike_tennis_pack():
    text = STRIKE_WORLD.read_text(encoding="utf-8")
    num = {k: float(re.search(rf"^{k} = ([0-9.]+)", text, re.M).group(1)) for k in ("NET_HEIGHT_M", "SERVICE_LINE_M")}
    assert num["NET_HEIGHT_M"] == ct.NET_HEIGHT_CENTRE_M
    assert num["SERVICE_LINE_M"] == ct.SERVICE_FROM_NET_M
    assert "23.77 / 2.0" in text and "8.23 / 2.0" in text
    assert ct.NET_Y_M == pytest.approx(11.885) and ct.BOX_WIDTH_M == pytest.approx(4.115)


def test_named_points_are_on_the_lines():
    assert ct.POINTS["far_service_T"] == (0.0, pytest.approx(18.285))
    assert ct.POINTS["near_service_L"] == (pytest.approx(-4.115), pytest.approx(5.485))
    assert ct.POINTS["far_base_dbl_R"] == (pytest.approx(5.485), 23.77)
    assert set(ct.POINT_HELP) == set(ct.POINTS)


def test_boxes_and_in_or_out_lines_are_in():
    x0, x1, y0, y1 = ct.box("deuce")
    assert (x0, x1, y0, y1) == (pytest.approx(-4.115), 0.025, pytest.approx(11.885), pytest.approx(18.285))
    pts = np.array([[-2.0, 15.0], [-4.115, 18.285], [0.02, 12.0], [0.03, 12.0], [-2.0, 18.30], [-4.2, 15.0],
                    [2.0, 15.0]])
    assert ct.is_in(pts, "deuce").tolist() == [True, True, True, False, False, False, False]
    assert ct.is_in(np.array([[2.0, 15.0], [-0.02, 15.0], [-0.03, 15.0]]), "ad").tolist() == [True, True, False]


def test_box_coordinates_round_trip_and_wide_is_away_from_the_centre():
    for side in ct.SIDES:
        xy = np.array([[-1.3, 14.2], [2.2, 17.0]])
        assert np.allclose(ct.from_box(ct.to_box(xy, side), side), xy)
    assert ct.to_box(np.array([-4.0, 12.0]), "deuce")[0, 0] == pytest.approx(4.0)
    assert ct.target_xy("wide", "deuce")[0] < ct.target_xy("T", "deuce")[0] < 0
    assert ct.target_xy("wide", "ad")[0] > ct.target_xy("T", "ad")[0] > 0
    assert ct.is_in(np.array([ct.target_xy(t, s) for t in ct.TARGETS for s in ["deuce"]]), "deuce").all()


def test_close_to_line_uses_the_sd_along_each_edge():
    xy = np.array([[-2.0, 18.2], [-2.0, 15.0]])
    assert ct.close_to_line(xy, np.array([[0.05, 0.05], [0.05, 0.05]]), "deuce").tolist() == [True, False]
    with pytest.raises(ValueError):
        ct.box("middle")
