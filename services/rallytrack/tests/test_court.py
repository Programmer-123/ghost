"""The court (SPEC 3.1, 3.2): serve's sizes mirrored, the boxes, lines in, target areas and margins. Owner: aryan."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pytest

from rallytrack import court as ct

SERVE_COURT = Path(__file__).resolve().parents[2] / "serve" / "court.py"


def test_the_sizes_mirror_serve_s_court_file():
    text = SERVE_COURT.read_text(encoding="utf-8")  # read as text: rallytrack never imports serve
    for name in ("LENGTH_M", "DOUBLES_WIDTH_M", "SINGLES_WIDTH_M", "SERVICE_FROM_NET_M", "NET_HEIGHT_CENTRE_M",
                 "CENTRE_LINE_HALF_M"):
        m = re.search(rf"^{name} = ([0-9.]+)", text, re.M)
        assert m and float(m.group(1)) == getattr(ct, name), name
    for name, (x, y) in ct.POINTS.items():
        assert f'"{name}"' in text
    assert ct.NET_Y_M == pytest.approx(11.885)
    assert ct.Y_NEAR_SERVICE == pytest.approx(5.485) and ct.Y_FAR_SERVICE == pytest.approx(18.285)


def test_all_four_boxes_and_their_coordinates():
    b = ct.BOXES
    assert set(b) == {"far_deuce", "far_ad", "near_deuce", "near_ad"}
    assert b["far_deuce"] == pytest.approx((-4.115, 0.025, 11.885, 18.285))
    assert b["far_ad"] == pytest.approx((-0.025, 4.115, 11.885, 18.285))
    assert b["near_deuce"] == pytest.approx((-0.025, 4.115, 5.485, 11.885))
    assert b["near_ad"] == pytest.approx((-4.115, 0.025, 5.485, 11.885))
    # a serve from the near end right of the centre goes to the far deuce box; from the far end left, near deuce
    assert ct.target_area(True, "near", 1.0).name == "far_deuce"
    assert ct.target_area(True, "near", -1.0).name == "far_ad"
    assert ct.target_area(True, "far", -1.0).name == "near_deuce"
    assert ct.target_area(True, "far", 1.0).name == "near_ad"
    assert ct.target_area(False, "near", 0.0).name == "far_half"
    assert ct.target_area(False, "far", 0.0).name == "near_half"
    with pytest.raises(ValueError):
        ct.target_area(False, "middle", 0.0)


def test_lines_are_in_and_margins_are_signed():
    a = ct.AREAS["far_half"]
    on_line = np.array([[ct.XS, 20.0], [0.0, ct.LENGTH_M]])
    assert ct.is_in(on_line, a).all()
    assert not ct.is_in(np.array([[ct.XS + 0.001, 20.0]]), a)[0]
    m = ct.margins(np.array([[ct.XS - 0.03, 20.0], [0.0, ct.LENGTH_M + 0.05]]), a)
    assert m[0, 0] == pytest.approx(0.03) and m[1, 1] == pytest.approx(-0.05)
    d, kind = ct.painted_edge_distance(np.array([[0.0, ct.NET_Y_M + 0.02]]), a)
    assert d[0] > 1.0  # the net edge is not a painted edge


def test_zones_halves_and_line_groups():
    assert ct.zone(5.0) == "near half" and ct.zone(15.0) == "far service boxes" and ct.zone(20.0) == "far back court"
    assert ct.hit_end(3.0) == "near" and ct.hit_end(20.0) == "far"
    a = ct.AREAS["far_half"]
    assert ct.line_group("side", a) == "sidelines"
    assert ct.line_group("depth", a) == "far depth lines"
    assert ct.line_group("depth", ct.AREAS["near_half"]) == "near depth lines"
