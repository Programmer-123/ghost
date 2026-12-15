"""One placement: the margin rule for marks, the rules' words, margins and the input guards. Owner: aryan."""

from __future__ import annotations

import numpy as np
import pytest

from placement import court, rules
from placement.evaluate import PlacementError, evaluate, make, margins


def test_a_wide_view_from_behind_the_glass_passes_and_says_why():
    rep = evaluate(make("0.5x", from_forehand_m=3.2, behind_glass_m=3.0, height_m=2.2, pitch_deg=-14.0))
    assert rep["passes_all"] and rep["report_only"] and rep["label"] == "PREDICTED"
    assert rep["wall"]["solvable"] and rep["wall"]["n_in_frame"] == 6 and rep["wall"]["self_check"]
    assert rep["floor"]["solvable"] and rep["floor"]["n_in_frame"] >= 4
    assert rep["zone"]["all_in_view"] and rep["body"]["all_in_view"]
    assert 0 < rep["ball"]["px_at_target"] < 4.0 and rep["ball"]["verdict"] == "too small"
    assert rep["ball"]["step_px_per_frame"]["60"] == pytest.approx(4 * rep["ball"]["step_px_per_frame"]["240"],
                                                                     abs=0.2)


def test_a_mark_counts_only_20_px_inside_the_frame():
    pl = make("1x", from_forehand_m=3.2, from_front_m=8.0, height_m=1.2, yaw_deg=0.0, pitch_deg=0.0)
    rep = evaluate(pl)
    for name, m in rep["wall"]["marks"].items():
        assert m["in_frame"] == (m["inset_px"] is not None and m["inset_px"] >= 20.0), name
    rep10 = evaluate(pl, margin_px=10.0)
    assert rep10["wall"]["margin_px"] == pytest.approx(rep["wall"]["margin_px"] + 10.0, abs=0.11)


def test_margins_pick_the_second_mark_per_side_and_the_fourth_floor_point():
    ins = {"wall": np.array([[100.0, 50.0, -5.0, 300.0, 30.0, 10.0]]), "floor": np.array([[90.0, 80.0, 70.0, 60.0,
           50.0] + [-1.0] * 9]), "zone": np.array([[40.0, 45.0]]), "body": np.array([[200.0]])}
    mg = margins(ins, 20.0)
    assert mg["wall"][0] == pytest.approx(30.0 - 20.0)  # left: 100, 50 -> 50; right: 300, 30 -> 30
    assert mg["floor"][0] == pytest.approx(60.0 - 20.0)
    assert mg["zone"][0] == pytest.approx(20.0) and mg["body"][0] == pytest.approx(180.0)
    assert mg["all"][0] == pytest.approx(10.0)


def test_rules_words():
    assert rules.wall_missing(["tin_left", "service_left", "tin_right"]) == (
        "right side has 1 of the 2 front wall marks needed (tin_right)")
    assert rules.wall_solvable(["service_left", "out_left", "tin_right", "out_right"])
    assert "has 3" in rules.floor_missing(["front_left", "front_right", "t_point"])
    assert rules.floor_solvable(["front_left", "front_right", "t_point", "short_left"])
    assert "constraints" in rules.floor_missing(["front_right", "tin_right", "service_right"])
    assert set(rules.WALL_SIDES["left"]) | set(rules.WALL_SIDES["right"]) == set(court.WALL_POINTS)


def test_guards_on_a_placement():
    with pytest.raises(PlacementError, match="OR behind"):
        make("1x", from_forehand_m=1.0, from_front_m=9.0, behind_glass_m=1.0, height_m=1.5)
    with pytest.raises(PlacementError, match="OR behind"):
        make("1x", from_forehand_m=1.0, height_m=1.5)
    with pytest.raises(PlacementError, match="unknown lens"):
        make("2x", from_forehand_m=1.0, from_front_m=9.0, height_m=1.5)
    with pytest.raises(PlacementError, match="landscape"):
        make("1x", from_forehand_m=1.0, from_front_m=9.0, height_m=1.5, width=1080, height=1920)
    with pytest.raises(PlacementError, match="side walls"):
        make("1x", from_forehand_m=7.0, from_front_m=9.0, height_m=1.5)
    with pytest.raises(ValueError, match="hand"):
        make("1x", from_forehand_m=1.0, from_front_m=9.0, height_m=1.5, hand="both")
    left = make("1x", from_forehand_m=1.0, from_front_m=9.0, height_m=1.5, hand="left")
    assert left.x == pytest.approx(1.0) and left.from_forehand_m == pytest.approx(1.0)
