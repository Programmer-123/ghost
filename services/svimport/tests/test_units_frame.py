"""Units and the court frame: mph and km/h to m/s, SwingVision's frame to Ghost's, and the copies of serve's
court numbers and fixpolicy's gate agree with their sources' text (neither is imported). Owner: aryan."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from svimport import columns as cols
from svimport import court, gate
from svimport import table as tb
from svimport.tests.conftest import write_csv_export

SERVICES = Path(__file__).resolve().parents[2]
HEAD = ["Player", "Stroke", "Type", "Result", "Speed (MPH)", "Bounce (x)", "Bounce (y)", "Hit Side", "Hit Zone"]


def test_mph_and_kmh_go_to_mps_and_keep_their_source(tmp_path):
    p = write_csv_export(tmp_path / "a.csv", HEAD, [["Me", "Serve", "first_serve", "In", 100, -2, 16, "near",
                                                      "deuce"]])
    s = tb.read_export(p, "P00", cols.load()).shots[0]
    assert s["speed_mps"] == pytest.approx(44.704) and s["speed_src_value"] == 100 and s["speed_src_unit"] == "mph"
    head = [h if h != "Speed (MPH)" else "Speed (KM/H)" for h in HEAD]
    p = write_csv_export(tmp_path / "b.csv", head, [["Me", "Forehand", "in_play", "In", 90, 0, 20, "near", "ad"]])
    s = tb.read_export(p, "P00", cols.load()).shots[0]
    assert s["speed_mps"] == pytest.approx(25.0) and s["speed_src_unit"] == "km/h"


def test_near_end_is_the_same_frame_and_far_end_turns_round(tmp_path):
    rows = [["Me", "Forehand", "in_play", "In", 60, 1.5, 20.0, "near", "deuce"],
            ["Me", "Forehand", "in_play", "In", 60, 1.5, 3.77, "far", "deuce"]]
    near, far = tb.read_export(write_csv_export(tmp_path / "c.csv", HEAD, rows), "P00", cols.load()).shots
    assert (near["court_x_m"], near["court_y_m"]) == (1.5, 20.0)
    assert (near["landing_x_m"], near["landing_y_m"]) == (1.5, 20.0)
    assert (far["court_x_m"], far["court_y_m"]) == (1.5, 3.77)
    assert far["landing_x_m"] == -1.5 and far["landing_y_m"] == pytest.approx(20.0)
    assert near["landing_depth_m"] == pytest.approx(20.0 - court.NET_Y_M, abs=1e-4)


def test_serve_box_coordinates_follow_serves_wide_sign():
    # deuce box is x < 0 in the hitter frame; wide is -x there, so side_m is positive towards the sideline
    assert court.box_coords(-3.5, 17.0, "deuce") == pytest.approx((3.5, 17.0 - court.NET_Y_M))
    assert court.box_coords(3.5, 17.0, "ad") == pytest.approx((3.5, 17.0 - court.NET_Y_M))
    assert court.box_coords(0.2, 15.0, "deuce")[0] == pytest.approx(-0.2)


def test_frame_options_in_the_map():
    assert court.to_camera(2.0, 5.0, {"flip_x": True, "scale_to_m": 1.0, "y_offset_m": 0.1}) == (-2.0, 5.1)
    assert court.to_camera(None, 5.0, {}) == (None, None)
    assert court.to_hitter(1.0, 2.0, "far") == (-1.0, pytest.approx(court.LENGTH_M - 2.0))


def _assigns(path: Path) -> dict[str, str]:
    out = {}
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            out[node.targets[0].id] = ast.unparse(node.value)
    return out


def _funcs(path: Path) -> dict[str, str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return {n.name: ast.unparse(n) for n in tree.body if isinstance(n, ast.FunctionDef)}


def test_court_numbers_are_serves():
    theirs, ours = _assigns(SERVICES / "serve" / "court.py"), _assigns(SERVICES / "svimport" / "court.py")
    for name in ("LENGTH_M", "DOUBLES_WIDTH_M", "SINGLES_WIDTH_M", "NET_Y_M", "SERVICE_FROM_NET_M", "BOX_WIDTH_M"):
        assert ours[name] == theirs[name], name
    assert "return -1.0 if" in _funcs(SERVICES / "serve" / "court.py")["wide_sign"]
    assert court.wide_sign("deuce") == -1.0 and court.wide_sign("ad") == 1.0


def test_gate_is_fixpolicys():
    theirs, ours = _assigns(SERVICES / "fixpolicy" / "stats.py"), _assigns(SERVICES / "svimport" / "gate.py")
    for name in ("GATE_K", "MAX_NEEDED"):
        assert ours[name] == theirs[name], name
    for f in ("per_group_needed", "cohens_d"):
        assert _funcs(SERVICES / "svimport" / "gate.py")[f] == _funcs(SERVICES / "fixpolicy" / "stats.py")[f], f
    assert gate.per_group_needed(0.5) == 63 == gate.SMALL_N and gate.per_group_needed(1.0) == 16


def test_effect_sizes_and_the_call():
    assert gate.cohens_h(0.5, 0.5) == 0.0 and gate.cohens_h(0.9, 0.5) > 0.9
    lo, hi = gate.wilson(8, 10)
    assert 0.44 < lo < 0.5 and 0.94 < hi < 0.97
    assert gate.compare(20, 20, 1.0)["called"] and not gate.compare(15, 20, 1.0)["called"]
    assert not gate.compare(10**6, 10**6, 0.0)["called"]
