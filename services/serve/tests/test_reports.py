"""The reports: aim map, effort ladder, the pre-registered miss finder and the landing check. Owner: aryan."""

from __future__ import annotations

import numpy as np
import pytest

from serve import court as ct
from serve import labels as lb
from serve import mock
from serve import reports as rp
from serve import swing as sw


def _row(sid, typ, target, xy, in_out, **m):
    return {"serve_id": sid, "type": typ, "target": target, "landing_x_m": xy[0] if xy else None,
            "landing_y_m": xy[1] if xy else None, "in_out": in_out, "missing": {}, **m}


def test_aim_map_bias_spread_and_in_rate():
    tgt = ct.target_xy("T", "deuce")
    offs = [(0.1, 0.2), (-0.1, 0.4), (0.0, 0.0), (0.2, 0.2)]
    rows = [_row(f"s{i}", "first", "T", (tgt[0] + dx, tgt[1] + dy), "in") for i, (dx, dy) in enumerate(offs)]
    rows.append(_row("s9", "first", "T", None, "net"))
    g = rp.aim_map({"side": "deuce", "rows": rows})["groups"][0]
    assert g["n_landed"] == 4 and g["n"] == 5 and g["in"] == 4 and g["in_rate"] == 0.8
    assert g["bias_depth_m"] == pytest.approx(0.2) and g["bias_side_m"] == pytest.approx(-0.05)  # deuce: +x is T-wards
    assert g["spread"]["sd_long_m"] >= g["spread"]["sd_short_m"] > 0
    lo, hi = rp.wilson(4, 5)
    assert g["in_rate_95"] == [round(lo, 3), round(hi, 3)]


def test_effort_ladder_orders_types_by_effort(small):
    steps = rp.effort_ladder(small["table"])["steps"]
    assert [s["type"] for s in steps] == list(ct.EFFORT_ORDER)
    speeds = [s["peak_arm_speed_dps"]["mean"] for s in steps]
    assert speeds == sorted(speeds)  # MOCK: flat out is the fastest by construction
    assert all(s["scatter_rms_m"] is None or s["scatter_rms_m"] > 0 for s in steps)


def test_cohen_d_bootstrap_and_detectable_effect():
    a, b = np.array([1.0, 2.0, 3.0, 4.0]), np.array([3.0, 4.0, 5.0, 6.0])
    assert rp.cohen_d(a, b) == pytest.approx(-2.0 / np.std(a, ddof=1))
    lo, hi = rp.boot_d(a, b, n_boot=500, seed=1)
    assert lo < rp.cohen_d(a, b) < hi
    assert rp.boot_d(a, b, 500, 1) == rp.boot_d(a, b, 500, 1)
    assert rp.detectable_d(40, 40) == pytest.approx(0.626, abs=0.002)
    assert rp.detectable_d(48, 32) == pytest.approx(0.639, abs=0.002)
    assert rp.detectable_d(1, 40) is None


def test_pass_rule_is_pre_registered():
    assert rp.D_BAR == 0.5
    assert rp.pass_rule([0.7]) == lb.REPORT
    assert rp.pass_rule([0.5, 0.5]) == lb.PASS and rp.pass_rule([-0.6, -0.9]) == lb.PASS
    assert rp.pass_rule([0.6, -0.6]) == lb.FAIL and rp.pass_rule([0.6, 0.49]) == lb.FAIL
    assert rp.pass_rule([0.6, None]) == lb.FAIL


def test_miss_finder_one_day_reports_two_days_judge():
    day1 = {"session": "d1", "measures": list(sw.MEASURES), "rows": mock.quick_rows(300, seed=1)}
    day2 = {"session": "d2", "measures": list(sw.MEASURES), "rows": mock.quick_rows(300, seed=2)}
    one = rp.miss_finder([day1], n_boot=200)
    assert {m["verdict"] for m in one["measures"]} == {lb.REPORT}
    two = rp.miss_finder([day1, day2], n_boot=200)
    v = {m["measure"]: m for m in two["measures"]}
    assert v[mock.PLANT_MEASURE]["days"][0]["d"] < 0 and v[mock.PLANT_MEASURE]["days"][1]["d"] < 0
    for m in sw.MEASURES:
        days = [d["d"] for d in v[m]["days"]]
        assert v[m]["verdict"] == rp.pass_rule(days) and v[m]["separates"] == (v[m]["verdict"] == lb.PASS)
    assert two["detectable_d_planned_PREDICTED"]["80 serves, 60% in"] == pytest.approx(0.639, abs=0.002)


def test_miss_finder_needs_three_in_each_group():
    rows = [{"in_out": "in", "toss_side_m": 0.1}] * 5 + [{"in_out": "out", "toss_side_m": 0.3}] * 2
    sep = rp.separation(rows, "toss_side_m")
    assert sep["d"] is None and "fewer than 3" in sep["why_empty"]


def test_landing_check_counts_within_20cm_and_applies_the_bar():
    side = "deuce"
    rows, tape = [], []
    for i in range(20):
        truth = ct.from_box(np.array([[1.0 + 0.1 * i, 4.0]]), side)[0]
        err = 0.05 if i < 18 else 0.35
        rows.append(_row(f"s{i}", "first", "T", (truth[0], truth[1] + err), "in",
                         landing_cov=[[0.01, 0.0], [0.0, 0.01]]))
        tape.append({"serve_id": f"s{i}", "from_centre_m": 1.0 + 0.1 * i, "from_service_line_m": 6.40 - 4.0})
    rep = rp.landing_check({"side": side, "rows": rows}, tape)
    assert rep["within"] == 18 and rep["verdict"] == lb.PASS and rep["in_95_ellipse"] == "18 of 20"
    rows[17]["landing_y_m"] += 0.3
    assert rp.landing_check({"side": side, "rows": rows}, tape)["verdict"] == lb.FAIL
    assert rp.landing_check({"side": side, "rows": rows}, tape[:10])["verdict"] == lb.REPORT
    rep = rp.landing_check({"side": side, "rows": rows}, tape[:3] + [{"serve_id": "zz", "x_m": 0, "y_m": 0}])
    assert rep["unknown_serve_ids"] == ["zz"]


def test_mock_landing_check_runs(small):
    rep = rp.landing_check(small["table"], small["s"].tape)
    assert rep["n_scored"] == len(small["s"].tape) and rep["verdict"] == lb.REPORT
