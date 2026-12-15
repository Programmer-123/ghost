"""Fast versions of validate's label and reel checks (the full ones are python -m shotq.validate). Owner: aryan."""

from __future__ import annotations

from shotq import mock
from shotq import validate as v


def test_label_checks_small():
    rows = {r["id"]: r for r in v.check_labels(0, 3)}
    assert rows["L1"]["verdict"] == "PASS" and rows["L2"]["verdict"] == "PASS"
    assert rows["L4"]["verdict"] == "PASS" and rows["L3c"]["verdict"] == "REPORT"
    assert all(r["label"] == "MOCK" for r in rows.values())


def test_reel_pick_checks_small():
    rows = {r["id"]: r for r in v.check_reel_picks(0, 10)}
    assert rows["R1"]["verdict"] == "PASS"
    assert rows["R2a"]["verdict"] == "PASS" and rows["R2b"]["verdict"] == "PASS"


def test_bars_are_the_pre_registered_ones():
    assert (v.BAR_L1_WRONG, v.BAR_L2_FLIP, v.BAR_C1_POWER, v.BAR_C2_NULL, v.BAR_R1_RIGHT, v.BAR_R2_OVERLAP) == \
        (0.05, 0.02, 0.80, 0.05, 0.95, 3.0)
    assert (v.N_SHOTS, v.PLANT_D) == (150, 1.0)


def test_calibration_check_small():
    rows = {r["id"]: r for r in v.check_calibration(0, 3)}
    assert set(rows) == {"L6a", "L6b", "L6c", "L6d", "L6e"} and all(r["label"] == "MOCK" for r in rows.values())
    ref, before, after, _ = rows["L6a"]["value"]
    assert after <= before and "not pre-registered" in rows["L6a"]["what"]
    assert rows["L6b"]["verdict"] == "PASS"
    scales = rows["L6e"]["value"]  # at x0.5, x1, x2, x3: image across, image along, map across, map along
    assert all(x >= 1.0 for level in scales for x in level)
    assert scales[3][1] > scales[1][1] and scales[3][0] > scales[1][0]  # 20 marks: noisy, but x3 tops x1


def test_l6_bars_and_settings_are_the_ones_committed_before_its_first_run():
    assert (v.BAR_L6A_RECOVERED, v.CAL_NOISE, v.CAL_RISING, v.CAL_LEVELS) == (0.75, 2.0, (1.0, 2.0, 3.0),
                                                                              (0.5, 1.0, 2.0, 3.0))
    assert (v.CAL_MARKS, v.CAL_FLOOR_POINTS, v.CAL_SESSION_BASE, v.CAL_TEST_BASE) == (20, 4, 50_000, 60_000)
    assert mock.PART_SHARES == {"fit": 0.5, "time": 0.2, "registration": 0.1, "map": 0.2}
    assert (mock.MARK_SD_M, mock.MAD_TO_SD) == (0.01, 0.6745)


def test_the_simulated_court_test_finds_the_real_noise_and_never_goes_below_1():
    big = mock.courttest(0, 2.0, 4000, 4000)
    assert 1.9 <= big["image_scale"][1] <= 2.2 and 1.9 <= big["map_scale"][1] <= 2.3
    small = mock.courttest(0, 0.5, 4000, 4000)
    assert small["image_scale"][1] == 1.0 and small["map_scale"][1] == 1.0
    assert mock.courttest(1, 1.0, 20, 0)["map_scale"] is None


def test_bounce_noise_scale_moves_the_bounce_noise_only():
    a, b = mock.make(3, 30, 2), mock.make(3, 30, 2, bounce_noise_scale=2.0)
    assert [r["wall_y_m"] for r in a["rows"]] == [r["wall_y_m"] for r in b["rows"]]
    assert a["truth"] == b["truth"]
    for x, y, t in zip(a["bounces"]["bounces"], b["bounces"]["bounces"], range(30)):
        assert x["unc_y_m"] == y["unc_y_m"] and x["parts_cm"] == y["parts_cm"]
    assert mock.make(3, 30, 2, bounce_noise_scale=1.0)["bounces"] == a["bounces"]
