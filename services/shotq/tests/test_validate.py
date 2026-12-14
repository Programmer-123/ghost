"""Fast versions of validate's label and reel checks (the full ones are python -m shotq.validate). Owner: aryan."""

from __future__ import annotations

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
