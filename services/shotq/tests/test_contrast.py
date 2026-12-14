"""Tests for the contrast: d, its interval, held-out blocks, detectable d and a small power check. Owner: aryan."""

from __future__ import annotations

import math

import numpy as np
from scipy.stats import norm

from shotq import contrast as ct
from shotq import mock
from shotq.rule import BAD, GOOD
from shotq.validate import label_mock


def test_cohens_d_against_a_hand_computation():
    a, b = np.array([1.0, 2.0, 3.0, 4.0]), np.array([0.0, 1.0, 2.0])
    sp = math.sqrt((3 * np.var(a, ddof=1) + 2 * np.var(b, ddof=1)) / 5)
    assert math.isclose(ct.cohens_d(a, b), (2.5 - 1.0) / sp)
    assert math.isnan(ct.cohens_d(np.array([1.0]), b))


def test_bootstrap_interval_covers_the_truth_and_is_seeded():
    rng = np.random.default_rng(3)
    a, b = rng.normal(1.0, 1.0, 60), rng.normal(0.0, 1.0, 60)
    lo, hi = ct.boot_d(a, b, np.random.default_rng(1), 1000, 0.95)
    assert lo < ct.cohens_d(a, b) < hi and lo < 1.0 < hi
    assert (lo, hi) == ct.boot_d(a, b, np.random.default_rng(1), 1000, 0.95)


def test_detectable_d_and_the_16_over_d_squared_rule():
    n = ct.per_group_needed(1.0)
    assert n in (16, 17)  # 2 * (1.96 + 0.84)^2 = 15.7
    assert abs(ct.per_group_needed(0.5) - 63) <= 1
    d = ct.detectable_d(75, 75)
    assert math.isclose(d, (norm.ppf(0.975) + norm.ppf(0.8)) * math.sqrt(2 / 75))
    assert ct.detectable_d(1, 10) == float("inf")


def test_folds_use_real_blocks_when_three_hold_both_groups_else_runs_in_time_order():
    g = np.array([GOOD, BAD] * 6, object)
    blocks = ["B1"] * 4 + ["B2"] * 4 + ["B3"] * 4
    f, how = ct.folds_for(blocks, g)
    assert "session blocks" in how and list(f) == [0] * 4 + [1] * 4 + [2] * 4
    f, how = ct.folds_for(["one"] * 12, g)
    assert "time order" in how and sorted(set(f)) == [0, 1, 2] and list(f) == sorted(f)


def test_a_clear_difference_separates_with_held_out_agreement_and_noise_does_not():
    rng = np.random.default_rng(0)
    n = 120
    g = np.array([GOOD] * 40 + [BAD] * 80, object)
    rng.shuffle(g)
    blocks = [f"B{i // 30}" for i in range(n)]
    big = rng.normal(0, 1, n) + 1.5 * (g == GOOD)
    flat = rng.normal(0, 1, n)
    ci = ct.ContrastInput(g, blocks, np.arange(n, dtype=float), np.full(n, np.nan),
                          {"elbow_deg": big, "stance_deg": flat})
    rep = ct.contrast(ci, seed=1, n_boot=800, measures=("elbow_deg", "stance_deg"))
    by = {m["measure"]: m for m in rep["measures"]}
    assert by["elbow_deg"]["verdict"] == ct.SEPARATES and by["elbow_deg"]["d"] > 0
    assert by["elbow_deg"]["held_out"]["passes"]
    assert by["stance_deg"]["verdict"] == ct.NO_CLEAR
    assert rep["ci_level"] == 1 - 0.05 / 2 and rep["status"] == "ok"


def test_too_few_shots_is_not_enough_data_and_missing_columns_say_so():
    g = np.array([GOOD] * 3 + [BAD] * 20, object)
    ci = ct.ContrastInput(g, ["B1"] * 23, np.arange(23.0), np.full(23, np.nan), {"elbow_deg": np.zeros(23)})
    rep = ct.contrast(ci, n_boot=100)
    assert rep["status"] == ct.NOT_ENOUGH
    by = {m["measure"]: m for m in rep["measures"]}
    assert by["elbow_deg"]["verdict"] == ct.NOT_ENOUGH
    assert by["peak_rot_dps"]["why"] == "not in the hit table"


def test_confounder_warning_when_good_shots_come_late():
    n = 60
    g = np.array([BAD] * 30 + [GOOD] * 30, object)
    ci = ct.ContrastInput(g, ["B1"] * n, np.arange(float(n)), np.arange(float(n)), {})
    rep = ct.contrast(ci, n_boot=50, measures=())
    assert rep["confounders"]["warnings"] and rep["confounders"]["place_in_session"]["d"] > 0.5


def test_small_power_and_null_check_on_mock_sessions():
    """A fast version of validate C1 and C2 (12 seeds each, fewer resamples): the bars there are on 200 seeds."""
    hit = false = 0
    for s in range(12):
        m = mock.make(500 + s, 150, 5, plant="shoulder_turn_deg", d=1.0)
        labs, infos, _ = label_mock(m)
        rep = ct.contrast(ct.build_input(labs, infos), seed=s, n_boot=600)
        row = next(r for r in rep["measures"] if r["measure"] == "shoulder_turn_deg")
        hit += row["verdict"] == ct.SEPARATES and row["d"] > 0
        m0 = mock.make(900 + s, 150, 5)
        labs0, infos0, _ = label_mock(m0)
        rep0 = ct.contrast(ct.build_input(labs0, infos0), seed=s, n_boot=600)
        false += sum(r["verdict"] == ct.SEPARATES for r in rep0["measures"])
    assert hit >= 8  # about 0.8 of 12
    assert false <= 4  # 84 measure tests with no link


def test_same_seed_same_report():
    m = mock.make(5, 150, 5, plant="elbow_deg")
    labs, infos, _ = label_mock(m)
    a = ct.contrast(ct.build_input(labs, infos), seed=2, n_boot=200)
    b = ct.contrast(ct.build_input(labs, infos), seed=2, n_boot=200)
    assert a == b
