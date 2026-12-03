"""Bootstrap intervals, the sensor ladder and a small replay on the repo's synthetic session (O4). Owner: aryan."""

from __future__ import annotations

import math

import numpy as np

from onboarding import ladder
from onboarding.bayes import MC
from onboarding.boot import NEVER, Boot, count_interval, difference_interval, first_n, m2_draws
from onboarding.metrics import main as metrics_main
from onboarding.metrics import synthetic_setup
from onboarding.plan import CONFOUND
from onboarding.policies import POLICIES
from onboarding.replay import render, replay


def test_first_n_and_never():
    assert first_n([False, None, True, True], [10, 20, 30, 40]) == 30
    assert math.isinf(first_n([False, None], [10, 20]))


def test_count_intervals_are_order_statistics_and_keep_never():
    lo, hi = count_interval(np.array([36.0] * 90 + [NEVER] * 10))
    assert lo == 36.0 and math.isinf(hi)


def test_m2_draws_follow_each_resampled_share():
    right = np.array([[False] * 4, [True, True, True, False]])
    idx = np.array([[0, 1, 2, 3], [0, 0, 1, 1], [3, 3, 3, 3]])
    d = m2_draws(right, [10, 20], idx, bar=0.7)
    assert list(d[:2]) == [20.0, 20.0] and math.isinf(d[2])


def test_differences_of_counts_with_never():
    lo, hi, both = difference_interval(np.array([50.0, NEVER, NEVER, 40.0]), np.array([30.0, 30.0, NEVER, 40.0]))
    assert (lo, both) == (0.0, 1) and math.isinf(hi)


def _summary(m2: object, label: str = "MOCK") -> dict:
    mae = {c: {"value": 0.1, "interval": [0.09, 0.11], "unit": "m", "label": label} for c in ("wall_y_m", "wall_x_m")}
    return {"label": label, "order": ["a", "b"], "features": ["x"], "m1": {"value": 20, "interval": [20, 20]},
            "m2": {"value": m2, "interval": [m2, m2], "cap": 1.0}, "m3_final": {"n": 40, "mae_m": mae}}


def test_the_ladder_computes_no_difference_from_never():
    idx = np.zeros((50, 4), dtype=int) + np.arange(4)
    member, counts = np.eye(2).repeat(2, axis=1), np.ones((30, 2))
    err = {s: np.full((4, 2), 0.1) for s in ("camera", "both")}
    rights = {"camera": np.zeros((2, 4), bool), "both": np.ones((2, 4), bool)}
    lad = ladder.build({"camera": _summary("never"), "both": _summary(20)}, rights, [20, 40], idx, err, member,
                       counts, ("wall_y_m", "wall_x_m"))
    assert lad["saving"]["value"] == "never" and not lad["saving"]["computed"]
    assert any("never: M2 is never for camera" in ln for ln in ladder.render(lad, "as played"))
    rights["camera"] = np.array([[False] * 4, [True] * 4])
    lad = ladder.build({"camera": _summary(40), "both": _summary(20)}, rights, [20, 40], idx, err, member, counts,
                       ("wall_y_m", "wall_x_m"))
    assert lad["saving"]["computed"] and lad["saving"]["value"] == 20 and lad["saving"]["interval"] == [20, 20]


def test_the_replay_on_the_repo_synthetic_session_is_mock_and_prints_four_policies():  # O4, small
    setup = synthetic_setup(per_block=6, shuffles=20)
    res = replay(setup, ("both",), Boot(trials=200, blocks=100, gate=0), mc=MC(designs=2, outer=4, inner=64, now=1024))
    text = render(res, setup.label)
    assert setup.label == res["notes"]["label"] == "MOCK"
    assert all(s["label"] == "MOCK" and s["report_only"] for s in res["curves"]["both"].values())
    assert all(f"   {p} " in text for p in POLICIES)
    assert text.count(CONFOUND) >= 3


def test_metrics_needs_a_held_out_day(capsys):
    assert metrics_main(["--session", "2026-12-05-data1"]) == 2
    assert "held-out day" in capsys.readouterr().err
