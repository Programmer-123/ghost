"""Bootstrap intervals, M3's block band and a small replay on the repo's synthetic session (O4). Owner: aryan."""

from __future__ import annotations

import math

import numpy as np

from onboarding.bayes import MC
from onboarding.boot import NEVER, Boot, count_interval, first_n, m2_draws, mae_draws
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


def test_m3_band_resamples_whole_blocks():
    err = np.array([[0.1, 0.2], [0.1, 0.2], [0.3, 0.4]])
    member = np.array([[1.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    counts = np.array([[2.0, 0.0], [0.0, 2.0], [1.0, 1.0]])
    got = mae_draws(err, member, counts)
    assert np.allclose(got[0], [0.1, 0.2]) and np.allclose(got[1], [0.3, 0.4])
    assert np.allclose(got[2], err.mean(axis=0))


def test_the_replay_on_the_repo_synthetic_session_is_mock_and_prints_four_policies():  # O4, small
    setup = synthetic_setup(per_block=6, shuffles=20)
    res = replay(setup, ("both",), Boot(trials=200, blocks=100, gate=0), mc=MC(designs=2, outer=4, inner=64, now=1024))
    text = render(res, setup.label)
    assert setup.label == res["notes"]["label"] == "MOCK"
    assert all(s["label"] == "MOCK" and s["report_only"] for s in res["curves"]["both"].values())
    assert all(f"   {p} " in text for p in POLICIES)
    assert " ".join(text.split()).count(" ".join(CONFOUND.split())) >= 3
    assert all(len(ln) <= 120 for ln in text.splitlines())


def test_metrics_needs_a_held_out_day(capsys):
    assert metrics_main(["--session", "2026-12-05-data1"]) == 2
    assert "held-out day" in capsys.readouterr().err


def test_a_zero_width_interval_is_marked_as_such():
    from onboarding.metrics import ZERO_WIDTH, fmt_interval

    assert fmt_interval([36, 36]) == f"36 to 36, {ZERO_WIDTH}" and fmt_interval(["never", "never"]).endswith(ZERO_WIDTH)
    assert fmt_interval([36, 55]) == "36 to 55" and ZERO_WIDTH not in fmt_interval([36, "never"])
    assert fmt_interval([36, 36], short=True) == "36 to 36*" and fmt_interval([18, 36], short=True) == "18 to 36"
