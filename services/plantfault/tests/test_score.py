"""The scorer and the verdict, including its edges. Owner: aryan."""

from __future__ import annotations

import numpy as np
import pytest

from plantfault import baselines as B
from plantfault import params as P
from plantfault import score as S


def _run(dk, name, run, arrays):
    primary, gains = dk.arrays()
    return S.score_run(B.to_sheet(name, run, dk.coach["deck_id"], dk.trial_ids, arrays), primary, gains,
                       dk.trial_ids, b=300)


def test_the_oracle_scores_100_and_beats_rules_and_random(full) -> None:
    primary, gains = full.arrays()
    o = _run(full, "oracle", "1", B.oracle_coach(primary, gains))
    r = _run(full, "random", "1", B.random_coach(primary, gains, 1))
    rules = _run(full, "rules", "1", B.rules_coach(full.coach))
    assert o.headline == 100.0 and o.mean_regret_pts == 0.0 and o.prediction_mae_pts == 0.0
    assert o.headline > rules.headline > r.headline + 20
    assert r.headline_ci[0] < r.headline < r.headline_ci[1]


def test_parts_are_each_between_0_and_1(small) -> None:
    primary, gains = small.arrays()
    named, fix, pred, _ = B.random_coach(primary, gains, 3)
    parts = S.trial_parts(primary, gains, named, fix, pred)
    assert parts.shape == (60, 3) and parts.min() >= 0 and parts.max() <= 1


def _fake(coach, run, h, n=50, deck_id="d"):
    return S.RunScore(coach=coach, run=run, deck_id=deck_id, n=n, headline=h, headline_ci=[h, h],
                      naming_accuracy=0, naming_ci=[0, 0], fix_quality=0, mean_regret_pts=0, prediction_mae_pts=0,
                      calibration_slope=None, brier=0, bootstrap_gap=3.0, scores=np.full(n, h / 100))


def test_verdict_edges() -> None:
    v = S.verdict([_fake("a", "1", 60), _fake("a", "2", 64), _fake("b", "1", 66), _fake("b", "2", 66)])
    assert v.gap_method == "observed" and v.gap == 4.0 and v.spread == 4.0 and v.verdict == "KILL"  # equal: KILL
    v = S.verdict([_fake("a", "1", 60), _fake("a", "2", 64), _fake("b", "1", 66.1), _fake("b", "2", 66.1)])
    assert v.verdict == "PASS" and v.best == "b"
    v = S.verdict([_fake("a", "1", 60), _fake("b", "1", 62)])
    assert v.gap_method == "bootstrap" and v.gap == 3.0 and v.verdict == "KILL"
    v = S.verdict([_fake("a", "1", 60), _fake("b", "1", 64)])
    assert v.verdict == "PASS" and v.to_json()["label"] == P.MOCK
    with pytest.raises(P.PlantError, match="two different coaches"):
        S.verdict([_fake("a", "1", 60), _fake("a", "2", 61)])


def test_two_runs_of_one_noisy_coach_are_close_and_the_field_passes(full) -> None:
    primary, gains = full.arrays()
    r1 = _run(full, "k", "1", B.noisy_oracle(primary, gains, 0.5, 1))
    r2 = _run(full, "k", "2", B.noisy_oracle(primary, gains, 0.5, 2))
    assert abs(r1.headline - r2.headline) < r1.bootstrap_gap
    rr = _run(full, "random", "1", B.random_coach(primary, gains, 1))
    v = S.verdict([r1, r2, rr])
    assert v.verdict == "PASS" and v.strict == "PASS" and v.best == "k"
