"""Tests for cues.simulate: seeded, MOCK-scaled, and small fast versions of C1, C3 and C5. Owner: aryan."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from model.synthetic import BASE

from cues import simulate as sm
from cues.library import target


def _run(policy, thetas, seed=5, n=60, world=sm.WORLD):
    return sm.run(world, policy, thetas, np.random.default_rng(seed), n)


def test_the_same_seed_gives_the_same_run_and_scales_come_from_model_synthetic():
    th = sm.draw_thetas(sm.WORLD, 10, np.random.default_rng(0))
    a, b = _run("thompson", th), _run("thompson", th)
    assert np.array_equal(a.picks, b.picks) and np.array_equal(a.responses, b.responses)
    for f, s in zip(a.fixes, a.scale):
        assert s == BASE[target(f)[0]][1]
    assert np.all(np.abs(a.scale_hat / a.scale - 1) < 1.0)
    assert (np.diff(a.regret, axis=1) >= -1e-12).all()


def test_responses_carry_the_planted_effect_in_the_fixs_direction():
    th = np.tile([1.0, 0.0, 0.0, -1.0], (400, 1))
    r = _run("fixed", th, n=8, world=replace(sm.WORLD, block_response_sd=0.0))
    z = r.responses / r.scale[:, None]
    by_cue = [z[r.picks == j].mean() for j in range(4)]
    assert abs(by_cue[0] - 1.0) < 0.1 and abs(by_cue[3] + 1.0) < 0.1 and abs(by_cue[1]) < 0.1


def test_small_c1_thompson_has_less_regret_than_the_fixed_order():
    th = sm.draw_thetas(sm.WORLD, 60, np.random.default_rng(11))
    ratio = _run("thompson", th).regret[:, -1] / _run("fixed", th).regret[:, -1]
    assert np.median(ratio) < 0.8


def test_small_c3_null_world_rarely_claims_a_best_cue():
    null = replace(sm.WORLD, equal=True)
    th = sm.draw_thetas(null, 60, np.random.default_rng(12))
    assert np.allclose(np.ptp(th, axis=1), 0.0)
    r = _run("thompson", th, world=null)
    assert (r.p_best[:, 1:].max(axis=2) > 0.8).any(axis=1).mean() <= 0.35


def test_small_c5_a_strongly_backfiring_cue_is_dropped():
    th, _ = sm.thetas_where(sm.WORLD, 40, np.random.default_rng(13), "backfire", 1.0)
    r = _run("thompson", th, n=30)
    worst = th.argmin(axis=1)
    assert (r.p_best[np.arange(40), 30, worst] < 0.05).mean() >= 0.6
    assert (th.min(axis=1) <= -1.0).all()


def test_rejection_sampling_keeps_only_the_asked_players():
    th, drawn = sm.thetas_where(sm.WORLD, 30, np.random.default_rng(14), "gap", 1.0)
    assert len(th) == 30 and drawn >= 30 and (sm.gap(th) >= 1.0).all()


def test_simulated_cues_become_mock_log_rows_with_the_same_responses():
    th = sm.draw_thetas(sm.WORLD, 3, np.random.default_rng(15))
    r = _run("thompson", th, n=12)
    rows = sm.to_rows(r, 1)
    assert len(rows) == 12 and all(x.label == "MOCK" for x in rows)
    assert np.allclose([x.response for x in rows], r.responses[1])
    assert np.allclose([x.propensity for x in rows], r.props[1])
    assert [x.block for x in rows[:6]] == ["B01"] * 5 + ["B02"]
