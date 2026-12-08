"""Tests for cues.offline: IPS and DR on known logs, the held-out leak check, and the court test. Owner: aryan."""

from __future__ import annotations

import numpy as np
import pytest

from cues import offline as off
from cues.core import CuesError


def _log(rng, players=400, rows=40, theta=(1.0, 0.0, 0.5, -0.5)):
    mu = np.array([0.1, 0.2, 0.3, 0.4])
    picks = np.array([rng.choice(4, size=rows, p=mu) for _ in range(players)])
    resp = np.asarray(theta)[picks] + rng.standard_normal(picks.shape)
    return picks, mu[picks], resp


def test_ips_and_dr_recover_a_known_policy_value():
    rng = np.random.default_rng(0)
    picks, props, resp = _log(rng)
    pi = np.array([0.25, 0.25, 0.25, 0.25])
    truth = 0.25
    q = off.cross_fit_q(picks, resp, 4)
    dr = off.estimate(off.dr_values(picks, props, resp, pi, q))
    ips = off.estimate(off.ips_values(picks, props, resp, pi))
    assert abs(dr.value - truth) < 0.05 and dr.low < truth < dr.high
    assert abs(ips.value - truth) < 0.1
    assert dr.high - dr.low < ips.high - ips.low


def test_dr_stays_right_with_a_wrong_reward_model():
    rng = np.random.default_rng(1)
    picks, props, resp = _log(rng)
    pi = np.array([1.0, 0.0, 0.0, 0.0])
    est = off.estimate(off.dr_values(picks, props, resp, pi, np.full((400, 4), 5.0)))
    assert abs(est.value - 1.0) < 0.15


def test_a_held_out_players_rows_never_move_its_own_reward_model():
    rng = np.random.default_rng(2)
    picks, _, resp = _log(rng, players=20)
    q0 = off.cross_fit_q(picks, resp, 4)
    for i in (0, 7, 19):
        bumped = resp.copy()
        bumped[i] += 100.0
        q1 = off.cross_fit_q(picks, bumped, 4)
        assert np.array_equal(q1[i], q0[i])
        assert not np.array_equal(q1, q0)  # the other folds' players do see it


def test_bad_logs_are_refused():
    picks = np.zeros((5, 3), int)
    with pytest.raises(CuesError, match="chance"):
        off.ips_values(picks, np.zeros((5, 3)), np.zeros((5, 3)), np.array([1.0, 0, 0, 0]))
    with pytest.raises(CuesError, match="add up"):
        off.ips_values(picks, np.ones((5, 3)), np.zeros((5, 3)), np.array([0.5, 0, 0, 0]))


def test_f_statistic_and_the_within_block_test():
    z = np.array([1.0, 1.2, 0.8, 3.0, 3.1, 2.9])
    cue = np.array([0, 0, 0, 1, 1, 1])
    assert np.isclose(off.f_statistic(z, cue), (6.0 / 1) / (0.10 / 4))
    rng = np.random.default_rng(3)
    block = np.repeat(np.arange(6), 10)
    cue = np.tile(np.repeat([0, 1], 5), 6)
    z = 1.5 * cue + rng.standard_normal(60)
    f, p = off.wording_test(z, cue, block, 199, rng)
    assert p < 0.05 and f > 10
    _, p_null = off.wording_test(rng.standard_normal(60), cue, block, 199, rng)
    assert p_null > 0.005
    dealt = off.deal_within_blocks(cue, block, rng)
    for b in range(6):
        assert sorted(dealt[block == b]) == sorted(cue[block == b])
    assert off.entering_rows(np.array([0, 0, 1, 2, 2, 2]), 2).tolist() == [True, True, False, True, True, True]
