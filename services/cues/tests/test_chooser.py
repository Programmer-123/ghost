"""Tests for cues.chooser: the floor, the run cap and the logged chance of each pick. Owner: aryan."""

from __future__ import annotations

import numpy as np
import pytest

from cues import chooser as ch
from cues import model as md
from cues import simulate as sm
from cues.core import CuesError


def test_floor_and_cap_shape_the_chances():
    ok = ch.allowed(np.array([2, -1]), np.array([5, 0]), 4, 5)
    assert ok.tolist() == [[True, True, False, True], [True, True, True, True]]
    p = ch.thompson_chances(np.array([[0.0, 0.0, 1.0, 0.0], [0.7, 0.1, 0.1, 0.1]]), ok, 0.025)
    assert np.allclose(p.sum(axis=1), 1.0)
    assert p[0, 2] == 0.0 and np.allclose(p[0, [0, 1, 3]], 1 / 3)
    assert p[1].min() >= 0.025 and np.isclose(p[1, 0], 0.025 + 0.9 * 0.7)


def test_the_logged_chance_is_the_chance_of_the_pick():
    stats = md.empty_stats(500, 4)
    md.add(stats, np.zeros(500, int), np.full(500, 1.0))
    post = md.posterior(stats)
    last, run = np.zeros(500, int), np.ones(500, int)
    pick, prop, pb = ch.choose("thompson", post, 1, last, run, np.random.default_rng(0))
    p = ch.thompson_chances(pb, ch.allowed(last, run, 4, 5), 0.025)
    assert np.allclose(prop, p[np.arange(500), pick])
    e_pick, e_prop, _ = ch.choose("epsilon", post, 1, last, run, np.random.default_rng(0))
    assert set(np.round(e_prop, 6)) <= {round(0.1 / 4, 6), round(0.9 + 0.1 / 4, 6)}
    with pytest.raises(CuesError, match="policy"):
        ch.choose("random", post, 1, last, run, np.random.default_rng(0))


def test_no_cue_is_said_more_than_five_times_in_a_row_and_fixed_order_cycles():
    thetas = np.tile([2.0, 0.0, 0.0, 0.0], (30, 1))
    r = sm.run(sm.WORLD, "thompson", thetas, np.random.default_rng(1), 40)
    for row in r.picks:
        runs, n = [], 1
        for a, b in zip(row[:-1], row[1:]):
            n = n + 1 if a == b else 1
            runs.append(n)
        assert max(runs) <= ch.CHOOSER.max_run
    assert (r.picks == 0).mean() > 0.6  # the planted best is found and used
    f = sm.run(sm.WORLD, "fixed", thetas[:3], np.random.default_rng(1), 9)
    assert f.picks[0].tolist() == [0, 1, 2, 3, 0, 1, 2, 3, 0] and (f.props == 1).all()
