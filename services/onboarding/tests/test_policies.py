"""The four policies obey what a real session imposes. Owner: aryan."""

from __future__ import annotations

import numpy as np
import pytest

from onboarding import simulate
from onboarding.bayes import MC
from onboarding.engine import make_setup
from onboarding.policies import POLICIES, Planner, cards_from, deal, deal_all


@pytest.fixture(scope="module")
def cards_and_planner():
    _, d1, d2 = simulate.player_days(3, per_block=12)
    setup = make_setup(d1, d2, shuffles=10)
    return cards_from(setup.train), Planner(target=setup.target, mc=MC(designs=2, outer=4, inner=64, now=1024))


def test_warm_up_first_every_block_once_and_whole(cards_and_planner):
    cards, planner = cards_and_planner
    deals = deal_all(cards, planner, seed=0)
    assert set(deals) == set(POLICIES)
    for d in deals.values():
        assert d.order[0] == list(cards)[0]
        assert sorted(d.order) == sorted(cards)
    assert deals["fixed"].order == list(cards)


def test_the_same_seed_deals_the_same_order(cards_and_planner):
    cards, planner = cards_and_planner
    assert deal("random", cards, planner, 5).order == deal("random", cards, planner, 5).order
    assert deal("decision-focused", cards, planner, 2).order == deal("decision-focused", cards, planner, 2).order


def test_a_policy_never_sees_an_unplayed_blocks_hits(cards_and_planner):
    cards, planner = cards_and_planner
    played, rest = list(cards)[:2], list(cards)[2:]
    before = planner.scores("decision-focused", played, cards, rest, seed=1)[0]
    changed = dict(cards)
    victim = rest[0]
    changed[victim] = type(cards[victim])(victim, cards[victim].X + 50.0, cards[victim].Y - 3.0)
    after = planner.scores("decision-focused", played, changed, rest, seed=1)[0]
    assert before == after
    d_before = planner.scores("d-optimal", played, cards, rest, seed=1)[0]
    assert d_before == planner.scores("d-optimal", played, changed, rest, seed=1)[0]
    assert all(np.isfinite(v) for v in d_before.values())
