"""The repo's gate and chooser as the engine calls them. Owner: aryan."""

from __future__ import annotations

import copy

import pytest

from model import store
from onboarding import simulate
from onboarding.engine import GATE_DECIDE, GATE_VERDICTS, Engine, gate_from, make_setup
from onboarding.plan import PlanError, needed_right


@pytest.fixture(scope="module")
def setup():
    _, d1, d2 = simulate.player_days(0, per_block=12)
    return make_setup(d1, d2, shuffles=100)


def test_the_gate_on_mock_rows_is_decide_after_its_label_check(setup):
    eng = Engine(setup)
    tr, ev = eng._fit(frozenset(setup.blocks[:3]), setup.shuffles)
    mock = gate_from(ev, tr)
    assert mock.route == GATE_VERDICTS and "MOCK" in mock.decide_why
    real = copy.deepcopy(ev)
    real["label"] = store.REAL  # in memory only: the same numbers as if they were real swings
    measured = gate_from(real, tr)
    assert measured.route == GATE_DECIDE
    assert measured.passes == mock.passes == store.decide(store.held_out_summary(real, tr))[0]


def test_the_held_out_day_must_be_another_session(setup):
    _, d1, _ = simulate.player_days(0, per_block=12)
    with pytest.raises(PlanError):
        make_setup(d1, d1)


def test_trials_are_five_ball_runs_of_the_held_out_fault_blocks(setup):
    assert {t.condition for t in setup.trials} == {"late", "early", "open", "closed"}
    assert all(len(t.rows) == 5 and {r["block"] for r in t.rows} == {t.condition} for t in setup.trials)
    assert needed_right(12) == 9 and needed_right(8) == 6


def test_steps_are_cached_and_decide_stops_early(setup):
    eng = Engine(setup)
    a = eng.step(setup.blocks[:2], gate=False, trials="decide")
    b = eng.step(list(reversed(setup.blocks[:2])), gate=False, trials="none")
    assert a is b and eng.fits == 1
    assert a.direction(len(setup.trials)) is not None
    # the time split O6 prints: one point fit, no M1 rerun, one chooser search per trial asked
    assert eng.calls == {"fit_and_gate": 1, "m1_reruns": 0, "chooser": int(a.asked.sum())}
    assert all(v >= 0.0 for v in eng.seconds.values()) and eng.seconds["chooser"] > 0.0
