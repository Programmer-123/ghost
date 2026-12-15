"""Tests for the coaches, the protocol, its verdict rule and its reports. Owner: aryan."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from teachloop import coach
from teachloop.demonstrators import Person, demonstrate, draw_person, expert
from teachloop.episode import check, unlabelled
from teachloop.experiment import PASS_BAR, rng_for, run, run_person, scaled, table, verdict
from teachloop.learner import eval_starts
from teachloop.params import Params

P = Params()
TINY = replace(P, learner=replace(P.learner, eval_starts=40))


@pytest.mark.parametrize("fault", P.population.faults)
def test_the_coach_ranks_a_single_planted_habit_first(fault):
    d = demonstrate(Person("x", 0.5, 0.02, {fault: 1.0}), 30, np.random.default_rng(4), P)
    assert coach.rank(coach.measure(d, P), P)[0][0] == fault


def test_an_expert_measures_as_habit_free():
    sev = coach.severities(coach.measure(demonstrate(expert(), 30, np.random.default_rng(4), P), P), P.coach)
    assert max(sev.values()) < 0.2


def test_plans():
    f = coach.measure(demonstrate(Person("x", 0.5, 0.02, {"stops_short": 1.0}), 20, np.random.default_rng(1), P), P)
    assert coach.plan("practice", f, P).cue is None
    assert coach.plan("kcl", f, P).cue == "all"
    g = coach.plan("ghost", f, P)
    assert g.cue == "stops_short" and g.forecast is not None and g.interval[0] < g.forecast < g.interval[1]
    with pytest.raises(ValueError):
        coach.plan("shouting", f, P)
    assert coach.should_switch("stops_short", f, f, P)  # nothing moved: switch
    assert not coach.should_switch("stops_short", f, {**f, "stops_short": 0.0}, P)


def test_verdict_edges():
    assert verdict(PASS_BAR) == "PASS" and verdict(25.0) == "PASS"
    assert verdict(9.99) == "UNCLEAR" and verdict(0.01) == "UNCLEAR"
    assert verdict(0.0) == "KILL" and verdict(-5.0) == "KILL"


def test_the_same_seed_gives_the_same_report_and_episodes():
    a, la = run([5], 1, 20, TINY)
    b, lb = run([5], 1, 20, TINY)
    assert a == b and la.lines == lb.lines
    c, _ = run([6], 1, 20, TINY)
    assert c != a


def test_a_run_report_is_labelled_report_only_and_its_episodes_are_valid():
    report, log = run([1], 1, 20, TINY)
    assert report["report_only"] is True
    assert unlabelled(report) == []
    assert check(log.lines) == 6  # three people, a seal and a result each
    ghost_seal = next(e for e in log.lines if e["kind"] == "seal" and "ghost" in e["who"])
    assert ghost_seal["forecast"]["label"] == "MOCK" and ghost_seal["instruction"] is not None
    assert "verdict" in report["studies"][0] and "teachloop run" in table(report)


def _paired_effect(cue_scale: float, people: int = 6) -> float:
    """Mean of (ghost gain - practice gain) for the same people with the same block-1 streams."""
    world = scaled(TINY, cue_scale)
    starts = eval_starts(world)
    diffs = []
    for i in range(people):
        key = (42, i)
        person = draw_person(f"p{i}", rng_for(*key, 0), replace(world.population, severity_low=0.8))
        g = run_person(person, "ghost", key, 20, world, starts).gain
        p = run_person(person, "practice", key, 20, world, starts).gain
        diffs.append(g - p)
    return float(np.mean(diffs))


def test_coached_beats_practice_when_cues_work_and_ties_when_they_do_nothing():
    big = _paired_effect(1.5)
    zero = _paired_effect(0.0)
    assert big >= 20.0, big
    assert abs(zero) <= 8.0, zero
