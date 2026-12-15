"""Tests for the pushing physics, the simulated people and the behaviour-cloning robot. Owner: aryan."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from teachloop.demonstrators import Person, demonstrate, draw_person, expert, give_cue, practise
from teachloop.learner import success_rate, train
from teachloop.params import Params
from teachloop.task import Batch, step, success

P = Params()
SMALL = replace(P, learner=replace(P.learner, eval_starts=40))


def one(px: float, py: float, theta: float = 0.0) -> Batch:
    return Batch(pusher=np.array([[px, py]]), box=np.array([[0.0, 0.0, theta]]), motion=np.zeros((1, 3)))


def push(b: Batch, v: tuple[float, float], n: int) -> Batch:
    for _ in range(n):
        b = step(b, np.array([v]), P.task)
    return b


def test_a_centre_push_slides_the_box_straight():
    b = push(one(-0.07, 0.0), (0.1, 0.0), 20)
    assert b.box[0, 0] > 0.05
    assert abs(b.box[0, 1]) < 1e-9 and abs(b.box[0, 2]) < 1e-9


def test_an_off_centre_push_turns_the_box_the_right_way():
    b = push(one(-0.07, 0.03), (0.1, 0.0), 20)  # pushing above the middle turns the box clockwise
    assert b.box[0, 2] < -0.05
    b = push(one(-0.07, -0.03), (0.1, 0.0), 20)
    assert b.box[0, 2] > 0.05


def test_no_contact_no_motion_and_sliding_dies_away():
    b = push(one(-0.2, 0.0), (0.0, 0.1), 10)
    assert np.allclose(b.box, 0.0)
    b = push(one(-0.07, 0.0), (0.3, 0.0), 5)
    x_stop = b.box[0, 0]
    b = push(b, (0.0, 0.0), 40)
    assert b.box[0, 0] > x_stop  # it slides on after the pusher stops
    assert np.linalg.norm(b.motion) < 1e-6  # and then comes to rest


def test_the_pusher_never_ends_inside_the_box():
    b = push(one(-0.07, 0.01), (0.4, 0.05), 30)
    q = np.abs(b.pusher[0] - b.box[0, :2])
    assert not (q < P.task.half_size).all()


def test_success_uses_both_tolerances():
    g = np.array(P.task.goal)
    boxes = np.array([g, g + [0.02, 0, 0], g + [0.04, 0, 0], g + [0, 0, 0.2]])
    assert success(boxes, P.task).tolist() == [True, True, False, False]


def test_the_expert_succeeds_and_habits_hurt():
    rng = np.random.default_rng(3)
    assert success(demonstrate(expert(), 40, rng, P).final_box, P.task).mean() >= 0.95
    bad = Person("x", 0.5, 0.02, {"stops_short": 1.0})
    assert success(demonstrate(bad, 40, rng, P).final_box, P.task).mean() <= 0.2


def test_people_practise_and_respond_to_cues():
    p = Person("x", 0.5, 0.03, {"off_centre": 0.8})
    later = practise(p, 50, P.population)
    assert later.noise < p.noise and later.habits["off_centre"] < 0.8
    pop = replace(P.population, cue_sd=0.0)
    right = give_cue(p, "off_centre", np.random.default_rng(0), pop)
    wrong = give_cue(p, "jerky", np.random.default_rng(0), pop)
    assert right.habits["off_centre"] == 0.8 * (1 - pop.cue_mean)
    assert wrong.habits["off_centre"] == 0.8 * (1 - pop.wrong_cue)
    a = draw_person("a", np.random.default_rng(5), P.population)
    assert a == draw_person("a", np.random.default_rng(5), P.population)
    assert 1 <= len(a.habits) <= 2


def test_the_robot_learns_from_an_expert_and_copies_a_habit():
    good = train(demonstrate(expert(), 30, np.random.default_rng(1), SMALL), SMALL)
    assert success_rate(good, SMALL) >= 0.8
    bad = Person("x", 0.5, 0.02, {"stops_short": 1.0})
    copy = train(demonstrate(bad, 30, np.random.default_rng(1), SMALL), SMALL)
    assert success_rate(copy, SMALL) <= 0.2
