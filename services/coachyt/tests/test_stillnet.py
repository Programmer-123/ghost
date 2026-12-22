"""The network on single stills, and what it reads from pictures. Everything here is MOCK. Owner: aryan."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from coachyt import eyes, methods_still, score, signals, stillnet
from coachyt.pack import AT

N = len(signals.COLUMNS)
KNEE = signals.AT_COL["knee:hitting"]


def _made_up(n: int, seed: int, in_picture: bool = False) -> tuple[dict, np.ndarray]:
    """Questions about the knee. The body shows the answer in one still of four; with `in_picture` the knee's
    description shows it, and the skeleton says nothing."""
    rng = np.random.default_rng(seed)
    fault, tells, way = rng.integers(0, 2, n), rng.integers(0, 4, n), rng.choice((-1, 1), n)
    body, ask = rng.normal(0, 1, (n, 4, N)).astype(np.float32), np.zeros((n, 3, N), np.float32)
    ask[:, 0, KNEE], ask[:, 1, KNEE] = 1, 2 * way  # the usual body is right, the fault is two spreads away
    say, i = np.full((n, 4), -1), np.arange(n)
    say[i, tells] = fault
    shown = (2 * fault - 1) * way * 1.5
    data = {"body": body, "ask": ask, "about": np.ones((n, 5), np.float32), "clip": i}
    if in_picture:
        seen = rng.normal(0, 1, (n, 4, len(eyes.SPOTS), 6)).astype(np.float32)
        seen[i, tells, eyes.SPOTS.index("knee:hitting"), 0] += 2 * shown
        data["eyes"] = seen
    else:
        body[i, tells, KNEE] += shown
    body[i, tells, 5] += 6  # and something else about the body tells that this is the still to look at
    return data, say


@pytest.mark.parametrize("in_picture", [False, True])
def test_it_learns_which_still_to_trust_and_what_it_shows(in_picture):
    torch.set_num_threads(2)
    near = methods_still.near_spots()
    data, say = _made_up(1500, 0, in_picture)
    net = stillnet.fit(data, say, near, stillnet.Config(epochs=30), seed=1)
    test, truth = _made_up(500, 1, in_picture)
    lean, clear, plain = stillnet.answer(net, test)
    known = truth >= 0
    assert score.auc(clear.ravel(), known.ravel().astype(int)) > 0.9
    assert score.auc(lean[known], truth[known]) > (0.85 if in_picture else 0.9)
    if in_picture:
        assert abs(score.auc(plain[known], truth[known]) - 0.5) < 0.1  # the skeleton alone cannot know


def test_turning_the_question_round_flips_the_lean_and_keeps_the_chance_of_being_clear():
    data, say = _made_up(300, 2, True)
    net = stillnet.fit(data, say, methods_still.near_spots(), stillnet.Config(epochs=2), seed=0)
    a = stillnet.answer(net, data)
    turned = data | {"ask": data["ask"][:, [0, 2, 1]]}
    b = stillnet.answer(net, turned)
    assert np.allclose(a[0], -b[0], atol=1e-4) and np.allclose(a[1], b[1], atol=1e-5)
    nothing = stillnet.answer(net, data | {"ask": np.zeros_like(data["ask"])})
    assert np.allclose(nothing[0], 0, atol=1e-5)  # no measurement named: no lean, whatever the clip looks like


def test_missing_joints_and_missing_pictures_do_no_harm():
    data, say = _made_up(200, 3, True)
    data["body"][:, :, KNEE], data["eyes"][50:] = np.nan, np.nan
    net = stillnet.fit(data, say, methods_still.near_spots(), stillnet.Config(epochs=1), seed=0)
    lean, clear, plain = stillnet.answer(net, data)
    assert np.isfinite(lean).all() and np.isfinite(clear).all() and (plain == 0).all()


def test_the_hitting_side_comes_first_for_both_hands():
    right, left = eyes.order(False), eyes.order(True)
    assert sorted(right) == sorted(left) == list(range(len(eyes.SPOTS)))
    wrist, past = eyes.SPOTS.index("wrist:hitting"), eyes.SPOTS.index("past_0.7:hitting")
    assert right[wrist] == 2 + AT[16] and left[wrist] == 2 + AT[15]
    assert right[past] == 2 + len(AT) + 2 and left[past] == 2 + len(AT)
    assert eyes.order(None) == right


def test_the_racket_is_looked_for_past_the_wrist():
    p = np.zeros((len(AT), 2))
    p[AT[13]], p[AT[15]] = (0, 0), (1, 0)
    p[AT[14]], p[AT[16]] = (0, 0), (0, 2)
    assert np.allclose(eyes.past_wrists(p), [(1.7, 0), (2.6, 0), (0, 3.4), (0, 5.2)])


def test_the_closest_filmed_frame_is_used_and_none_when_there_is_no_skeleton():
    mask = np.zeros(150, bool)
    mask[[18, 57]] = True
    assert eyes.frame_of(mask, 0) == 18 and eyes.frame_of(mask, 1) == 57 and eyes.frame_of(mask, 3) is None


def test_each_measurement_looks_at_its_own_joints():
    near = methods_still.near_spots()
    of = {c: {eyes.SPOTS[k] for k in np.flatnonzero(near[i])} for i, c in enumerate(signals.COLUMNS)}
    assert of["knee:other"] == {"hip:other", "knee:other", "ankle:other"}
    assert {"wrist:hitting", "elbow:hitting", "past_0.7:hitting"} <= of["wrist_bend:hitting"]
    assert not any(s.endswith("other") for s in of["wrist_bend:hitting"]) and (near.sum(1) > 0).all()


def test_the_squeeze_learns_from_training_clips_only():
    rng = np.random.default_rng(0)
    seen = rng.normal(0, 1, (60, 4, len(eyes.SPOTS), 12)).astype(np.float16)
    a = methods_still.squeeze(seen, np.arange(40), np.arange(60), depth=5)
    seen[40:] *= 9
    b = methods_still.squeeze(seen, np.arange(40), np.arange(60), depth=5)
    assert a.shape == (60, 4, len(eyes.SPOTS), 5) and np.allclose(a[:40], b[:40]) and not np.allclose(a[40:], b[40:])
