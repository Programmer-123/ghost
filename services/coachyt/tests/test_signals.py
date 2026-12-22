"""Measurements over time, and the methods that aim at two target numbers. All bodies are MOCK. Owner: aryan."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from coachyt import features, fixture, lab, methods_aim, signals, vocab
from coachyt.pack import AT, MIRROR


def _body(frames: int = 60) -> tuple[np.ndarray, np.ndarray]:
    """A player standing still, y up, facing forward, whose right hand is raised."""
    x = np.zeros((150, len(AT), 3), np.float32)
    for j, k in AT.items():
        x[:, k] = np.array(fixture._BASE.get(j, fixture._BASE[fixture._NEAR.get(j, 0)])) * (1, -1, -1)
    x[:, AT[16], 1] += 0.5
    mask = np.zeros(150, bool)
    mask[:frames] = True
    x[~mask] = 0
    return x, mask


def test_the_hitting_hand_is_the_one_that_was_read_not_the_faster_one():
    x, mask = _body()
    x[:60, AT[15], 0] += np.sin(np.arange(60)) * 0.3  # the left hand waves about
    col, other = (signals.AT_COL[f"hand_height:{s}"] for s in signals.SIDES)
    right = signals.over_time(x, mask, left=False)
    assert right[5, col] > right[5, other] + 0.3 and np.isnan(right[100]).all()
    assert signals.left_faster(x, mask)
    assert np.allclose(signals.over_time(x, mask)[5, col], right[5, other], atol=1e-3)  # nobody said: the faster one
    left = signals.over_time(features.mirrored(x), mask, left=True)
    assert np.allclose(left[5], right[5], atol=1e-3, equal_nan=True)


def test_a_joint_that_is_out_of_the_picture_gives_no_number():
    x, mask = _body()
    seen = np.ones((150, len(AT)))
    seen[10:20, AT[28]] = 0.1  # the right foot
    s = signals.over_time(x, mask, left=False, seen=seen)
    lost = {c for c in signals.COLUMNS if np.isnan(s[12, signals.AT_COL[c]])}
    assert {"knee:hitting", "foot_forward:hitting", "stance_width"} <= lost
    assert not {"knee:other", "elbow:hitting", "head_down"} & lost and np.isfinite(s[25]).all()
    s = signals.over_time(x, mask, left=True, seen=seen)  # for a left-hander that is the other foot
    assert np.isnan(s[12, signals.AT_COL["knee:other"]]) and np.isfinite(s[12, signals.AT_COL["knee:hitting"]])


def test_every_measurement_names_its_joints():
    assert len(signals.NEEDS) == len(signals.COLUMNS)
    for c, at in zip(signals.COLUMNS, signals.NEEDS):
        assert at and max(at) < len(AT)
        if c.endswith(":hitting"):
            assert sorted(MIRROR[at]) == sorted(signals.NEEDS[signals.AT_COL[c.replace("hitting", "other")]]), c


def test_swapping_the_sides_twice_changes_nothing():
    lines = [["knee:hitting", "whole", 90, 150, 3], ["lean_side", "back", 0.3, 0.0, 1]]
    assert signals.other_side(lines)[0][0] == "knee:other" and signals.other_side(lines)[1] == lines[1]
    assert signals.other_side(signals.other_side(lines)) == lines


def test_the_two_numbers_say_which_way_and_whether_the_usual_body_is_near_the_fault():
    mid, wide = np.full(len(signals.COLUMNS), 100.0), np.full(len(signals.COLUMNS), 10.0)
    k, n = signals.AT_COL["knee:hitting"], len(signals.COLUMNS)
    low, high = signals.asked3([[["knee:hitting", "whole", 90, 130, 2]], [["knee:hitting", "whole", 130, 90, 2]]],
                               [(mid, wide)] * 2)
    assert low[k] == -1 and low[n + k] == 4 and low[2 * n + k] == pytest.approx(1.0)  # usual is nearer the fault
    assert np.allclose(high[[k, 2 * n + k]], -low[[k, 2 * n + k]]) and high[n + k] == low[n + k]


def _side(n: int = 90, seed: int = 0) -> lab.Side:
    """Rows whose knee is lower when they show the fault."""
    rng, c = np.random.default_rng(seed), len(signals.COLUMNS)
    y = rng.integers(0, 2, n)
    time = rng.normal(0, 1, (n, 150, c)).astype(np.float32) * 0.5 + rng.normal(0, 1, (n, 1, c))
    time[:, :, signals.AT_COL["knee:hitting"]] -= (2.0 * y)[:, None]
    lines3, lines2 = np.empty(n, object), np.empty(n, object)
    lines3[:] = [[["knee:hitting", "whole", -2.0, 0.0, 3]] for _ in range(n)]
    lines2[:] = [[["knee:hitting", "whole", -1]] for _ in range(n)]
    zero = np.zeros(n, int)
    full = {"time": time, "read": np.stack([signals.readings(t) for t in time]), "lines3": lines3, "lines2": lines2,
            "lines": lines2, "sport": zero, "family": zero, "fault": y, "clear": y, "own": np.ones(n, bool),
            "w": np.ones(n), "group": np.array([f"g{i // 3}" for i in range(n)])}
    return lab.Side(**{f.name: full.get(f.name, zero) for f in dataclasses.fields(lab.Side)})


def test_turning_the_question_round_turns_the_answer_round():
    train, test = _side(), _side(seed=1)
    turned = dataclasses.replace(test, lines3=test.lines3.copy(), lines2=test.lines2.copy())
    turned.lines3[:] = [[[c, m, r, f, s] for c, m, f, r, s in v] for v in test.lines3]
    turned.lines2[:] = [[[c, m, -d] for c, m, d in v] for v in test.lines2]
    lab.load_methods()
    for name in ("aim", "aim_near", "aim_both", "aim_odd", "aim_odd_each", "aim_odd_quiet"):
        f = lab.METHODS[name][0]
        a, b = (f(train, s, None, 0)["fault"][:, 1] for s in (test, turned))
        assert np.allclose(a + b, 1, atol=0.05), name  # exact but for the `extreme` reading
        assert a[test.clear == 1].mean() > a[test.clear == 0].mean() + 0.2, name


def test_a_surer_line_and_a_wider_gap_count_more():
    wide = np.ones(len(signals.COLUMNS))
    w = methods_aim.weights([["knee:hitting", "whole", 0, 1, 3], ["lean_side", "whole", 0, 1, 1]], wide)
    assert w.sum() == pytest.approx(1) and w[0] == pytest.approx(0.75)
    w = methods_aim.weights([["knee:hitting", "whole", 0, 2, 1], ["lean_side", "whole", 0, 1, 1]], wide)
    assert w[0] == pytest.approx(2 / 3)


def test_a_jab_is_thrown_with_the_lead_hand():
    assert vocab.front_hand("jab") and not vocab.front_hand("cross")
