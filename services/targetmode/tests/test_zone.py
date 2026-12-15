"""The zone judged from shotq's labels: shotq's verdicts on its box, its own arithmetic on others. Owner: aryan.

MOCK: the two-block MOCK session (targetmode/mock.py), labelled by shotq for real per block.
"""

from __future__ import annotations

import pytest

from targetmode import mock, zone
from targetmode.targets import BlockTarget, parse_entry


def _target(block: str) -> BlockTarget:
    return parse_entry(block, mock.TARGETS[block], block)


def test_shotq_arithmetic_gives_shotqs_own_margins_on_its_box(block_labels):
    labels = block_labels["deep"]
    t = _target("deep")
    n = 0
    for s in labels["shots"]:
        mine = zone.recompute(s, t, labels["rule"])
        if not mine:
            continue
        n += 1
        parts = {c["name"]: c for c in s["components"]}
        for k in ("height", "aim"):
            assert mine[k]["margin_m"] == pytest.approx(parts[k]["margin_m"], abs=1e-3), (s["hit_id"], k)
            assert mine[k]["verdict"] == parts[k]["verdict"], (s["hit_id"], k)
    assert n == 20


def test_standard_box_counts_are_shotqs_good_bad_uncertain(block_labels):
    labels = block_labels["deep"]
    n = zone.tally(zone.judge_block(labels, _target("deep")))
    c = labels["counts"]
    assert (n["in"], n["miss"], n["unsure"], n["no_wall"]) == (c["good"], c["bad"], c["uncertain"],
                                                              c["unlabelled"])
    assert (n["in"], n["with_wall"], n["unsure"]) == (10, 20, 1)
    assert n["ways"] == {"low": 7, "wide": 2}


def test_a_box_of_its_own_is_judged_again(block_labels):
    labels = block_labels["low"]
    t = _target("low")
    js = zone.judge_block(labels, t)
    n = zone.tally(js)
    assert (n["in"], n["miss"], n["unsure"], n["no_wall"]) == (4, 8, 1, 1)
    assert n["ways"] == {"high": 6, "wide": 2}
    # the same drives in shotq's bigger standard box: more of them count in
    wide = BlockTarget("low", t.x_m, t.y_m)
    assert zone.tally(zone.judge_block(labels, wide))["in"] > n["in"]
    assert next(j for j in js if j.zone == zone.NO_WALL).why


def test_never_counts_too_close_to_call_as_in(block_labels):
    js = zone.judge_block(block_labels["deep"], _target("deep"))
    unsure = [j for j in js if j.zone == zone.UNSURE]
    assert len(unsure) == 1 and unsure[0].directions == []


def test_labels_for_another_target_are_refused(block_labels):
    with pytest.raises(zone.ZoneError):
        zone.judge_block(block_labels["deep"], _target("low"))


def test_verdict_rule():
    assert zone.verdict(0.05, 0.04) == "pass" and zone.verdict(-0.05, 0.04) == "fail"
    assert zone.verdict(0.01, 0.04) == "unsure"
