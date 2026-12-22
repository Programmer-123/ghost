"""Judging a serve against its zone: in, a miss and which way, too close to call (never in), no bounce marked.
Owner: aryan.

The serves here are made-up rows for the tests, not results."""

from __future__ import annotations

import inspect

import pytest

from serve import court as ct
from serve import targets as tg
from serve import zone as zn

WIDE = tg.Zone("wide", "deuce", 3.6, 5.4)  # across 3.10 to 4.10, depth 4.65 to 6.15


def _row(side_m=None, depth_m=None, sd=(0.05, 0.05), in_out="in", sid="s1"):
    return {"serve_id": sid, "landing_side_m": side_m, "landing_depth_m": depth_m, "landing_sd_x_m": sd[0],
            "landing_sd_y_m": sd[1], "in_out": in_out, "type": "first"}


def test_the_close_call_width_is_the_tables():
    assert zn.CLOSE_K == inspect.signature(ct.close_to_line).parameters["k"].default


def test_in_the_zone_needs_both_axes_clear_by_k_sd():
    assert zn.judge(_row(3.6, 5.4), WIDE).zone == zn.IN
    # 0.05 m inside the long edge with sd 0.05: within 2 sd, so too close to call, never in
    near = zn.judge(_row(3.6, 6.10), WIDE)
    assert near.zone == zn.UNSURE and near.directions == []
    # the same bounce with a smaller uncertainty is in
    assert zn.judge(_row(3.6, 6.10, sd=(0.01, 0.01)), WIDE).zone == zn.IN
    # a big uncertainty makes even the middle too close to call
    assert zn.judge(_row(3.6, 5.4, sd=(0.5, 0.5)), WIDE).zone == zn.UNSURE


@pytest.mark.parametrize("side_m, depth_m, ways", [
    (3.6, 6.5, ["long"]),
    (3.6, 3.0, ["short"]),
    (4.6, 5.4, ["wide"]),
    (2.0, 5.4, ["inside"]),
    (4.6, 7.0, ["long", "wide"]),
])
def test_a_miss_says_which_way(side_m, depth_m, ways):
    j = zn.judge(_row(side_m, depth_m), WIDE)
    assert j.zone == zn.MISS and j.directions == ways
    assert set(ways) <= set(zn.DIRECTIONS) and all(w in zn.DIRECTION_WORDS for w in ways)


def test_the_wrong_box_is_past_the_centre_line():
    t = tg.Zone("T", "deuce", 0.4, 5.4, 0.3, 0.5)
    assert zn.judge(_row(-0.3, 5.4, in_out="out"), t).directions == ["wrong_box"]
    assert zn.judge(_row(0.0, 5.4), t).directions == ["inside"]


def test_net_and_no_bounce():
    j = zn.judge(_row(in_out="net"), WIDE)
    assert j.zone == zn.MISS and j.directions == ["net"] and j.in_box is False
    nb = zn.judge(_row(in_out=None), WIDE)
    assert nb.zone == zn.NO_BOUNCE and nb.why == "no bounce marked"


def test_tally_counts_each_serve_once_and_each_way():
    rows = [_row(3.6, 5.4, sid="a"), _row(3.6, 6.10, sid="b"), _row(4.6, 7.0, in_out="out", sid="c"),
            _row(2.0, 5.4, sid="d"), _row(in_out="net", sid="e"), _row(in_out=None, sid="f")]
    n = zn.tally(zn.judge_rows(rows, WIDE))
    assert (n["in"], n["miss"], n["unsure"], n["no_bounce"], n["judged"]) == (1, 3, 1, 1, 5)
    assert sum(n["ways"].values()) == 4 and n["ways"]["long"] == 1 and n["ways"]["net"] == 1
    assert n["miss_in_box"] == 1  # only d: c was out and e in the net
