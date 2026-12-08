"""Tests for cues.log: rows from a hit table, the response formula and the label gate. Owner: aryan."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from model import synthetic

from cues.core import MEASURED, MOCK, CuesError
from cues.library import cues_for
from cues.log import CueRow, Delivery, delivery_from_dict, response, rows_from_table, swing_scale

FIX = "turn_shoulders_more"


def _dl(hit_no, cue=0, block="normal", **kw):
    c = cues_for(FIX)[cue]
    return Delivery(player="player1", block=block, fix=FIX, cue_id=c.id, cue_hash=c.hash, delivery="voice",
                    hit_no=hit_no, propensity=0.5, policy="thompson", **kw)


@pytest.fixture(scope="module")
def table():
    return synthetic.session(seed=0)


def test_rows_use_the_last_and_next_usable_hits_inside_the_block(table):
    rows, status = rows_from_table(table, [_dl(8), _dl(14, cue=1)])
    assert [s["usable"] for s in status] == [True, True]
    by_no = {int(r["hit_no"]): r for r in table.rows}
    assert by_no[4]["clean"] is False  # model.synthetic makes hit 4 unclean, so it is skipped
    first = rows[0]
    assert first.label == MOCK and first.metric == "shoulder_turn_deg" and first.direction == 1
    assert np.isclose(first.before, np.mean([by_no[h]["shoulder_turn_deg"] for h in (5, 6, 7)]))
    assert np.isclose(first.after, np.mean([by_no[h]["shoulder_turn_deg"] for h in (8, 9, 10)]))
    assert np.isclose(first.response, first.after - first.before)
    assert first.outcome_before is not None and first.propensity == 0.5


def test_overlapping_windows_short_windows_and_changed_words_are_not_usable(table):
    rows, status = rows_from_table(table, [_dl(8), _dl(12), _dl(2, block="slow"), _dl(30, block="slow")])
    why = [s["why"] for s in status]
    assert [s["usable"] for s in status] == [True, False, False, True]
    assert "previous cue" in why[1] and "usable hits before" in why[2]
    bad = replace(_dl(8), cue_hash="000000000000")
    _, st = rows_from_table(table, [bad])
    assert not st[0]["usable"] and "wording changed" in st[0]["why"]


def test_a_blind_trial_table_is_refused(table):
    with pytest.raises(CuesError, match="blind trial"):
        rows_from_table(replace(table, rows=[dict(r, block="T01") for r in table.rows]), [_dl(8)])


@pytest.mark.parametrize("label", ["PREDICTED", "STATED", "ASSUMED", "CLAUDE", ""])
def test_only_measured_or_mock_rows_exist(label):
    kw = dict(player="p", session="s", block="b", fix=FIX, cue_id="x", cue_hash="y", delivery="voice",
              metric="shoulder_turn_deg", direction=1, k=3, before=1.0, after=2.0, hit_no=1)
    assert CueRow(label=MEASURED, **kw).response == 1.0
    with pytest.raises(CuesError, match="only measured or simulated"):
        CueRow(label=label, **kw)
    with pytest.raises(CuesError, match="delivery"):
        CueRow(label=MOCK, **{**kw, "delivery": "telepathy"})


def test_response_formula_and_swing_scale():
    assert response(10.0, 12.5, -1) == -2.5
    assert np.allclose(response(np.array([1.0, 2.0]), np.array([2.0, 1.0]), np.array([1, -1])), [1.0, 1.0])
    with pytest.raises(CuesError):
        response(1.0, 2.0, 0)
    assert np.isclose(swing_scale(np.array([1, 2, 3, 10, 12]), np.array(list("aaabb"))), np.sqrt(4 / 3))
    with pytest.raises(CuesError, match="two usable hits"):
        swing_scale(np.array([1.0]), np.array(["a"]))


def test_delivery_lines_need_every_field():
    with pytest.raises(CuesError, match="missing"):
        delivery_from_dict({"player": "player1"})
    d = delivery_from_dict({"player": "p", "block": "b", "fix": FIX, "cue_id": "c", "cue_hash": "h",
                            "delivery": "screen", "hit_no": "7"})
    assert d.hit_no == 7 and d.propensity is None


def test_an_unclean_hit_stretches_the_previous_after_window(table):
    by_no = {int(r["hit_no"]): r for r in table.rows}
    assert by_no[66]["block"] == "early" and by_no[66]["clean"] is False
    _, status = rows_from_table(table, [_dl(64, block="early"), _dl(70, block="early")])
    assert [s["usable"] for s in status] == [True, False]  # the first cue's after window is hits 64, 65 and 67
    _, status = rows_from_table(table, [_dl(64, block="early"), _dl(71, block="early")])
    assert [s["usable"] for s in status] == [True, True]
