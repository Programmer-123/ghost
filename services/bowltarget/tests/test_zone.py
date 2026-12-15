"""Judging: shotq's verdict rule on length and line, which way a miss went, never a hit when unsure. Owner: aryan."""

from __future__ import annotations

import pytest

from bowltarget import targets as tg
from bowltarget import zone

GOOD_OFF = tg.BlockTarget("g", 6.0, 8.0, 0.10, 0.40, "right")
MIDDLE_LEFT = tg.BlockTarget("m", 0.4, 2.0, -0.11, 0.11, "left")


def row(length, off, sd_len=0.05, sd_line=0.01, batter="right", block="g", did="d1"):
    return {"delivery_id": did, "block": block, "length_m": length, "off_m": off,
            "pitch_x_m": None if off is None else -off, "sd_y_m": sd_len, "sd_x_m": sd_line, "batter": batter}


def test_the_verdict_rule_is_shotqs():
    assert zone.verdict(0.2, 0.1) == "pass" and zone.verdict(0.1, 0.1) == "pass"
    assert zone.verdict(-0.2, 0.1) == "fail" and zone.verdict(-0.1, 0.1) == "fail"
    assert zone.verdict(0.05, 0.1) == "unsure" and zone.verdict(-0.05, 0.1) == "unsure"


@pytest.mark.parametrize("length, off, want, ways", [
    (7.0, 0.25, zone.IN, []),
    (4.5, 0.25, zone.MISS, ["full"]),
    (9.5, 0.25, zone.MISS, ["short"]),
    (7.0, 0.70, zone.MISS, ["wide_off"]),
    (7.0, -0.30, zone.MISS, ["down_leg"]),
    (7.0, 0.0, zone.MISS, ["leg_side"]),
    (9.5, 0.70, zone.MISS, ["short", "wide_off"]),
    (7.95, 0.25, zone.UNSURE, []),
    (7.0, 0.105, zone.UNSURE, []),
])
def test_in_miss_and_too_close_to_call(length, off, want, ways):
    j = zone.judge(row(length, off), GOOD_OFF)
    assert j.zone == want and j.directions == ways


def test_off_side_of_a_zone_on_the_stumps_is_not_wide_of_off():
    leg = tg.BlockTarget("l", 6.0, 8.0, -0.20, 0.0, "right")
    assert zone.judge(row(7.0, 0.05), leg).directions == ["off_side"]
    assert zone.judge(row(7.0, 0.30), leg).directions == ["wide_off"]


def test_too_close_to_call_is_never_counted_in():
    js = [zone.judge(row(7.95, 0.25, did="a"), GOOD_OFF), zone.judge(row(7.0, 0.25, did="b"), GOOD_OFF)]
    t = zone.tally(js)
    assert (t["in"], t["unsure"], t["judged"]) == (1, 1, 2)


def test_more_uncertainty_turns_a_hit_into_too_close_to_call():
    assert zone.judge(row(7.8, 0.25, sd_len=0.05), GOOD_OFF).zone == zone.IN
    assert zone.judge(row(7.8, 0.25, sd_len=0.15), GOOD_OFF).zone == zone.UNSURE


def test_no_pitching_point_is_never_judged():
    r = row(None, None)
    r["missing"] = {"length_m": "no pitching point: a full toss (did not pitch)"}
    j = zone.judge(r, GOOD_OFF)
    assert j.zone == zone.NO_PITCH and "full toss" in j.why
    assert zone.tally([j]) == {"in": 0, "miss": 0, "unsure": 0, "no_pitch": 1, "judged": 0, "ways": {}}


def test_a_left_hand_batter_flips_the_off_side():
    assert zone.judge(row(1.2, 0.05, batter="left", block="m"), MIDDLE_LEFT).zone == zone.IN
    assert zone.judge(row(1.2, 0.3, batter="left", block="m"), MIDDLE_LEFT).directions == ["wide_off"]


def test_a_row_for_another_batter_is_refused():
    with pytest.raises(ValueError, match="left-hand batter"):
        zone.judge(row(7.0, 0.25, batter="right"), MIDDLE_LEFT)


def test_tally_counts_each_way_in_order():
    rows = [row(4.0, 0.25, did="a"), row(9.5, 0.7, did="b"), row(9.6, 0.25, did="c"), row(7.0, 0.25, did="d")]
    t = zone.tally(zone.judge_block(rows, GOOD_OFF))
    assert t["ways"] == {"full": 1, "short": 2, "wide_off": 1} and t["miss"] == 3 and t["in"] == 1
