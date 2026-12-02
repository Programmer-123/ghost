"""reference.compare: your hits beside the template, CANNOT MEASURE when a side can't say, and the arm's trust."""

from __future__ import annotations

import json

import numpy as np
import pytest

from reference.compare import (ARM_FEATURES, CANNOT, MIN_YOURS, TRUST_CORRELATION, arm_trust, compare,
                               toward_reference)
from reference.template import build_template
from reference.tests.helpers import rows_with, swings_for


def normal(mean: float, sd: float, seed: int):
    rng = np.random.default_rng(seed)
    return lambda i, _: float(mean + sd * rng.standard_normal())


@pytest.fixture(scope="module")
def template():
    rows = rows_with(15, elbow_deg=normal(152.0, 2.0, 1), hand_vs_front_foot_m=normal(0.27, 0.02, 2))
    return build_template(rows, swings_for(rows))


def yours(n: int = 12, **columns):
    return rows_with(n, seed=40, player="player1", block="Normal-1", **columns)


def test_a_known_difference_is_measured_and_clear_of_zero(template):
    out = compare(yours(elbow_deg=normal(142.0, 2.0, 3)), template, "elbow_at_contact_deg")
    (f,) = out["features"]
    assert f["status"] == "measured" and f["source"] == "video" and f["unit"] == "deg"
    assert f["difference"]["value"] == pytest.approx(-10.0, abs=2.0)
    lo, hi = f["difference"]["range80"]
    assert lo < f["difference"]["value"] < hi < 0 and f["difference"]["clear_of_zero"]
    assert f["position"] == "below the band"
    assert f["you"]["n"] == 12 and f["reference"]["n"] == 15 and f["reference"]["shown_as"] == "REFERENCE"


def test_the_same_spread_sits_inside_the_band(template):
    out = compare(yours(elbow_deg=normal(152.0, 2.0, 4)), template, "elbow_at_contact_deg")
    (f,) = out["features"]
    assert f["position"] == "inside the band" and not f["difference"]["clear_of_zero"]


def test_every_feature_is_given_or_said_why_not(template):
    out = compare(yours(), template, you_skeletons=swings_for(yours()))
    by_name = {f["feature"]: f for f in out["features"]}
    assert len(by_name) == 12
    assert by_name["forearm_roll_range_150ms_deg"]["status"] == CANNOT  # no watch samples on either side
    assert "watch's own samples" in by_name["forearm_roll_range_150ms_deg"]["why"]
    for name in ("speed_launch_mps", "elbow_top_deg", "shoulder_turn_top_deg", "wrist_ext_at_contact_deg"):
        assert by_name[name]["status"] == "measured", name


def test_too_few_of_your_hits_cannot_be_measured(template):
    (f,) = compare(yours(MIN_YOURS - 1), template, "speed_launch_mps")["features"]
    assert f["status"] == CANNOT and f"{MIN_YOURS - 1} of your clean hits" in f["why"]
    (f,) = compare(yours(), template, "elbow_top_deg")["features"]  # your skeletons weren't given
    assert f["status"] == CANNOT and "0 of your clean hits" in f["why"]


def test_a_template_without_the_feature_cannot_be_measured():
    tpl = build_template(rows_with(15))  # no skeletons: no skeleton features
    (f,) = compare(yours(), tpl, "shoulder_turn_top_deg", you_skeletons=swings_for(yours()))["features"]
    assert f["status"] == CANNOT and "0 of the clean reference hits" in f["why"]


def test_arm_measurements_carry_the_virtual_watchs_verdict(template, tmp_path):
    results = tmp_path / "results.json"
    results.write_text(json.dumps({"c3": {"virtual_watch": {"label": "MEASURED", "median_correlation": 0.5}}}))
    out = compare(yours(), template, results_path=results)
    assert out["arm_trust"]["trusted"] is False
    for f in out["features"]:
        if f["feature"] in ARM_FEATURES:
            assert f["trusted"] is False and "not trusted" in f["trust_why"]
        else:
            assert "trusted" not in f
    (speed,) = compare(yours(), template, "speed_launch_mps", results_path=results)["features"]
    assert "trusted" not in speed


def test_arm_trust_reads_the_virtual_watch_check(tmp_path):
    path = tmp_path / "results.json"
    assert arm_trust(path)["trusted"] is None  # no results file yet

    def with_entry(entry):
        path.write_text(json.dumps({"c3": {"virtual_watch": entry}}), encoding="utf-8")
        return arm_trust(path)

    assert with_entry({"label": "MOCK", "median_correlation": 0.95})["trusted"] is None
    assert with_entry({"label": "MEASURED", "median_correlation": None})["trusted"] is None
    assert with_entry({"label": "MEASURED", "median_correlation": TRUST_CORRELATION - 0.01})["trusted"] is False
    good = with_entry({"label": "MEASURED", "median_correlation": 0.88})
    assert good["trusted"] is True and good["median_correlation"] == 0.88
    path.write_text("{", encoding="utf-8")
    assert arm_trust(path)["trusted"] is None


def test_a_reference_hit_in_your_list_is_ignored(template):
    mine = yours()
    out = compare(mine + rows_with(15), template, "speed_launch_mps")
    assert out["your_clean_hits"] == 12 and out["features"][0]["you"]["n"] == 12


def test_mock_on_either_side_makes_the_difference_mock(template):
    out = compare(yours(), template, "speed_launch_mps", you_label="MOCK")
    assert out["label"] == "MOCK" and out["features"][0]["difference"]["label"] == "MOCK"
    assert compare(yours(), template, "speed_launch_mps")["features"][0]["difference"]["label"] == "MEASURED"


def test_an_unknown_feature_is_refused(template):
    with pytest.raises(ValueError, match="unknown feature"):
        compare(yours(), template, "racket_speed")


def test_toward_the_reference_or_away(template):
    behind = yours(hand_vs_front_foot_m=normal(0.12, 0.02, 5))
    toward = toward_reference("contact_forward", behind, template)
    assert toward["verdict"] == "toward" and toward["shown_only"] and toward["feature"] == "hand_vs_front_foot_m"
    assert toward_reference("contact_back", behind, template)["verdict"] == "away"
    lo, hi = toward["band"]
    short = toward_reference("contact_forward", behind, template, size=0.05)
    inside = toward_reference("contact_forward", behind, template, size=(lo + hi) / 2 - toward["your_median"])
    past = toward_reference("contact_forward", behind, template, size=0.5)
    assert (short["lands"], inside["lands"], past["lands"]) == ("short of the band", "inside the band", "past the band")
    ahead = yours(hand_vs_front_foot_m=normal(0.45, 0.02, 6))
    assert toward_reference("contact_back", ahead, template)["verdict"] == "toward"


def test_toward_says_neither_when_it_cannot_say(template):
    level = yours(hand_vs_front_foot_m=normal(0.27, 0.01, 7))
    assert toward_reference("contact_forward", level, template)["verdict"] == "neither"  # already inside
    cock = toward_reference("hold_wrist_cock", yours(), template)
    assert cock["verdict"] == "neither" and cock["feature"] is None
    few = toward_reference("contact_forward", yours(3), template)
    assert few["verdict"] == "neither" and "3 of your clean hits" in few["why"]
    with pytest.raises(ValueError, match="unknown fix"):
        toward_reference("swing_harder", yours(), template)
