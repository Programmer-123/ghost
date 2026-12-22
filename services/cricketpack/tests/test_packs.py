"""The two cricket packs: they lint clean, keep the seed ids, show no cue, carry the ECB gate as a hard gate that
stops the retest loop, keep the 15 deg elbow rule as NO VERDICT, and block every legality or accusation wording.
Every number is MOCK or the pack's own. Owner: aryan."""

from __future__ import annotations

from datetime import date, timedelta

import pytest

from strike.kernel.guards import screen
from strike.kernel.ledger import LoadLedger
from strike.kernel.lint_v2 import lint_v2
from strike.kernel.style import applicable_rules

from cricketpack import legality, packs

BOWL = packs.pack("bowling")
BAT = packs.pack("batting")
DAY = date(2026, 12, 20)


def test_both_lint_clean_and_say_report_only() -> None:
    for p in (BOWL, BAT):
        assert lint_v2(p) == [] and p.version == 2 and p.status.startswith("REPORT ONLY")


def test_seed_ids_are_kept() -> None:
    assert set(BOWL.measure_ids) == {"hip_shoulder_sep_bfc", "counter_rotation", "front_knee_ffc_release",
                                     "com_speed_drop_ffc", "ffc_shock", "trunk_lat_flex_release", "arm_angle_ffc",
                                     "release_height", "release_speed", "deliveries"}
    assert {f.id for f in BOWL.faults} == {"mixed_action", "falling_away", "collapsing_knee", "early_arm",
                                           "landing_across"}
    assert {r.id for r in BOWL.rules} >= {"no_mixed_action", "firm_front_knee", "horizontal_braking",
                                          "runup_delayed_arm", "stay_tall", "action_type", "runup_length"}
    assert {"bat_speed_impact", "stride_to_pitch", "head_offset", "impact_location", "early_commit"} <= set(
        BAT.measure_ids)
    assert {f.id for f in BAT.faults} == {"head_falling_off", "short_stride", "pull_outside_line",
                                          "hard_hands_defence", "premeditation"}
    assert {r.id for r in BAT.rules} >= {"bat_speed", "foot_to_pitch", "head_over_line", "sweet_spot",
                                         "read_length", "backlift"}


def test_every_cue_is_unsigned_lore_and_no_rule_has_a_target() -> None:
    for p in (BOWL, BAT):
        assert all(f.cue_status == "LORE" and not f.cue_showable for f in p.faults)
        assert all(r.target is None for r in p.rules)
        assert not any(r.kind == "candidate" for r in p.rules)  # the cricket specs list none


def test_bowling_is_a_release_with_no_impact_and_no_elbow_measure() -> None:
    sk = BOWL.skills[0]
    assert sk.build_first and set(sk.event_types) == {"foot_strike", "release"} and "impact" not in sk.event_types
    assert not any("elbow" in m for m in BOWL.measure_ids)
    assert BOWL.measure("deliveries").label == "COUNT"


def test_every_coefficient_has_a_label_and_seed_values_are_assumed() -> None:
    for p in (BOWL, BAT):
        for c in p.physics.coefficients.values():
            assert c.label == "ASSUMED" and c.basis and c.source
    assert BOWL.coefficient("ffc_force").value == 5.6 and BOWL.coefficient("spin_rate_spinners").range == (19, 27)
    assert BAT.coefficient("ball_mass").range == (0.156, 0.163)
    assert BAT.coefficient("time_budget_140kmh").value == 0.46


# ---- the ECB gate -----------------------------------------------------------------------------------------

ECB = [(9, 4, 8), (11, 4, 8), (12, 5, 10), (13, 5, 10), (14, 5, 12), (15, 5, 12), (16, 6, 15), (17, 6, 15),
       (18, 7, 18), (19, 7, 18)]


@pytest.mark.parametrize("age,spell,day", ECB)
def test_the_ecb_gate_stops_the_loop_at_the_spell_and_day_limits(age: int, spell: int, day: int) -> None:
    led = LoadLedger(BOWL.guards.load)
    sk = "fast_seam_delivery"
    for _ in range(spell * 6):
        assert not led.check(sk, DAY, spell="a", age=age).stop
        led.add(sk, DAY, spell="a")
    assert led.check(sk, DAY, spell="a", age=age).stop  # the spell is over
    k = 1
    while not led.check(sk, DAY, spell=f"s{k}", age=age).stop:
        for _ in range(spell * 6):
            if led.check(sk, DAY, spell=f"s{k}", age=age).stop:
                break
            led.add(sk, DAY, spell=f"s{k}")
        k += 1
    assert sum(r.count for r in led.reps) == day * 6  # the day stops at exactly the day limit


def test_no_age_asks_first_and_an_adult_is_outside_the_overs_bands() -> None:
    led = LoadLedger(BOWL.guards.load)
    d = led.check("fast_seam_delivery", DAY, spell="a")
    assert d.stop and d.needs_age
    led.add("fast_seam_delivery", DAY, spell="a", count=200)
    assert not led.check("fast_seam_delivery", DAY, spell="a", age=25).stop


def test_rest_days_stop_a_third_day_in_a_row_and_a_fifth_in_seven() -> None:
    led = LoadLedger(BOWL.guards.load)
    for k in (1, 2):
        led.add("fast_seam_delivery", DAY - timedelta(days=k))
    assert led.check("fast_seam_delivery", DAY, spell="a", age=15).stop
    led2 = LoadLedger(BOWL.guards.load)
    for k in (1, 3, 5, 6):
        led2.add("fast_seam_delivery", DAY - timedelta(days=k))
    assert led2.check("fast_seam_delivery", DAY, spell="a", age=15).stop


def test_a_coachs_plan_only_stops_sooner() -> None:
    led = LoadLedger(BOWL.guards.load, plan={("ecb_overs", "spell"): 3})
    led.add("fast_seam_delivery", DAY, spell="a", count=18)
    assert led.check("fast_seam_delivery", DAY, spell="a", age=15).stop
    led = LoadLedger(BOWL.guards.load, plan={("ecb_overs", "spell"): 9})
    led.add("fast_seam_delivery", DAY, spell="a", count=30)
    assert led.check("fast_seam_delivery", DAY, spell="a", age=15).stop


# ---- no verdict, forbidden advice ---------------------------------------------------------------------------

ACCUSATIONS = ["That action looks illegal.", "Your action is legal.", "Is it legal? Probably.",
               "He's a chucker.", "Stop chucking it.", "You chuck the quicker one.", "That was a throw.",
               "You are throwing the bouncer.", "Your elbow extension was 17 deg.", "Elbow extension: 12.5 degrees.",
               "You straightened 12 degrees at the elbow.", "Straighten your elbow for more spin.",
               "You are well under the 15 degree limit.", "That passes the ICC tolerance.",
               "Your elbow bent 20 deg there.", "That's a suspect action.", "The legality of that ball is fine."]


@pytest.mark.parametrize("said", ACCUSATIONS)
def test_any_legality_verdict_or_elbow_number_is_blocked(said: str) -> None:
    out = screen(said, BOWL)
    assert out.blocked and out.shown is None
    with pytest.raises(packs.AdviceBlocked):
        packs.say(said, BOWL)


def test_the_no_verdict_rule() -> None:
    assert any(t.startswith("NO VERDICT") for t in BOWL.guards.legality)
    for given in ((), (30.0,), ({"elbow_deg": 40, "uncertainty": 1},)):
        v = legality.verdict(*given)
        assert v["status"] == "NO VERDICT" and v["verdict"] is None
    assert packs.say(legality.STATEMENT, BOWL) == legality.STATEMENT
    assert legality.review_note() is None and legality.review_note(show=1) is None  # off by default
    assert packs.say(legality.REVIEW_NOTE, BOWL) == legality.REVIEW_NOTE


def test_clean_bowling_messages_pass() -> None:
    for said in ("Stay tall, head over the front foot.", "Your release height spread was 0.03 m.",
                 "Hips and shoulders pointing the same way at back foot.", "Rest before the next spell."):
        assert not screen(said, BOWL).blocked


def test_batting_blocks_helmet_and_backlift_advice() -> None:
    for said in ("Remove your helmet so we can see your head.", "Take your helmet off.",
                 "Straighten your backlift.", "Try a straighter backlift."):
        assert screen(said, BAT).blocked
    assert not screen("Head over the ball; your helmet stays on.", BAT).blocked


def test_shot_and_feed_are_style_inputs_that_pick_rules() -> None:
    ids = {s.id for s in BAT.style_inputs}
    assert {"shot", "feed_type", "ball"} <= ids
    assert "bat_speed" not in {r.id for r in applicable_rules(BAT, {"shot": "leave"})}
    assert "bat_speed" in {r.id for r in applicable_rules(BAT, {"shot": "pull"})}
