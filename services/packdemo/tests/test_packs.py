"""The tennis forehand and badminton clear packs: they lint clean, keep the seed ids, show no cue, keep (T) values
ASSUMED with a note, block every forbidden entry (a test per phrase), let style pick rules but never set a target,
and count reps in the load ledger. Every number is MOCK or the pack's own. Owner: aryan."""

from __future__ import annotations

from datetime import date

import pytest

from strike.kernel.guards import screen
from strike.kernel.labels import ASSUMED, CANDIDATE_TAG
from strike.kernel.ledger import LoadLedger
from strike.kernel.lint_v2 import lint_v2
from strike.kernel.style import applicable_rules, own_best_target
from strike.packs_v2 import NAMES, load

from packdemo import packs

TEN = packs.pack(packs.TENNIS)
BAD = packs.pack(packs.BADMINTON)

# one sentence per forbidden entry, in the order the pack lists them
BLOCKED = {
    packs.TENNIS: ["Try more layback on that one.", "You need more external rotation.", "Force pronation now.",
                   "force your pronation through contact", "Take a bigger backswing.",
                   "A bigger follow-through will help.", "Switch to a Western grip.", "Use a more open stance.",
                   "Get your internal rotation to peak before contact."],
    packs.BADMINTON: ["Take a bigger backswing.", "Jump a bit higher on the clear.", "Do a bigger scissor kick."]}


def test_both_lint_clean_say_report_only_and_are_registered() -> None:
    for p in (TEN, BAD):
        assert lint_v2(p) == [] and p.version == 2 and p.status.startswith("REPORT ONLY")
        assert p.pack in NAMES


def test_seed_ids_are_kept() -> None:
    sk = TEN.skills[0]
    assert sk.id == "fh_drive" and sk.build_first
    assert sk.events == ("unit_turn", "backswing", "forward_swing", "impact", "finish")
    assert "late_fh" in {f.id for f in TEN.faults}
    assert {"cand_fh_reach", "cand_fh_wrist_high", "grip"} <= {r.id for r in TEN.rules}
    b = BAD.skills[0]
    assert b.id == "overhead_clear" and b.events == ("prep_side_on", "racket_up", "forward_swing", "impact",
                                                     "recovery")
    assert {"roll_rate_peak_time", "trunk_angle_prep", "contact_height_ratio", "com_travel",
            "racket_speed"} <= set(BAD.measure_ids)
    assert {f.id for f in BAD.faults} == {"frying_pan_grip", "square_on", "contact_behind", "arm_only"}
    assert {"late_rotation", "side_on_prep", "contact_high", "weight_transfer", "jump"} <= {r.id for r in BAD.rules}
    for k in ("aero_length_feather", "aero_length_plastic", "terminal_speed", "flip_time", "record_smash",
              "racket_speed_elite"):
        assert BAD.coefficient(k).pick() is not None


def test_the_kernel_carries_over_from_squash() -> None:
    squash = load("squash_forehand_drive")
    shared = {"contact_in_front", "face_angle_contact", "face_roll_sd", "head_travel", "peak_order"}
    assert shared <= set(TEN.measure_ids)
    assert {"face_angle_contact", "face_roll_sd", "head_travel", "peak_order"} <= set(squash.measure_ids)
    for f in squash.guards.forbidden[:2]:
        assert f.text in {x.text for x in TEN.guards.forbidden}  # bigger backswing, bigger follow-through


def test_every_cue_is_unsigned_and_never_shown() -> None:
    for p in (TEN, BAD):
        assert p.faults and all(f.signed_off_by is None and f.cue_status in ("LORE", "PARAPHRASE") for f in p.faults)
        assert not any(f.cue_showable for f in p.faults)


def test_candidates_carry_the_tag_and_style_rules_have_no_target() -> None:
    cands = [r for r in TEN.rules if r.kind == "candidate"]
    assert len(cands) == 2 and all(r.tag == CANDIDATE_TAG and r.hypothesis and not r.advice for r in cands)
    assert not [r for r in BAD.rules if r.kind == "candidate"]  # badminton.md lists none
    for p in (TEN, BAD):
        assert all(r.target is None for r in p.rules)


def test_t_values_stay_assumed_with_a_note() -> None:
    marked = {p.pack: [c for c in p.physics.coefficients.values() if c.needs_check] for p in (TEN, BAD)}
    assert {c.name for c in marked[packs.TENNIS]} == {"rebound_fraction_concrete", "cor_concrete", "topspin_pro",
                                                      "racket_speed_rec", "dwell_time"}
    assert {c.name for c in marked[packs.BADMINTON]} == {"shuttle_mass", "shuttle_diameter", "racket_mass",
                                                         "half_court_length"}
    for cs in marked.values():
        assert all(c.label == ASSUMED and "(T)" in c.note for c in cs)
    for p in (TEN, BAD):
        assert all(c.label == ASSUMED and c.basis and c.source for c in p.physics.coefficients.values())


def test_a_t_value_marked_anything_but_assumed_fails_lint() -> None:
    import dataclasses
    c = TEN.coefficient("topspin_pro")
    bad = dataclasses.replace(TEN, physics=dataclasses.replace(
        TEN.physics, coefficients={**TEN.physics.coefficients, c.name: dataclasses.replace(c, label="MEASURED")}))
    assert any("(T)" in x for x in lint_v2(bad))


CASES = [(name, i) for name, said in BLOCKED.items() for i in range(len(said))]


@pytest.mark.parametrize("name,i", CASES, ids=[f"{n}:{BLOCKED[n][i]}" for n, i in CASES])
def test_each_forbidden_phrase_blocks_a_message(name: str, i: int) -> None:
    p = TEN if name == packs.TENNIS else BAD
    entry = p.guards.forbidden[i]
    out = screen(BLOCKED[name][i], p)
    assert out.blocked and out.shown is None and entry.text in out.hits
    with pytest.raises(packs.AdviceBlocked):
        packs.say(BLOCKED[name][i], p)


def test_every_forbidden_entry_has_its_test() -> None:
    assert len(BLOCKED[packs.TENNIS]) == len(TEN.guards.forbidden)
    assert len(BLOCKED[packs.BADMINTON]) == len(BAD.guards.forbidden)


@pytest.mark.parametrize("said", ["Meet it in front of the front hip.", "Your grip is semi-Western: that is fine.",
                                  "You hit from an open stance.", "Your trunk peaked 57.0 ms before contact.",
                                  "Jumping is your choice.", "Turn side-on and keep the racket up early."])
def test_clean_messages_pass(said: str) -> None:
    assert not screen(said, TEN).blocked and not screen(said, BAD).blocked


def test_grip_stance_and_spin_pick_rules() -> None:
    def ids(style: dict[str, str]) -> set[str]:
        return {r.id for r in applicable_rules(TEN, style)}
    east = ids({"grip": "eastern", "stance": "square", "spin": "flat"})
    west = ids({"grip": "western", "stance": "open", "spin": "topspin"})
    assert {"contact_height_low_grip", "elbow_long_grip", "step_in_braced", "path_flat"} <= east
    assert not {"contact_height_high_grip", "elbow_bent_grip", "load_outside_leg", "path_low_to_high"} & east
    assert {"contact_height_high_grip", "elbow_bent_grip", "load_outside_leg", "path_low_to_high"} <= west
    assert "contact_in_front" in east & west  # shared rules apply whatever the style
    both = ids({})  # no style given: nothing is narrowed by a guess
    assert {"contact_height_low_grip", "contact_height_high_grip"} <= both
    assert "scissor_landing" in {r.id for r in applicable_rules(BAD, {"jump": "scissor_jump"})}
    assert "weight_transfer" not in {r.id for r in applicable_rules(BAD, {"jump": "scissor_jump"})}


def test_style_never_sets_a_target_only_own_best_does() -> None:
    vals, outs = [0.1, 0.2, 0.3, 0.4] * 4, [4.0, 3.0, 2.0, 1.0] * 4
    t = own_best_target(vals, outs, "lower", "m", ["MOCK"] * 16)
    assert t.value == pytest.approx(0.4) and t.label == "MOCK"
    assert own_best_target(vals[:8], outs[:8], "lower", "m", ["MOCK"] * 8).value is None  # too few best strikes
    for r in TEN.rules:
        assert r.target is None
        if r.when:
            assert set(r.when) <= {"grip", "stance", "spin"}


def test_the_load_ledger_counts_and_never_stops() -> None:
    for p, sk in ((TEN, "fh_drive"), (BAD, "overhead_clear")):
        assert len(p.guards.load) == 1 and not p.guards.load[0].limits
        led = LoadLedger(p.guards.load)
        led.add(sk, date(2026, 12, 22), session="s", count=500)
        d = led.check(sk, date(2026, 12, 22), session="s")
        assert not d.stop and d.counts["session"].value == 500 and d.counts["session"].label == "COUNT"
