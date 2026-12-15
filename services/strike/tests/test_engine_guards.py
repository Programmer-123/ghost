"""The core guards: forbidden advice blocks a message (a test per phrase), load gates stop the retest loop (the
cricket bowling workload gate), style inputs pick rules, own-best targets, kit tiers and event types. Every
number here is MOCK. Owner: aryan."""

from __future__ import annotations

from datetime import date, timedelta

import pytest

from strike.kernel.contact import (EVENT_TYPES, FootStrikeEvent, ImpactEvent, NoContactEvent, ReleaseEvent,
                                   TimedEvent)
from strike.kernel.guards import hits, normalise, screen
from strike.kernel.kit import NOT_MEASURED, covered, readings
from strike.kernel.labels import COUNT, MOCK
from strike.kernel.ledger import LoadLedger
from strike.kernel.lint_v2 import lint_v2
from strike.kernel.pack_v2 import Forbidden, PackError, load_gate, pack_from_dict
from strike.kernel.style import applicable_rules, own_best_target
from strike.packs_v2 import all_packs, load

PACKS = all_packs()
CASES = [(name, f) for name, p in PACKS.items() for f in p.guards.forbidden]


@pytest.mark.parametrize("name,entry", CASES, ids=[f"{n}:{f.text}" for n, f in CASES])
def test_each_forbidden_entry_blocks_a_message(name: str, entry: Forbidden) -> None:
    said = entry.example if entry.kind == "pattern" else f"Nice work. Now try a {entry.text.upper()}, ok?"
    out = screen(said, PACKS[name])
    assert out.blocked and out.shown is None and entry.text in out.hits


def test_clean_messages_pass_and_words_only_match_whole() -> None:
    for p in PACKS.values():
        out = screen("Your face angle was 3.1 deg more open than your best; same swing, check the face.", p)
        assert not out.blocked and out.shown is not None
    spar = [Forbidden("spar")]
    assert hits("Spare a minute?", spar) == [] and hits("No SPAR today.", spar) == ["spar"]
    assert normalise("Bigger   follow-through!") == "bigger follow through"
    assert normalise("3.5 deg. Next") == "3.5 deg next"


def test_cricket_forbidden_words_and_any_elbow_number() -> None:
    cricket = [Forbidden(w) for w in ("legal", "illegal", "chucking", "throwing", "straighten your elbow")]
    cricket.append(Forbidden(r"\belbow\b(?:\s+\w+){0,4}\s+\d+(?:\.\d+)?\s*(?:deg|degrees)\b", "pattern",
                             "your elbow extension was 17 deg"))
    for f in cricket:
        said = f.example or f"that looked {f.text}"
        assert hits(said, cricket), f.text
    assert hits("Elbow extension: 12.5 degrees.", cricket)
    assert not hits("Stay tall, head over the front foot.", cricket)


# ---- the load ledger ------------------------------------------------------------------------------------------

# ECB Dec 2025 fast-bowling directive (cricket_bowling.md): max overs per spell / per day by age; and Essex 2020:
# no more than 4 days in 7, 2 in a row. Written here as a v2 load gate, the way a pack file would.
ECB = {"id": "ecb_overs", "skill": "fast_seam_delivery", "unit": "overs", "reps_per_unit": 6,
       "source": "ECB Dec 2025", "limits": [
           {"window": "spell", "by_age": [{"min_age": 0, "max_age": 11, "max": 4}, {"min_age": 12, "max_age": 13,
                                          "max": 5}, {"min_age": 14, "max_age": 15, "max": 5},
                                          {"min_age": 16, "max_age": 17, "max": 6},
                                          {"min_age": 18, "max_age": 19, "max": 7}]},
           {"window": "day", "by_age": [{"min_age": 0, "max_age": 11, "max": 8}, {"min_age": 12, "max_age": 13,
                                        "max": 10}, {"min_age": 14, "max_age": 15, "max": 12},
                                        {"min_age": 16, "max_age": 17, "max": 15},
                                        {"min_age": 18, "max_age": 19, "max": 18}]}]}
DAYS = {"id": "essex_days", "skill": "fast_seam_delivery", "unit": "days", "source": "Essex 2020",
        "max_active_days_in_7": 4, "max_consecutive_days": 2}
DAY = date(2026, 12, 15)


def bowl_until_stopped(ledger: LoadLedger, age: int | None, spell: str, day: date = DAY, cap: int = 500) -> int:
    """The retest loop: ask before every rep, stop when the ledger says stop."""
    n = 0
    while n < cap and not ledger.check("fast_seam_delivery", day, spell, age=age).stop:
        ledger.add("fast_seam_delivery", day, spell)
        n += 1
    return n


@pytest.mark.parametrize("age,spell_overs", [(10, 4), (13, 5), (15, 5), (17, 6), (19, 7)])
def test_the_ecb_gate_stops_the_retest_loop_at_the_spell_limit(age: int, spell_overs: int) -> None:
    ledger = LoadLedger([load_gate(ECB)])
    assert bowl_until_stopped(ledger, age, "spell 1") == spell_overs * 6
    d = ledger.check("fast_seam_delivery", DAY, "spell 1", age=age)
    assert d.stop and "spell" in d.reasons[0] and d.counts["spell"].label == COUNT


def test_the_ecb_day_limit_stops_a_new_spell() -> None:
    ledger = LoadLedger([load_gate(ECB)])
    total = sum(bowl_until_stopped(ledger, 10, f"spell {i}") for i in range(1, 5))
    assert total == 8 * 6  # 4 + 4 overs, then the day limit holds every later spell at zero
    assert any("this day" in r for r in ledger.check("fast_seam_delivery", DAY, "spell 9", age=10).reasons)


def test_no_age_means_ask_first_and_an_adult_is_outside_the_bands() -> None:
    ledger = LoadLedger([load_gate(ECB)])
    d = ledger.check("fast_seam_delivery", DAY, "s", age=None)
    assert d.stop and d.needs_age and "age" in d.reasons[0]
    assert bowl_until_stopped(ledger, 25, "s", cap=200) == 200  # no band covers 25: the junior gate does not apply


def test_days_in_a_row_and_days_in_seven() -> None:
    ledger = LoadLedger([load_gate(DAYS)])
    ledger.add("fast_seam_delivery", DAY - timedelta(days=2), "s")
    ledger.add("fast_seam_delivery", DAY - timedelta(days=1), "s")
    assert any("in a row" in r for r in ledger.check("fast_seam_delivery", DAY).reasons)
    ledger = LoadLedger([load_gate(DAYS)])
    for back in (6, 4, 3, 1):
        ledger.add("fast_seam_delivery", DAY - timedelta(days=back), "s")
    assert any("of the last 7" in r for r in ledger.check("fast_seam_delivery", DAY).reasons)
    assert not ledger.check("fast_seam_delivery", DAY - timedelta(days=1)).stop  # that day was already active


def test_a_coachs_plan_only_ever_stops_sooner() -> None:
    lower = LoadLedger([load_gate(ECB)], plan={("ecb_overs", "spell"): 3})
    assert bowl_until_stopped(lower, 17, "s") == 18
    assert "coach's plan" in lower.check("fast_seam_delivery", DAY, "s", age=17).reasons[0]
    higher = LoadLedger([load_gate(ECB)], plan={("ecb_overs", "spell"): 9})
    assert bowl_until_stopped(higher, 17, "s") == 36  # the hard gate still holds


def test_a_count_only_gate_counts_but_never_stops() -> None:
    p = load("tennis_serve")
    ledger = LoadLedger(p.guards.load)
    for _ in range(300):
        assert not ledger.check("serve", DAY).stop
        ledger.add("serve", DAY)
    assert ledger.counts("serve", DAY)["day"].value == 300 and ledger.counts("serve", DAY)["day"].label == COUNT


def test_lint_checks_load_gates() -> None:
    d = {"pack": "x", "version": 2, "sport": "x", "levels": {"all": "x"},
         "skills": [{"id": "s", "build_first": True, "events": ["e"], "event_types": ["release"]}],
         "measures": [{"id": "reps", "unit": "count", "event": "release", "sensors": ["watch"], "kit": "phone+watch",
                       "confidence": "high", "label": "COUNT"}],
         "guards": {"load": [{**ECB, "skill": "s"}]}}
    assert lint_v2(pack_from_dict(d)) == []
    bad = {**ECB, "skill": "nope", "limits": [{"window": "fortnight", "max": 0},
                                              {"window": "day", "by_age": [{"min_age": 0, "max_age": 12, "max": 8},
                                                                           {"min_age": 12, "max_age": 13, "max": 9}]}]}
    text = " | ".join(lint_v2(pack_from_dict({**d, "guards": {"load": [bad]}})))
    for want in ("not a skill", "fortnight", "above zero", "overlap"):
        assert want in text, want


# ---- style, own best, kit tiers, events ----------------------------------------------------------------------

def test_style_inputs_pick_rules_and_never_a_target() -> None:
    p = load("tennis_serve")
    one = {r.id for r in applicable_rules(p, {"backhand": "one_hand", "grip": "eastern"})}
    two = {r.id for r in applicable_rules(p, {"backhand": "two_hand"})}
    assert "bh_wrist_extended" in one and "bh_wrist_extended" not in two
    assert "bh_wrist_extended" in {r.id for r in applicable_rules(p, {})}  # not given: not narrowed by a guess
    assert all(r.target is None for r in p.rules if r.kind == "style")
    with pytest.raises(PackError):
        applicable_rules(p, {"grip": "frying_pan"})
    with pytest.raises(PackError):
        applicable_rules(p, {"shoe_size": "9"})
    assert {r.id for r in applicable_rules(p, {}, level="rec")} == {r.id for r in p.rules}


def test_own_best_target_comes_from_the_players_best_strikes() -> None:
    values = [10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, None]
    outcome = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
    t = own_best_target(values, outcome, "higher", "deg", [MOCK] * 12, share=0.5)
    assert t.value == pytest.approx(18.0) and t.label == MOCK and "best 5 of 11" in t.source
    low = own_best_target(values, outcome, "lower", "deg", [MOCK] * 12, share=0.5)
    assert low.value == pytest.approx(12.0)
    few = own_best_target(values[:4], outcome[:4], "higher", "deg", [MOCK] * 4)
    assert few.value is None


def test_a_measure_outside_the_kit_is_not_measured_even_with_a_number() -> None:
    p = load("squash_forehand_drive")
    vals = {m: (1.0, MOCK) for m in p.measure_ids}
    phone_only = {r.id: r for r in readings(p.measures, {"phone"}, vals)}
    assert phone_only["face_angle_contact"].label == NOT_MEASURED and phone_only["face_angle_contact"].value is None
    assert "tape" in phone_only["face_angle_contact"].reason
    assert phone_only["front_knee_flex"].value == 1.0 and phone_only["front_knee_flex"].label == MOCK
    full = readings(p.measures, {"phone", "watch", "tape"}, vals)
    assert all(r.label == MOCK for r in full)
    assert readings(p.measures, {"phone", "watch", "tape"}, {})[0].label == NOT_MEASURED
    assert covered("other", {"a tape measure"}, ("a tape measure",)) and not covered("other", {"phone"}, ())


def test_event_types_are_only_types() -> None:
    assert EVENT_TYPES == ("impact", "release", "foot_strike", "external_reference", "none")
    e = ImpactEvent(time_s=1.25, sources=("sound", "watch", "video"), agreed=("sound", "watch"), spread_s=0.002)
    assert e.kind == "impact" and e.label == MOCK
    assert ReleaseEvent(time_s=0.5).kind == "release" and NoContactEvent().time_s is None
    assert FootStrikeEvent(time_s=0.1, detail={"foot": "front"}).detail["foot"] == "front"
    for bad in (lambda: TimedEvent("kick", 0.0, MOCK), lambda: ImpactEvent(sources=("sound",), agreed=("watch",)),
                lambda: ImpactEvent(sources=("smell",)), lambda: NoContactEvent(time_s=1.0)):
        with pytest.raises(ValueError):
            bad()
