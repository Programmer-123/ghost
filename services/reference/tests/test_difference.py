"""check_difference's verdicts (reference/difference.py): what Claude saw, measured by the code. MOCK DATA."""

from __future__ import annotations

from typing import Any

import pytest

from coach.rules_fix import ROLL_CLOSES
from coach.tools import CONDITION_WORDS
from proshape import PHASES as PRO_PHASES
from proshape.shape import FEATURES as PRO_FEATURES
from reference.compare import CANNOT, compare
from reference.contact_sheet import PHASE_NAMES
from reference.difference import (BIGGER, DIRECTIONS, NOT_SUPPORTED, REFERENCE_PHASES, SUPPORTED, check_pro,
                                  check_reference, direction_sign)
from reference.features import FEATURE_NAMES
from reference.template import build_template
from reference.tests.helpers import rows_with, swings_for


def compared(lo: float, hi: float, status: str = "measured", trusted: bool | None = None,
             value: float | None = None) -> dict[str, Any]:
    """compare_feature's result, with the difference's 80% range [lo, hi]."""
    out: dict[str, Any] = {"status": status}
    if trusted is not None:
        out["trusted"], out["trust_why"] = trusted, "the virtual watch check failed"
    if status == CANNOT:
        out["why"] = "the reference template has too few hits with it"
        return out
    out.update({"you": {"median": 150.0, "n": 8, "label": "MOCK"},
                "reference": {"median": 146.0, "p10": 140.0, "p90": 152.0, "n": 18, "label": "MOCK"},
                "difference": {"value": (lo + hi) / 2 if value is None else value, "range80": [lo, hi],
                               "clear_of_zero": lo > 0 or hi < 0, "label": "MOCK"},
                "position": "inside the band"})
    return out


# ---- directions ---------------------------------------------------------------------------------

def test_more_and_less_read_as_each_features_own_words() -> None:
    assert direction_sign("elbow_at_contact_deg", "more") == (1, BIGGER["elbow_at_contact_deg"])
    sign, reads = direction_sign("elbow_at_contact_deg", "less")
    assert sign == -1 and "opposite" in reads
    sign, reads = direction_sign("elbow_deg", "more", "pro")
    assert sign == 1 and "racket elbow angle" in reads


def test_forward_and_back_apply_to_the_hand_against_the_front_foot_only() -> None:
    assert direction_sign("hand_vs_front_foot_m", "further_forward")[0] == 1
    assert direction_sign("hand_vs_front_foot_per_leg", "further_back")[0] == -1
    assert direction_sign("hand_ahead_ratio", "further_forward", "pro")[0] == 1
    sign, why = direction_sign("elbow_at_contact_deg", "further_forward")
    assert sign is None and "hand_vs_front_foot_m" in why


def test_earlier_and_later_read_as_contact_in_front_or_behind_never_against_the_pros() -> None:
    sign, reads = direction_sign("hand_vs_front_foot_m", "earlier")
    assert sign == 1 and "further in front" in reads
    assert direction_sign("hand_vs_front_foot_m", "later")[0] == -1
    sign, why = direction_sign("speed_launch_mps", "later")
    assert sign is None and "no timing number" in why
    sign, why = direction_sign("hand_ahead_ratio", "earlier", "pro")
    assert sign is None and "never timing" in why


def test_open_and_closed_apply_to_the_forearms_roll_at_contact_only() -> None:
    closes = 1 if ROLL_CLOSES > 0 else -1
    assert direction_sign("forearm_roll_at_contact_deg", "more_closed")[0] == closes
    assert direction_sign("forearm_roll_at_contact_deg", "more_open")[0] == -closes
    assert direction_sign("peak_rot_dps", "more_open")[0] is None
    assert direction_sign("elbow_deg", "more_closed", "pro")[0] is None
    with pytest.raises(ValueError, match="direction must be one of"):
        direction_sign("elbow_at_contact_deg", "sideways")


def test_no_reading_of_any_direction_holds_a_word_a_blind_trial_withholds() -> None:
    """A result with late, early, open, closed or normal in it is withheld in a blind trial (coach/tools.py),
    so the words a check reads as must not hold them, or the check would be useless there."""
    for feature in FEATURE_NAMES:
        for d in DIRECTIONS:
            _, reads = direction_sign(feature, d)
            assert not CONDITION_WORDS.search(reads), (feature, d, reads)
    for feature in PRO_FEATURES:
        for d in DIRECTIONS:
            _, reads = direction_sign(feature, d, "pro")
            assert not CONDITION_WORDS.search(reads), (feature, d, reads)


def test_every_feature_has_phases_to_be_checked_at() -> None:
    assert set(REFERENCE_PHASES) == set(FEATURE_NAMES)
    assert REFERENCE_PHASES["shoulder_turn_top_deg"] == ("top",)
    assert REFERENCE_PHASES["speed_launch_mps"] == PHASE_NAMES  # a ball number: any phase


# ---- against the reference --------------------------------------------------------------------------

@pytest.mark.parametrize("lo, hi, direction, verdict, why", [
    (1.0, 6.0, "more", SUPPORTED, "wholly on that side"),
    (-6.0, -1.0, "less", SUPPORTED, "wholly on that side"),
    (-1.0, 6.0, "more", NOT_SUPPORTED, "includes zero"),
    (-6.0, -1.0, "more", NOT_SUPPORTED, "other way"),
])
def test_supported_only_when_the_whole_80_percent_range_is_on_the_side_claimed(lo: float, hi: float, direction: str,
                                                                               verdict: str, why: str) -> None:
    v = check_reference("elbow_at_contact_deg", "contact", direction, compared(lo, hi))
    assert v["verdict"] == verdict and why in v["why"]
    assert v["difference"]["range80"] == [lo, hi] and v["you"]["n"] == 8


def test_a_number_read_at_another_phase_cannot_be_measured_and_the_answer_names_what_can() -> None:
    v = check_reference("elbow_at_contact_deg", "top", "more", compared(1.0, 6.0))
    assert v["verdict"] == CANNOT and "measured at contact, not at top" in v["why"]
    assert "elbow_top_deg" in v["why"]  # the elbow number that is read at the top
    assert "difference" not in v


@pytest.mark.parametrize("kwargs, direction, why", [
    ({"status": CANNOT}, "more", "too few hits"),
    ({"trusted": False}, "more", "not trusted"),
    ({}, "earlier", "apply only to hand_vs_front_foot_m"),
])
def test_cannot_measure_when_the_code_has_no_trustworthy_number(kwargs: dict[str, Any], direction: str,
                                                                 why: str) -> None:
    v = check_reference("elbow_at_contact_deg", "contact", direction, compared(1.0, 6.0, **kwargs))
    assert v["verdict"] == CANNOT and why in v["why"]


def test_an_unknown_feature_is_refused() -> None:
    with pytest.raises(ValueError, match="fixed list"):
        check_reference("racket_speed", "contact", "more", compared(1.0, 6.0))


def test_on_real_comparisons_a_clear_difference_is_supported_and_noise_is_not() -> None:
    ref = rows_with(18, seed=1, elbow_deg=lambda i, rng: 140.0 + rng.normal(0, 1.5))
    template = build_template(ref, swings_for(ref), label="MOCK")
    yours = rows_with(10, seed=2, player="you", block="Normal", elbow_deg=lambda i, rng: 150.0 + rng.normal(0, 1.5))
    yours_same = rows_with(10, seed=3, player="you", block="Normal", elbow_deg=lambda i, rng: 140.0 + rng.normal(0, 1.5))
    c = compare(yours, template, "elbow_at_contact_deg", you_label="MOCK")["features"][0]
    assert check_reference("elbow_at_contact_deg", "contact", "more", c)["verdict"] == SUPPORTED
    assert check_reference("elbow_at_contact_deg", "contact", "less", c)["verdict"] == NOT_SUPPORTED
    same = compare(yours_same, template, "elbow_at_contact_deg", you_label="MOCK")["features"][0]
    assert check_reference("elbow_at_contact_deg", "contact", "more", same)["verdict"] == NOT_SUPPORTED


# ---- against PRO SHAPE ------------------------------------------------------------------------------

def pro_result(you: float | None, verdict: str = "ABOVE PRO RANGE", note: str = "",
               feature: str = "elbow_deg", phase: str = "contact") -> dict[str, Any]:
    """proshape.compare's result for one hit, with one row."""
    return {"group_note": note, "template": {"group": "all", "n_swings": 24},
            "rows": [{"phase": phase, "feature": feature, "you": you, "pro_median": 150.0, "pro_p10": 140.0,
                      "pro_p90": 160.0, "pro_n": 24, "verdict": verdict}]}


def test_against_the_pros_supported_only_when_your_range_is_beyond_theirs() -> None:
    high = [(f"h{i}", pro_result(170.0 + i)) for i in range(8)]
    v = check_pro("elbow_deg", "contact", "more", high)
    assert v["verdict"] == SUPPORTED and v["you"]["n"] == 8 and v["pro"]["p90"] == 160.0
    assert check_pro("elbow_deg", "contact", "less", high)["verdict"] == NOT_SUPPORTED
    inside = [(f"i{i}", pro_result(155.0 + i, "INSIDE PRO RANGE")) for i in range(8)]
    v = check_pro("elbow_deg", "contact", "more", inside)
    assert v["verdict"] == NOT_SUPPORTED and "reaches into the pros'" in v["why"]


def test_against_the_pros_a_feature_they_cant_measure_is_cannot_measure() -> None:
    hits = [(f"h{i}", pro_result(170.0, "PROS NOT MEASURED")) for i in range(8)]
    v = check_pro("elbow_deg", "contact", "more", hits)
    assert v["verdict"] == CANNOT and "shows it as not measured" in v["why"]


def test_against_the_pros_there_is_no_backswing_and_no_timing() -> None:
    hits = [(f"h{i}", pro_result(170.0)) for i in range(8)]
    assert "backswing" not in PRO_PHASES
    v = check_pro("elbow_deg", "backswing", "more", hits)
    assert v["verdict"] == CANNOT and "no backswing" in v["why"]
    v = check_pro("hand_ahead_ratio", "contact", "earlier", hits)
    assert v["verdict"] == CANNOT and "never timing" in v["why"]


def test_against_the_pros_too_few_usable_hits_and_the_fallback_note_is_carried() -> None:
    note = "Only 2 women's pro swings so far (need 6), so this compares with all 24 pro swings."
    hits = [(f"h{i}", pro_result(170.0, note=note)) for i in range(3)]
    hits += [("slow", pro_result(None, "YOUR CLIP TOO SLOW", note=note)), ("gone", {"error": "no swing file"})]
    v = check_pro("elbow_deg", "contact", "more", hits)
    assert v["verdict"] == CANNOT and "3 of your hits" in v["why"]
    assert v["group_note"] == note
    assert v["left_out"] == {"your clip too slow for it": ["slow"], "no PRO SHAPE comparison for this hit": ["gone"]}


def test_an_unknown_pro_feature_is_refused() -> None:
    with pytest.raises(ValueError, match="PRO SHAPE's features"):
        check_pro("elbow_at_contact_deg", "contact", "more", [])
