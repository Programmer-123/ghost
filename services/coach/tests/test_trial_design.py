"""The blind trial's fault-to-fix map, written down before any trial runs (CLAIMS.md, C1)."""

from __future__ import annotations

import pytest

from coach.rules_fix import ELEV_MODELS, FIX_COLUMNS
from coach.trial_design import (
    CHANCE_NAMED, CONDITIONS, FAULT_CONDITIONS, FAULT_FIXES, TRIALS, TRIALS_PER_CONDITION, condition_for_fix,
    named_fault,
)
from physics.ghost import FIXES


def test_twenty_trials_four_of_each_condition():
    assert TRIALS == 20 and TRIALS_PER_CONDITION * len(CONDITIONS) == TRIALS
    assert set(FAULT_FIXES) == set(CONDITIONS) and FAULT_FIXES["normal"] == ()
    assert FAULT_CONDITIONS == ("late", "early", "open", "closed") and CHANCE_NAMED == 0.25


def test_every_mapped_fix_is_a_ghost_fix_with_a_rules_column_and_names_one_fault():
    mapped = [f for fixes in FAULT_FIXES.values() for f in fixes]
    assert len(mapped) == len(set(mapped))  # no fix names two faults
    for f in mapped:
        assert f in FIXES and FIX_COLUMNS[f][0] is not None


@pytest.mark.parametrize("condition,fix,named", [
    ("late", "contact_forward", True),
    ("late", "contact_back", False),
    ("late", "turn_shoulders_more", False),
    ("early", "contact_back", True),
    ("open", "close_face", True),
    ("open", "open_face", False),
    ("closed", "open_face", True),
    ("closed", "firm_wrist", True),
    ("normal", "contact_forward", False),
])
def test_named_fault(condition, fix, named):
    assert named_fault(condition, fix) is named


@pytest.mark.parametrize("condition", CONDITIONS)
def test_a_decline_names_no_fault(condition):
    assert named_fault(condition, None) is False


def test_an_unknown_condition_is_refused():
    with pytest.raises(ValueError, match="unknown condition"):
        named_fault("lazy", "contact_forward")


def test_condition_for_fix():
    assert condition_for_fix("contact_forward") == "late"
    assert condition_for_fix("firm_wrist") == "closed"
    assert condition_for_fix("turn_shoulders_more") is None


def test_each_faults_fix_pushes_the_measurement_back_the_other_way():
    # Late contact meets the ball further back, so its fix moves the hand further in front.
    assert FIX_COLUMNS["contact_forward"] == ("hand_vs_front_foot_m", +1.0)
    assert FIX_COLUMNS["contact_back"] == ("hand_vs_front_foot_m", -1.0)
    # An open face sends the ball high, so its fix lowers the launch; a closed face the reverse.
    k_elev = ELEV_MODELS["forearm_roll_deg"][0]
    for fix in FAULT_FIXES["open"]:
        column, sign = FIX_COLUMNS[fix]
        assert column == "forearm_roll_deg" and k_elev * sign < 0
    for fix in FAULT_FIXES["closed"]:
        column, sign = FIX_COLUMNS[fix]
        assert column == "forearm_roll_deg" and k_elev * sign > 0
