"""Tests for causal.plan: the instructions mirror model/synthetic.py and the fixes map to features. Owner: aryan."""

from __future__ import annotations

import pytest

from coach.rules_fix import FIX_COLUMNS
from coach.trial_design import FAULT_FIXES
from model.synthetic import BLOCKS

from causal.core import NORMAL, UNKNOWN, CausalError
from causal.plan import INSTRUCTIONS, canonical, fix_changes, kind_of


def test_instructions_mirror_the_synthetic_blocks():
    instructed = {k: v for k, v in BLOCKS.items() if v}
    assert set(instructed) == set(INSTRUCTIONS)
    for name, shifts in instructed.items():
        inst = INSTRUCTIONS[name]
        assert inst.target in shifts, name
        assert (shifts[inst.target] > 0) == (inst.sign > 0), name
        assert set(shifts) - {inst.target} == set(inst.also), name


@pytest.mark.parametrize("raw,want", [("Open 2", "open"), ("big_turn", "big-turn"), ("ARM-ONLY", "arm-only"),
                                      ("open-face", "open"), ("fast", "hard"), ("late-3", "late")])
def test_canonical(raw, want):
    assert canonical(raw) == want


def test_kind_of():
    assert kind_of("normal") == NORMAL and kind_of("normal-2") == NORMAL
    assert kind_of("Closed") == "closed"
    assert kind_of("juggling") == UNKNOWN
    assert kind_of("B03", {"B03": "slow", "B01": "normal"}) == "slow"
    assert kind_of("B01", {"B03": "slow", "B01": "normal"}) == NORMAL
    with pytest.raises(CausalError):
        kind_of("B02", {"B02": "dance"})


def test_fix_changes_cover_the_trial_map():
    got = fix_changes()
    wanted = {fix for fixes in FAULT_FIXES.values() for fix in fixes if FIX_COLUMNS[fix][0] is not None}
    assert set(got) == wanted
    for fix, (column, sign, fault) in got.items():
        assert (column, sign) == (FIX_COLUMNS[fix][0], float(FIX_COLUMNS[fix][1]))
        assert fix in FAULT_FIXES[fault]
