"""The plan as onboarding reads it: blocks, faults, trials, the 7 in 10 bar and the chooser's options. Owner: aryan."""

from __future__ import annotations

import pytest

from coach.trial_design import FAULT_FIXES
from model.data import FEATURE_SETS, FEATURES
from model.synthetic import BLOCKS
from onboarding import plan


def test_the_plan_is_the_repo_plan_and_the_warm_up_comes_first():
    assert plan.PLAN == tuple(BLOCKS) and len(plan.PLAN) == 10 and plan.WARMUP == "normal"
    assert set(plan.FAULTS) == {"late", "early", "open", "closed"} and plan.TRIAL_BALLS == 5


def test_seven_in_ten_rounds_up():
    assert plan.needed_right(12) == 9 and plan.needed_right(10) == 7 and plan.needed_right(4) == 3
    assert plan.needed_right(1) == 1


def test_trials_are_whole_five_ball_runs_of_fault_blocks_in_hit_order():
    rows = [{"block": b, "hit_no": i} for i, b in enumerate(["normal"] * 7 + ["late"] * 11 + ["open"] * 4)]
    trials = plan.trials_from(rows)
    assert [t.condition for t in trials] == ["late", "late"]  # 11 late balls: two trials, one left over; 4 open: none
    assert [r["hit_no"] for r in trials[0].rows] == [7, 8, 9, 10, 11]
    assert trials[0].right(FAULT_FIXES["late"][0]) and not trials[0].right(None)


def test_fix_options_merge_fixes_that_move_one_column_the_same_way():
    opts = {o.name: o for o in plan.fix_options(FEATURES)}
    roll_down = [o for o in opts.values() if o.column == "forearm_roll_deg" and o.sign < 0]
    assert len(roll_down) == 1 and set(roll_down[0].fixes) == {"firm_wrist", "open_face"}
    assert all(o.column in FEATURE_SETS["camera"] for o in plan.fix_options(FEATURE_SETS["camera"]))


def test_trial_cap_says_which_trials_a_sensor_set_can_ever_name():
    trials = plan.trials_from([{"block": f} for f in plan.FAULTS for _ in range(5)])
    assert plan.trial_cap(FEATURES, trials) == 1.0
    cam = plan.trial_cap(FEATURE_SETS["camera"], trials)
    assert 0.0 <= cam < 1.0 and plan.trial_cap(FEATURES, []) == 0.0


def test_a_session_without_a_target_is_refused():
    with pytest.raises(plan.PlanError):
        plan.wall_target(None)
