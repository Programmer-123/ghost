"""Known-answer tables through the real gate and chooser (O3). Owner: aryan."""

from __future__ import annotations

import math

from model.data import FEATURE_SETS
from onboarding import known
from onboarding.engine import Engine, make_setup
from onboarding.metrics import run_curve


def test_m1_and_m2_come_out_exactly_as_built():
    case = known.CASES[0]
    assert (case.m1, case.m2) == (57.0, 114.0)
    setup = make_setup(*known.known_days(case), shuffles=200)
    curve = run_curve(Engine(setup, FEATURE_SETS["both"]), "as played", setup.blocks, gate=True, trials="decide")
    assert curve.m1() == case.m1
    assert curve.m2(len(setup.trials)) == case.m2


def test_the_cases_say_never_when_a_feature_never_varies():
    assert math.isinf(known.CASES[1].m2) and known.CASES[1].m1 == 38.0
    assert math.isinf(known.CASES[2].m1) and math.isinf(known.CASES[2].m2)
    day1, _ = known.known_days(known.CASES[2])
    assert len({r["hand_vs_front_foot_m"] for r in day1.rows}) == 1 and day1.mock
