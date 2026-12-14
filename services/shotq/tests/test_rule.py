"""Tests for the pre-registered rule: components, three-valued verdicts, labels and missing inputs. Owner: aryan."""

from __future__ import annotations

import math

import pytest

from shotq import rule as ru

T = ru.Target(0.80, 1.78)


def _o(**kw) -> ru.Outcome:
    base = dict(hit_id="h1", wall_x_m=0.80, wall_y_m=1.78, wall_unc_m=0.02, wall_label="MEASURED",
                bounce_x_m=0.30, bounce_y_m=7.0, bounce_unc_x_m=0.05, bounce_unc_y_m=0.10, bounce_label="MEASURED")
    base.update(kw)
    return ru.Outcome(**base)


def test_a_drive_on_target_with_a_deep_tight_bounce_is_good_and_measured():
    lb = ru.label_shot(_o(), T, "full")
    assert lb.label == ru.GOOD and lb.data_label == "MEASURED"
    assert [c.name for c in lb.components] == ["height", "aim", "tight", "length"]
    assert lb.score is not None and lb.score > 0


def test_each_component_fails_on_its_own():
    assert ru.label_shot(_o(wall_y_m=1.0), T, "full").faults == ["height: low"]
    assert ru.label_shot(_o(wall_y_m=2.5), T, "full").faults == ["height: high"]
    assert ru.label_shot(_o(wall_x_m=1.5), T, "full").faults == ["aim: out from the target"]
    assert ru.label_shot(_o(bounce_x_m=1.2), T, "full").faults == ["tight: loose"]
    assert ru.label_shot(_o(bounce_y_m=4.0), T, "full").faults == ["length: short"]
    for kw in ({"wall_y_m": 1.0}, {"wall_x_m": 1.5}, {"bounce_x_m": 1.2}, {"bounce_y_m": 4.0}):
        assert ru.label_shot(_o(**kw), T, "full").label == ru.BAD


def test_a_shot_that_could_flip_within_its_uncertainty_is_uncertain_not_good_or_bad():
    edge = T.y_m + ru.HEIGHT_TOL_M  # exactly on the band's top edge
    for dy in (-0.02, 0.0, 0.02):
        lb = ru.label_shot(_o(wall_y_m=edge + dy, wall_unc_m=0.05), T, "full")
        assert lb.label == ru.UNCERTAIN, dy
    u = ru.wall_unc(0.05)
    assert ru.label_shot(_o(wall_y_m=edge - u - 1e-6, wall_unc_m=0.05), T, "full").label == ru.GOOD
    assert ru.label_shot(_o(wall_y_m=edge + u + 1e-6, wall_unc_m=0.05), T, "full").label == ru.BAD
    lb = ru.label_shot(_o(bounce_y_m=ru.SHORT_LINE_M + ru.LENGTH_MARGIN_M + 0.05, bounce_unc_y_m=0.4), T, "full")
    assert lb.label == ru.UNCERTAIN and "length" in lb.why


def test_one_certain_fail_makes_a_shot_bad_even_if_another_component_is_unsure():
    lb = ru.label_shot(_o(wall_y_m=1.0, bounce_y_m=ru.SHORT_LINE_M + ru.LENGTH_MARGIN_M, bounce_unc_y_m=0.3), T,
                       "full")
    assert lb.label == ru.BAD


def test_missing_inputs_give_unlabelled_with_the_reason_never_good_or_bad():
    lb = ru.label_shot(_o(bounce_x_m=None, bounce_why="ball lost before a bounce"), T, "full")
    assert lb.label == ru.UNLABELLED and "ball lost before a bounce" in lb.why
    lb = ru.label_shot(_o(wall_y_m=float("nan"), wall_why="wall point not found: no turn"), T, "full")
    assert lb.label == ru.UNLABELLED and "front-wall point" in lb.why and "no turn" in lb.why
    # a certain wall failure with no bounce is still unlabelled under the full rule (no one-sided labels)
    assert ru.label_shot(_o(wall_y_m=0.6, bounce_y_m=None), T, "full").label == ru.UNLABELLED
    # the wall rule does not need a bounce
    assert ru.label_shot(_o(wall_y_m=0.6, bounce_y_m=None), T, "wall").label == ru.BAD


def test_labels_are_the_worst_of_the_inputs():
    assert ru.label_shot(_o(bounce_label="PREDICTED"), T, "full").data_label == "PREDICTED"
    assert ru.label_shot(_o(wall_label="PREDICTED"), T, "full").data_label == "PREDICTED"
    assert ru.label_shot(_o(wall_label="MOCK"), T, "full").data_label == "MOCK"
    assert ru.label_shot(_o(wall_label=None), T, "full").data_label == "PREDICTED"
    assert ru.label_shot(_o(), T, "full", session_mock=True).data_label == "MOCK"
    # the wall rule ignores the bounce's label
    assert ru.label_shot(_o(bounce_label="PREDICTED"), T, "wall").data_label == "MEASURED"


def test_below_the_tin_clearance_fails_even_near_a_low_target():
    low = ru.Target(0.8, 0.70)
    lb = ru.label_shot(_o(wall_y_m=0.55), low, "wall")
    assert lb.label == ru.BAD and lb.faults == ["height: low"]


def test_a_bounce_past_the_back_wall_is_never_good_and_one_hugging_the_side_wall_is_tightest():
    assert ru.label_shot(_o(bounce_y_m=10.2), T, "full").label == ru.BAD
    hug = ru.label_shot(_o(bounce_x_m=0.0), T, "full").components[2]
    assert hug.verdict == ru.PASS and hug.margin_m == ru.TIGHT_X_M
    assert ru.label_shot(_o(bounce_x_m=-0.2), T, "full").components[2].margin_m == ru.TIGHT_X_M


def test_score_is_the_worst_component_over_its_tolerance():
    lb = ru.label_shot(_o(wall_y_m=1.78 + 0.25), T, "full")
    assert math.isclose(lb.score, 0.5, abs_tol=1e-9)


def test_true_label_has_no_uncertainty_and_unknown_rule_is_refused():
    o = _o(wall_y_m=T.y_m + ru.HEIGHT_TOL_M - 0.001)
    assert ru.true_label(o, T, "full") == ru.GOOD
    with pytest.raises(ru.RuleError):
        ru.label_shot(o, T, "nope")


def test_rule_constants_are_the_pre_registered_ones():
    # changing any of these is a new rule: give it a new RULE_ID and say so in SHOTQ.md
    assert ru.RULE_ID == "shotq-straight-drive-v1"
    assert (ru.HEIGHT_TOL_M, ru.TIN_CLEAR_M, ru.WALL_X_TOL_M, ru.TIGHT_X_M, ru.LENGTH_MARGIN_M,
            ru.WALL_MAP_UNC_M) == (0.50, 0.15, 0.40, 0.70, 0.60, 0.03)
