"""Tests for cues.library: the wordings, the fix targets and the number gate (bar C6). Owner: aryan."""

from __future__ import annotations

import pytest

from coach.numbers import cue_problems
from coach.rules_fix import FIX_COLUMNS

from cues.core import MOCK, CuesError
from cues.library import (APPROVED, LIBRARY, add_reviewed, check_explanation, check_text, cues_for, target,
                          text_hash)


def test_every_wording_passes_the_repos_cue_check_and_is_mock():
    for fix, cues in LIBRARY.items():
        assert len(cues) >= 2
        assert len({c.hash for c in cues}) == len(cues)
        for c in cues:
            assert cue_problems(c.text) == []
            assert c.status == MOCK and c.reviewed_by is None
            assert c.id.startswith(f"{fix}:")


def test_targets_come_from_rules_fix_and_unmeasurable_fixes_have_no_cues():
    for fix, (column, sign) in FIX_COLUMNS.items():
        if column is None:
            assert fix not in LIBRARY
            with pytest.raises(CuesError, match="can't be measured"):
                target(fix)
        else:
            assert fix in LIBRARY
            assert target(fix) == (column, 1 if sign > 0 else -1)
    with pytest.raises(CuesError, match="not a fix"):
        target("swing_better")


@pytest.mark.parametrize("text", [
    "Turn your shoulders 12 degrees further.",
    "Aim for 7.5 more degrees of turn.",
    "Rotate an extra twelve degrees.",
    "Hit it 20% harder.",
    "Keep the elbow at 145.",
    "Turn your shoulders twenty-five degrees more.",
    "Turn your shoulders twenty\u2011five degrees more.",
    "Bend the elbow thirty-five degrees.",
    "Turn twenty-five more.",
    "Turn your shoulders by twentyfive degrees.",
    "Turn further, about forty-ish degrees.",
    "Turn your shoulders a dozen degrees more.",
    "Turn your shoulders twice as far.",
    "Turn your shoulders one more degree.",
    "Turn \u00bd a turn more.",
    "Turn your shoulders by \u2163 degrees.",
    "Turn your shoulders XX degrees more.",
])
def test_c6_a_claude_style_text_with_an_invented_number_is_refused(text):
    with pytest.raises(CuesError, match="number"):
        check_text(text)
    with pytest.raises(CuesError, match="number"):
        add_reviewed(LIBRARY, "turn_shoulders_more", text, reviewed_by="aryan")


def test_add_reviewed_needs_a_person_and_never_changes_the_input():
    before = dict(LIBRARY)
    with pytest.raises(CuesError, match="reviewed_by"):
        add_reviewed(LIBRARY, "turn_shoulders_more", "Wind up the shoulders early.", reviewed_by=" ")
    new = add_reviewed(LIBRARY, "turn_shoulders_more", "Wind up the shoulders early.", reviewed_by="aryan")
    assert LIBRARY == before
    added = new["turn_shoulders_more"][-1]
    assert added.status == APPROVED and added.reviewed_by == "aryan" and added.id == "turn_shoulders_more:e"
    with pytest.raises(CuesError, match="already"):
        add_reviewed(new, "turn_shoulders_more", "wind up   the shoulders EARLY.", reviewed_by="aryan")
    with pytest.raises(CuesError, match="one sentence"):
        add_reviewed(LIBRARY, "bend_elbow", "Bend it. Then swing.", reviewed_by="aryan")


def test_explanations_may_quote_only_computed_numbers():
    check_explanation("Your turn rose 3.5 deg after this cue.", [3.5, 1.25])
    with pytest.raises(CuesError, match="not computed"):
        check_explanation("Your turn rose 4.5 deg after this cue.", [3.5, 1.25])


def test_text_hash_ignores_case_and_spacing_only():
    assert text_hash("Keep  the wrist firm.") == text_hash("keep the wrist FIRM.")
    assert text_hash("Keep the wrist firm.") != text_hash("Keep the wrist loose.")
    assert cues_for("firm_wrist")[0].hash == text_hash("Keep the wrist firm through contact.")
