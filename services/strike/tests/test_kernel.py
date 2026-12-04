"""The kernel on its own: labels, gates, usable strikes, lint, and K5 (no sport in the kernel). Owner: aryan."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from strike.checks import compare, k5_imports, k5_lint, k5_report_only, k5_words
from strike.kernel.data import build
from strike.kernel.event import MEASURED, MOCK, PREDICTED, StrikeError, StrikeEvent, combined_label, prediction_label
from strike.kernel.lint import lint
from strike.kernel.pack import Feature, Gate
from strike.packs import golf_iron


def _strike(i: int, block: str = "b1", session: str = "s1", label: str = MOCK, **change: object) -> StrikeEvent:
    features = {c: 1.0 + i + j for j, c in enumerate(golf_iron.PACK.feature_names)}
    outcomes = {c: 2.0 * i + j for j, c in enumerate(golf_iron.PACK.outcome_names)}
    for k, v in change.items():
        (features if k in features else outcomes)[k] = v
    return StrikeEvent(id=f"x{i}", player="p", session=session, block=block, time=None, features=features,
                       outcomes=outcomes, quality={}, label=label)


def test_labels() -> None:
    with pytest.raises(StrikeError, match="label"):
        _strike(0, label="GUESSED")
    assert combined_label([MOCK, MEASURED]) == MOCK
    assert combined_label([MEASURED, MEASURED]) == MEASURED
    with pytest.raises(StrikeError, match="PREDICTED"):
        combined_label([MEASURED, PREDICTED])
    assert prediction_label(MEASURED) == PREDICTED
    assert prediction_label(MOCK) == MOCK


def test_gates_take_the_bool_true_only() -> None:
    clean = Gate("clean", True, "not clean")
    assert clean.passes(True)
    assert not clean.passes(1) and not clean.passes(np.True_) and not clean.passes(None)
    drive = Gate("event", "drive", "not a drive", default="drive")
    assert drive.passes("drive") and not drive.passes(None) and not drive.passes("shadow")


def test_build_leaves_out_gaps_and_holds_out_blocks() -> None:
    strikes = [_strike(i, block=f"b{i % 3}") for i in range(9)]
    strikes[4] = _strike(4, block="b1", club_speed_mps=float("nan"))
    strikes[5] = _strike(5, block="b2", carry_m=None)
    data = build(golf_iron.PACK, strikes)
    assert data.n == 7 and data.label == MOCK
    assert data.counts["dropped"] == {"missing a feature or outcome": 2, "no club_speed_mps": 1, "no carry_m": 1}
    assert data.groups.tolist() == ["b0", "b1", "b2", "b0", "b0", "b1", "b2"]
    two = build(golf_iron.PACK, strikes[:3] + [_strike(9, block="b0", session="s2")])
    assert two.groups.tolist() == ["s1/b0", "s1/b1", "s1/b2", "s2/b0"]
    with pytest.raises(StrikeError, match="usable"):
        build(golf_iron.PACK, strikes[4:6])
    with pytest.raises(StrikeError, match="not features or outcomes"):
        build(golf_iron.PACK, strikes, features=("elbow",))


def test_k5_the_kernel_names_no_sport_and_imports_no_pack() -> None:
    for check in (k5_words(), k5_imports(), k5_report_only()):
        assert check.status == "PASS", check.line()


def test_k5_every_pack_lints_clean() -> None:
    assert k5_lint().status == "PASS"


def test_lint_names_what_a_pack_lacks() -> None:
    bad = replace(golf_iron.PACK, features=(Feature("speed", "", "", True, "", "Faster."),)
                  + golf_iron.PACK.features[1:])
    problems = " | ".join(lint(bad))
    for words in ("no unit", "no sensor", "no cue to lower it", "no safe range", "not features of the pack"):
        assert words in problems


def test_compare_finds_any_difference() -> None:
    a = {"x": np.array([1.0, np.nan]), "n": 3, "ok": True, "name": "b1"}
    assert compare(a, {"x": np.array([1.0, np.nan]), "n": 3, "ok": True, "name": "b1"}).problems == []
    assert compare(a, {**a, "x": np.array([1.0 + 1e-6, np.nan])}).largest == pytest.approx(1e-6)
    assert compare(a, {**a, "x": np.array([1.0, 2.0])}).problems
    assert compare(a, {**a, "ok": False}).problems
    assert compare(a, {"x": a["x"]}).problems
