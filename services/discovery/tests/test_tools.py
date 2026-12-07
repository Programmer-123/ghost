"""The four tools: no output depends on an outcome except the verdict word (D5), budget and logging rules.

All data MOCK. Owner: aryan.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from discovery import simulate
from discovery.day import Outcomes
from discovery.errors import ToolInputError
from discovery.tests.conftest import Setup
from discovery.validate import _mask

ROLES = ("true_swing", "true_sound", "near_watch", "noise_sound", "block_proxy_noisy", "exact_duplicate")


def _transcript(folder: Path, shuffle: bool) -> tuple[list[str], list[str]]:
    s = Setup(folder, seed=21)
    if shuffle:
        order = np.random.default_rng(21).permutation(s.day.n)
        s.gate._test._outcomes = Outcomes(s.outcomes.names, s.outcomes.values[order])
    outputs: list[Any] = [s.tools.describe_data()]
    for role in ROLES:
        made = s.scripted(role)
        outputs.append(s.tools.try_instrument(made.instrument.code))
        ins = made.instrument
        verdict = s.tools.propose_instrument(ins.name, ins.description, ins.hypothesis, ins.outcome, ins.code)
        s.bench.book[verdict["proposal"]] = made
        outputs.append(verdict)
    outputs.append(s.tools.try_instrument("import os\n\ndef instrument(swing, watch):\n    return 1.0\n"))
    outputs.append(s.tools.registry_summary(include_code=True))
    values = [json.dumps(ev.get("values")) for _, ev in sorted(s.registry.evaluations().items())]
    return [json.dumps(_mask(o), sort_keys=True) for o in outputs], values


def test_shuffling_the_outcomes_changes_no_tool_output_but_the_verdict_word(tmp_path: Path) -> None:
    a, va = _transcript(tmp_path / "a", shuffle=False)
    b, vb = _transcript(tmp_path / "b", shuffle=True)
    assert a == b and va == vb and len(a) == 2 + 2 * len(ROLES) + 1


def test_the_verdict_word_does_depend_on_the_outcomes(tmp_path: Path) -> None:
    """The control for the test above: the masked word is the part that moves, so masking it is not a no-op."""
    plain = Setup(tmp_path / "a", seed=21)
    shuffled = Setup(tmp_path / "b", seed=21)
    order = np.random.default_rng(21).permutation(shuffled.day.n)
    shuffled.gate._test._outcomes = Outcomes(shuffled.outcomes.names, shuffled.outcomes.values[order])
    assert plain.propose("true_swing")["status"] == "screened_in"
    assert shuffled.propose("true_swing")["status"] == "screened_out"


def test_try_instrument_returns_only_descriptive_statistics(setup: Setup) -> None:
    out = setup.tools.try_instrument(setup.scripted("true_swing").instrument.code)
    assert set(out) == {"ran", "count", "missing", "errors", "first_error", "mean", "sd", "min", "max",
                        "correlations", "label", "report_only"}
    assert [c["feature"] for c in out["correlations"]] == list(setup.day.feature_names)
    assert out["label"] == "MOCK" and out["report_only"] is True and not setup.registry.proposals()


def test_no_tool_output_carries_a_p_value_or_a_statistic(setup: Setup) -> None:
    for role in ("true_swing", "noise_sound", "exact_duplicate"):
        setup.propose(role)
    text = json.dumps([setup.tools.describe_data(), setup.tools.registry_summary(include_code=True)])
    for word in ("p_value", "statistic", "level", "direction", "speed_launch_mps\": [", "values"):
        assert word not in text


def test_the_budget_and_bad_fields_are_refused_without_logging(tmp_path: Path) -> None:
    s = Setup(tmp_path, budget=1)
    made = s.scripted("true_swing")
    ins = made.instrument
    with pytest.raises(ToolInputError, match="outcome"):
        s.tools.propose_instrument(ins.name, ins.description, ins.hypothesis, "ball_speed", ins.code)
    with pytest.raises(ToolInputError, match="name"):
        s.tools.propose_instrument("", ins.description, ins.hypothesis, ins.outcome, ins.code)
    assert not s.registry.proposals()
    s.tools.propose_instrument(ins.name, ins.description, ins.hypothesis, ins.outcome, ins.code)
    with pytest.raises(ToolInputError, match="budget"):
        s.tools.propose_instrument(ins.name, ins.description, ins.hypothesis, ins.outcome, ins.code + "\n")
    assert len(s.registry.proposals()) == 1 and s.tools.left == 0


def test_refused_code_is_still_logged_as_a_failed_proposal(setup: Setup) -> None:
    verdict = setup.tools.propose_instrument("hostile", "reads a file", "none", simulate.OUTCOME,
                                             "def instrument(swing, watch):\n    return float(len(open('x').read()))\n")
    assert verdict["status"] == "failed" and "refused before running" in verdict["reason"]
    rec = setup.registry.evaluations()[verdict["proposal"]]
    assert rec["status"] == "failed" and rec["tested"] is False


def test_describe_data_names_the_layout_and_the_nine_features(setup: Setup) -> None:
    out = setup.tools.describe_data()
    assert out["hits"] == setup.day.n and len(out["existing_features"]) == 9
    assert "sound" in out and "joints" in out["swing"] and out["proposals_left"] == setup.tools.left
