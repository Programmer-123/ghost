"""suggest_next_block: declared in the repo's tool style, answers in plain words, wired in nowhere. Owner: aryan."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

import onboarding
from coach.hits import HitTable
from model import synthetic
from onboarding.bayes import MC
from onboarding.tool import SUGGEST_NEXT_BLOCK, SuggestError, suggest_next_block


@pytest.fixture(scope="module")
def partial():
    t = synthetic.session(per_block=10)
    rows = [r for r in t.rows if r["block"] in ("normal", "slow", "hard")]
    return HitTable(session=t.session, rows=rows, source=t.source, mock=True, geometry=t.geometry,
                    geometry_label=t.geometry_label, player=t.player)


def test_the_schema_follows_the_repo_tool_style():
    assert set(SUGGEST_NEXT_BLOCK) == {"name", "description", "input_schema"}
    schema = SUGGEST_NEXT_BLOCK["input_schema"]
    assert schema["type"] == "object" and schema["additionalProperties"] is False
    assert "remaining_blocks" in schema["properties"] and "required" not in schema
    json.dumps(SUGGEST_NEXT_BLOCK)


def test_a_suggestion_from_the_session_so_far(partial):
    out = suggest_next_block(partial, mc=MC(designs=2, outer=4, inner=64, now=1024))
    assert out["block"] in ("early", "late", "open", "closed", "big-turn", "arm-only", "normal-2")
    assert out["runner_up"]["block"] != out["block"]
    assert out["expected_information_gain"]["unit"] == "bits" and out["label"] == "MOCK"
    assert out["report_only"] is True and out["block"] in out["reason"] and "\u2014" not in out["reason"]


def test_blocks_already_played_or_unknown_are_refused(partial):
    with pytest.raises(SuggestError):
        suggest_next_block(partial, remaining_blocks=["normal"])
    with pytest.raises(SuggestError):
        suggest_next_block(partial, remaining_blocks=["moon"])


def test_the_tool_is_imported_nowhere_outside_the_package():
    services = Path(onboarding.__file__).resolve().parents[1]
    pattern = re.compile(r"^\s*(from|import)\s+onboarding\b|suggest_next_block", re.M)
    for f in services.rglob("*.py"):
        parts = f.relative_to(services).parts
        if parts[0] == "onboarding" or any(p.startswith(".") or p in ("site-packages", "__pycache__") for p in parts):
            continue
        assert not pattern.search(f.read_text(encoding="utf-8", errors="ignore")), f"{f} imports onboarding"
