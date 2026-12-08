"""Tests that cues stays report only: nobody imports it, and it imports nothing it must not. Owner: aryan."""

from __future__ import annotations

import re
from pathlib import Path

SERVICES = Path(__file__).resolve().parents[2]
PACKAGE = SERVICES / "cues"
DOC = SERVICES.parent / "docs" / "frontier" / "CUES.md"
FORBIDDEN = ("reference", "coach.reference_tools", "coach.watch_both", "coach.trial_run", "coach.trial_log",
             "coach.env", "coach.cue", "anthropic", "requests", "urllib", "socket", "subprocess", "http",
             "fusion", "twoview", "racket", "ghostgen", "mechanics", "discovery", "onboarding", "population",
             "wristnet", "strike", "causal")


def _imports(text: str) -> list[str]:
    return re.findall(r"^\s*(?:from|import)\s+([\w.]+)", text, re.M)


def test_nothing_outside_the_package_imports_it():
    users = [p for p in SERVICES.rglob("*.py") if PACKAGE not in p.parents and ".venv" not in p.parts
             and any(m == "cues" or m.startswith("cues.") for m in _imports(p.read_text(errors="replace")))]
    assert users == []


def test_the_package_imports_nothing_forbidden():
    for p in PACKAGE.rglob("*.py"):
        for m in _imports(p.read_text()):
            assert not any(m == f or m.startswith(f + ".") for f in FORBIDDEN), (p.name, m)


def test_no_em_dashes_and_short_lines():
    files = list(PACKAGE.rglob("*.py")) + ([DOC] if DOC.exists() else [])
    for p in files:
        for i, line in enumerate(p.read_text().splitlines(), 1):
            assert chr(0x2014) not in line and chr(0x2013) not in line, (p.name, i)
            assert len(line) <= 120, (p.name, i)
    for p in PACKAGE.glob("*.py"):
        doc = p.read_text().split('"""')[1]
        assert "Owner: aryan." in doc, p.name
