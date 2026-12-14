"""Tests that shotq stays report only: nobody imports it, it imports nothing forbidden, style. Owner: aryan."""

from __future__ import annotations

import re
from pathlib import Path

SERVICES = Path(__file__).resolve().parents[2]
PACKAGE = SERVICES / "shotq"
DOC = SERVICES.parent / "docs" / "frontier" / "SHOTQ.md"
FORBIDDEN = ("reference", "coach.reference_tools", "coach.watch_both", "coach.trial_run", "coach.trial_log",
             "coach.env", "coach.cue", "coach.agent", "coach.session_agent", "anthropic", "requests", "urllib",
             "socket", "subprocess", "http", "bounce", "fusion", "twoview", "racket", "ghostgen", "mechanics",
             "discovery", "onboarding", "population", "wristnet", "strike", "causal", "cues", "autocal",
             "balltrack", "serve", "feasible", "visionprops", "bodymesh", "synthview", "gradphys", "wristlive",
             "soundprint")


def _imports(text: str) -> list[str]:
    return re.findall(r"^\s*(?:from|import)\s+([\w.]+)", text, re.M)


def test_nothing_outside_the_package_imports_it():
    users = [p for p in SERVICES.rglob("*.py") if PACKAGE not in p.parents and ".venv" not in p.parts
             and any(m == "shotq" or m.startswith("shotq.") for m in _imports(p.read_text(errors="replace")))]
    assert users == []


def test_the_package_imports_nothing_forbidden():
    for p in PACKAGE.rglob("*.py"):
        for m in _imports(p.read_text()):
            assert not any(m == f or m.startswith(f + ".") for f in FORBIDDEN), (p.name, m)


def test_no_em_dashes_short_lines_and_owner_lines():
    files = list(PACKAGE.rglob("*.py")) + ([DOC] if DOC.exists() else [])
    for p in files:
        for i, line in enumerate(p.read_text().splitlines(), 1):
            assert chr(0x2014) not in line and chr(0x2013) not in line, (p.name, i)
            if p.suffix == ".py":
                assert len(line) <= 120, (p.name, i)
    for p in list(PACKAGE.glob("*.py")) + list((PACKAGE / "tests").glob("test_*.py")):
        if p.name == "__init__.py":
            continue
        doc = p.read_text().split('"""')[1]
        assert "Owner: aryan." in doc, p.name


def test_every_output_says_report_only():
    text = "\n".join(p.read_text() for p in PACKAGE.glob("*.py"))
    assert '"report_only": True' in text
