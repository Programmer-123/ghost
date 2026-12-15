"""equiplab stays apart: nothing imports it, it imports no package that forbids importers or measures, its text
follows the repo rules, and what it writes is report only. Owner: aryan."""

from __future__ import annotations

import ast
import re
from pathlib import Path

PKG = Path(__file__).resolve().parents[1]
SERVICES = PKG.parent
REPO = SERVICES.parent
DOC = REPO / "docs" / "frontier" / "EQUIPLAB.md"
# packages whose own tests forbid any importer, or that measure or coach: never imported here (shotq and serve
# run in their own process; fixpolicy's statistics and serve's zone rule are copied with tests on the copy)
FORBIDDEN = {"shotq", "serve", "fixpolicy", "feasible", "cues", "measure", "bounce", "mapclick", "acoustic",
             "pipeline", "reference", "coach.reference_tools", "coach.watch_both", "coach.agent", "causal",
             "ghostgen", "discovery", "mechanics", "onboarding", "teachloop", "plantfault", "placement",
             "courtunit", "autocal", "visionprops", "wristlive", "bowltarget", "trial", "anthropic", "requests",
             "socket"}
IMPORTER = re.compile(r"^\s*(from\s+equiplab\b|import\s+[^#\n]*\bequiplab\b)|import_module\(\s*['\"]equiplab", re.M)
LINE_IMPORT = re.compile(r"^\s*(?:from|import)\s+([\w.]+)", re.M)


def test_nothing_outside_the_package_imports_it():
    users = [p for p in SERVICES.rglob("*.py") if PKG not in p.parents and ".venv" not in p.parts
             and IMPORTER.search(p.read_text(encoding="utf-8", errors="ignore"))]
    assert users == []
    assert IMPORTER.search("from equiplab import plan") and not IMPORTER.search("# the equiplab package")


def test_it_imports_nothing_forbidden_even_in_prose():
    for p in PKG.rglob("*.py"):
        text = p.read_text(encoding="utf-8")
        for m in LINE_IMPORT.findall(text):  # any line, docstrings included, as other packages' tests read them
            assert not any(m == f or m.startswith(f + ".") for f in FORBIDDEN), (p.name, m)
        if p.name != "test_isolation.py":
            assert "import_module" not in text and "__import__" not in text, p.name
            # spelled in pieces so this file itself does not trip the onboarding and causal tests' text scans
            assert "suggest_next" + "_block" not in text and "from " + "causal" not in text, p.name


def test_text_rules():
    files = list(PKG.rglob("*.py")) + [DOC]
    assert DOC.exists()
    for p in files:
        text = p.read_text(encoding="utf-8")
        assert chr(0x2014) not in text and chr(0x2013) not in text, p.name
        assert all(len(line) <= 120 for line in text.splitlines()), p.name
        if p.suffix == ".py":
            doc = ast.get_docstring(ast.parse(text)) or ""
            assert "Owner: aryan." in "\n".join(doc.splitlines()[:2]), p.name


def test_what_it_writes_is_report_only(written):
    for case in written.values():
        assert case["plan"]["report_only"] is True and case["json"]["report_only"] is True
        assert "Report only" in case["html"]
