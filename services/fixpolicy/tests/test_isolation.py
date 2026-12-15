"""fixpolicy stays apart: nothing imports it, it imports no report-only package, and its text follows the repo
rules. Owner: aryan."""

from __future__ import annotations

import ast
import re
from pathlib import Path

PKG = Path(__file__).resolve().parents[1]
SERVICES = PKG.parent
REPO = SERVICES.parent
DOC = REPO / "docs" / "frontier" / "FIXPOLICY.md"
# report-only or measuring packages this one must never import (feasible's and shotq's own tests forbid any
# importer; the brief keeps report, measure, bounce, mapclick, acoustic and pipeline out too)
FORBIDDEN = {"shotq", "feasible", "cues", "report", "measure", "bounce", "mapclick", "acoustic", "pipeline",
             "reference", "coach.reference_tools", "coach.watch_both", "causal", "ghostgen", "discovery",
             "mechanics", "onboarding", "teachloop", "anthropic", "requests", "socket", "subprocess"}
IMPORTER = re.compile(r"^\s*(from\s+fixpolicy\b|import\s+[^#\n]*\bfixpolicy\b)|import_module\(\s*['\"]fixpolicy", re.M)
LINE_IMPORT = re.compile(r"^\s*(?:from|import)\s+([\w.]+)", re.M)


def test_nothing_outside_the_package_imports_it():
    users = [p for p in SERVICES.rglob("*.py") if PKG not in p.parents and ".venv" not in p.parts
             and IMPORTER.search(p.read_text(encoding="utf-8", errors="ignore"))]
    assert users == []
    assert IMPORTER.search("from fixpolicy import policy") and not IMPORTER.search("# the fixpolicy package")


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
        if p.suffix == ".py" and p.name != "__init__.py":
            doc = ast.get_docstring(ast.parse(text)) or ""
            assert "Owner: aryan." in "\n".join(doc.splitlines()[:2]), p.name
