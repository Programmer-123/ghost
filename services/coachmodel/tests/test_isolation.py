"""coachmodel stays apart: nothing imports it, it imports no other report-only package, torch only in net.py, and
its text follows the repo rules. Owner: aryan."""

from __future__ import annotations

import ast
import re
from pathlib import Path

PKG = Path(__file__).resolve().parents[1]
SERVICES = PKG.parent
REPO = SERVICES.parent
DOC = REPO / "docs" / "frontier" / "COACHMODEL.md"
# report-only or measuring packages this one must never import (their own tests forbid any importer)
FORBIDDEN = {"fixpolicy", "plantfault", "teachloop", "strike", "cues", "population", "gradphys", "feasible", "causal",
             "mechanics", "discovery", "ghostgen", "onboarding", "shotq", "serve", "targetmode", "courtunit",
             "fusion", "twoview", "racket", "wristnet", "reference", "coach", "measure", "pipeline", "model",
             "autocal", "bounce", "mapclick", "placement", "visionprops", "wristlive", "anthropic", "requests",
             "socket", "subprocess", "urllib", "http"}
IMPORTER = re.compile(r"^\s*(from\s+coachmodel\b|import\s+[^#\n]*\bcoachmodel\b)|import_module\(\s*['\"]coachmodel",
                      re.M)
LINE_IMPORT = re.compile(r"^\s*(?:from|import)\s+([\w.]+)", re.M)


def test_nothing_outside_the_package_imports_it():
    users = [p for p in SERVICES.rglob("*.py") if PKG not in p.parents and ".venv" not in p.parts
             and IMPORTER.search(p.read_text(encoding="utf-8", errors="ignore"))]
    assert users == []
    assert IMPORTER.search("from coachmodel import sim") and not IMPORTER.search("# the coachmodel package")


def test_it_imports_nothing_forbidden_even_in_prose():
    for p in PKG.rglob("*.py"):
        text = p.read_text(encoding="utf-8")
        for m in LINE_IMPORT.findall(text):  # any line, docstrings included, as other packages' tests read them
            assert not any(m == f or m.startswith(f + ".") for f in FORBIDDEN), (p.name, m)
        if p.name != "test_isolation.py":
            assert "import_module" not in text and "__import__" not in text, p.name
            # spelled in pieces so this file itself does not trip the onboarding and causal tests' text scans
            for bad in ("suggest_next" + "_block", "from " + "causal", "import " + "causal"):
                assert bad not in text, (p.name, bad)
        if p.name not in ("net.py", "test_methods.py", "zoo_net.py", "test_zoo_net.py"):  # zoo_net: phase 2
            assert not re.search(r"^\s*(from|import)\s+torch\b", text, re.M), p.name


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
            assert "from __future__ import annotations" in text, p.name
