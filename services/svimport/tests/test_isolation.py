"""svimport stays apart: nothing imports it, it imports no package that forbids importers or measures, and its
text follows the repo rules. Owner: aryan."""

from __future__ import annotations

import ast
import re
from pathlib import Path

PKG = Path(__file__).resolve().parents[1]
SERVICES = PKG.parent
REPO = SERVICES.parent
DOC = REPO / "docs" / "frontier" / "SVIMPORT.md"
# packages whose own tests forbid any importer, or that measure or coach (serve's court numbers and fixpolicy's
# gate are copied, with tests on the copies)
FORBIDDEN = {"shotq", "serve", "fixpolicy", "equiplab", "feasible", "cues", "measure", "bounce", "mapclick",
             "acoustic", "pipeline", "reference", "coach.agent", "causal", "ghostgen", "discovery", "mechanics",
             "onboarding", "teachloop", "plantfault", "placement", "courtunit", "autocal", "visionprops",
             "wristlive", "bowltarget", "trial", "anthropic", "requests", "socket", "urllib"}
IMPORTER = re.compile(r"^\s*(from\s+svimport\b|import\s+[^#\n]*\bsvimport\b)|import_module\(\s*['\"]svimport", re.M)
LINE_IMPORT = re.compile(r"^\s*(?:from|import)\s+([\w.]+)", re.M)


def test_nothing_outside_the_package_imports_it():
    users = [p for p in SERVICES.rglob("*.py") if PKG not in p.parents and ".venv" not in p.parts
             and IMPORTER.search(p.read_text(encoding="utf-8", errors="ignore"))]
    assert users == []


def test_it_imports_nothing_forbidden_even_in_prose():
    for p in PKG.rglob("*.py"):
        text = p.read_text(encoding="utf-8")
        for m in LINE_IMPORT.findall(text):
            assert not any(m == f or m.startswith(f + ".") for f in FORBIDDEN), (p.name, m)
        if p.name != "test_isolation.py":
            assert "import_module" not in text and "__import__" not in text, p.name


def test_text_rules():
    files = list(PKG.rglob("*.py")) + [DOC, PKG / "columns.yaml"]
    assert DOC.exists()
    for p in files:
        text = p.read_text(encoding="utf-8")
        assert chr(0x2014) not in text and chr(0x2013) not in text, p.name
        assert all(len(line) <= 120 for line in text.splitlines()), p.name
        if p.suffix == ".py":
            doc = ast.get_docstring(ast.parse(text)) or ""
            assert "Owner: aryan." in "\n".join(doc.splitlines()[:2]), p.name
    assert "Owner: aryan." in (PKG / "columns.yaml").read_text().splitlines()[0]


def test_the_doc_names_the_sources_and_the_label():
    text = DOC.read_text(encoding="utf-8")
    for must in ("github.com/guptrishi01/rally-ai", "github.com/Kazukich/SwingVisionSight", "IMPORTED", "MEASURED",
                 "ASSUMED", "bounces.csv", "t_bounce_s", "sv_call", "15.7"):
        assert must in text, must
