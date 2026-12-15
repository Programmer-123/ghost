"""courtunit stays apart: nothing imports it, it imports no frontier package, and its text follows the repo rules.
Owner: aryan."""

from __future__ import annotations

import ast
import re
from pathlib import Path

PKG = Path(__file__).resolve().parents[1]
SERVICES = PKG.parent
REPO = SERVICES.parent
DOC = REPO / "docs" / "frontier" / "COURTUNIT.md"
FORBIDDEN = {"autocal", "mapclick", "bounce", "placement", "twoview", "shotq", "coach", "pipeline", "reference",
             "fusion", "racket", "ghostgen", "mechanics", "discovery", "onboarding", "population", "wristnet",
             "strike", "balltrack", "visionprops", "feasible", "cues", "soundprint", "gradphys", "causal", "bodymesh",
             "wristlive", "synthview", "serve", "anthropic", "requests", "torch", "jax", "numba"}
PAT = re.compile(r"^\s*(from\s+courtunit[\s.]|import\s+[^#\n]*\bcourtunit\b)", re.M)


def _imports(path: Path) -> set[str]:
    out = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            out |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            out.add(node.module)
    return out


def test_nothing_outside_courtunit_imports_it():
    hits = [p for p in SERVICES.rglob("*.py") if PKG not in p.parents and ".venv" not in p.parts
            and PAT.search(p.read_text(encoding="utf-8", errors="ignore"))]
    assert hits == []


def test_courtunit_imports_nothing_forbidden():
    for p in PKG.rglob("*.py"):
        for mod in _imports(p):
            assert not any(mod == f or mod.startswith(f + ".") for f in FORBIDDEN), (p.name, mod)


def test_text_rules():
    files = list(PKG.rglob("*.py")) + [DOC]
    assert DOC.exists()
    for p in files:
        text = p.read_text(encoding="utf-8")
        assert chr(0x2014) not in text, p.name
        assert all(len(line) <= 120 for line in text.splitlines()), p.name
        if p.suffix == ".py" and p.name != "__init__.py":
            doc = ast.get_docstring(ast.parse(text)) or ""
            assert "Owner: aryan." in "\n".join(doc.splitlines()[:2]), p.name
