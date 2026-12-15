"""combine stays apart: nothing imports it, it imports no other Ghost package, and its text follows the repo
rules. Owner: aryan."""

from __future__ import annotations

import ast
import re
from pathlib import Path

PKG = Path(__file__).resolve().parents[1]
SERVICES = PKG.parent
REPO = SERVICES.parent
DOC = REPO / "docs" / "frontier" / "COMBINE.md"
ALLOWED = {"numpy", "scipy", "pyarrow", "pytest", "combine"}
PAT = re.compile(r"^\s*(from\s+combine[\s.]|import\s+[^#\n]*\bcombine\b)|import_module\(\s*['\"]combine", re.M)


def _imports(path: Path) -> set[str]:
    out = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            out |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            out.add(node.module)
    return out


def _ghost_packages() -> set[str]:
    return {p.name for p in SERVICES.iterdir() if p.is_dir() and (p / "__init__.py").exists()} - {"combine"}


def test_nothing_outside_combine_imports_it():
    hits = [p for p in SERVICES.rglob("*.py") if PKG not in p.parents and ".venv" not in p.parts
            and PAT.search(p.read_text(encoding="utf-8", errors="ignore"))]
    assert hits == []
    assert PAT.search("from combine import board") and not PAT.search("# combine writes it")


def test_combine_imports_only_the_standard_library_numpy_scipy_and_pyarrow():
    ghost = _ghost_packages()
    assert {"coach", "report", "serve"} <= ghost
    for p in PKG.rglob("*.py"):
        for mod in _imports(p):
            top = mod.split(".")[0]
            assert top not in ghost, (p.name, mod)
            assert top in ALLOWED or top in __import__("sys").stdlib_module_names, (p.name, mod)
        if p.name != "test_isolation.py":
            text = p.read_text(encoding="utf-8")
            assert "import_module" not in text and "__import__" not in text, p.name


def test_text_rules():
    files = list(PKG.rglob("*.py")) + list((PKG / "cards").glob("*.json")) + [DOC]
    assert DOC.exists()
    for p in files:
        text = p.read_text(encoding="utf-8")
        assert chr(0x2014) not in text and chr(0x2013) not in text, p.name  # no em or en dashes
        if p.suffix != ".json":  # a card's strings can't wrap
            assert all(len(line) <= 120 for line in text.splitlines()), p.name
        if p.suffix == ".py" and p.name != "__init__.py":
            doc = ast.get_docstring(ast.parse(text)) or ""
            assert "Owner: aryan." in "\n".join(doc.splitlines()[:2]), p.name
    assert len((ast.get_docstring(ast.parse((PKG / "__init__.py").read_text())) or "").splitlines()) <= 10


def test_records_say_report_only_and_nothing_writes_into_the_repo():
    assert '"report_only": True' in (PKG / "board.py").read_text()
    cli = (PKG / "cli.py").read_text()
    assert 'OUT = REPO / "data" / "processed" / "combine"' in cli
    assert "data/processed/" in (REPO / ".gitignore").read_text()
