"""tactics stays apart: measure, the coach, the pipeline and the trial code never import it, it reads rallytrack,
svimport and fixpolicy only as files, and its text follows the repo rules. Owner: aryan."""

from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parents[1]
SERVICES = PKG.parent
REPO = SERVICES.parent
DOC = REPO / "docs" / "frontier" / "TACTICS.md"
PRODUCT = ("measure", "coach", "pipeline", "trial")
ALLOWED = {"report", "report.ledger", "report.check", "report.page", "numpy", "scipy", "yaml", "pytest"}
IMPORTER = re.compile(r"^\s*(from\s+tactics\b|import\s+[^#\n]*\btactics\b)|import_module\(\s*['\"]tactics", re.M)
LINE_IMPORT = re.compile(r"^\s*(?:from|import)\s+([\w.]+)", re.M)


def _imports(path: Path) -> set[str]:
    out = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            out |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            out.add(node.module)
    return out


def test_measure_coach_pipeline_and_trial_never_import_it():
    roots = [SERVICES / r for r in PRODUCT if (SERVICES / r).is_dir()]
    roots += [p for p in SERVICES.iterdir() if p.is_dir() and "trial" in p.name]
    files = [p for r in roots for p in r.rglob("*.py")] + sorted((REPO / "scripts").glob("*trial*.py"))
    assert len(roots) >= 3 and files
    for p in files:
        assert not IMPORTER.search(p.read_text(encoding="utf-8", errors="ignore")), p


def test_nothing_outside_the_package_imports_it():
    users = [p for p in SERVICES.rglob("*.py") if PKG not in p.parents and ".venv" not in p.parts
             and IMPORTER.search(p.read_text(encoding="utf-8", errors="ignore"))]
    assert users == []
    assert IMPORTER.search("from tactics import page") and not IMPORTER.search("# the tactics package")


def test_it_imports_only_the_report_look_and_libraries():
    for p in PKG.rglob("*.py"):
        text = p.read_text(encoding="utf-8")
        for mod in _imports(p):
            top = mod.split(".")[0]
            if top == "tactics" or top in sys.stdlib_module_names:
                continue
            assert mod in ALLOWED, (p.name, mod)
        for m in LINE_IMPORT.findall(text):  # any line, docstrings too, as other packages' tests read them
            assert m.split(".")[0] not in ("rallytrack", "svimport", "fixpolicy", "serve", "measure", "coach",
                                           "pipeline", "anthropic", "requests", "socket"), (p.name, m)
        if p.name != "test_isolation.py":
            assert "import_module" not in text and "__import__" not in text, p.name


def test_text_rules():
    assert DOC.exists()
    for p in list(PKG.rglob("*.py")) + [DOC]:
        text = p.read_text(encoding="utf-8")
        assert chr(0x2014) not in text and chr(0x2013) not in text, p.name  # no em or en dashes
        assert all(len(line) <= 120 for line in text.splitlines()), p.name
        if p.suffix == ".py":
            doc = ast.get_docstring(ast.parse(text)) or ""
            assert "Owner: aryan." in "\n".join(doc.splitlines()[:3]), p.name
    assert "Owner: aryan." in DOC.read_text(encoding="utf-8")


def test_only_python_files_in_the_package():
    others = [p.name for p in PKG.rglob("*") if p.is_file() and p.suffix != ".py" and "__pycache__" not in p.parts]
    assert others == []
