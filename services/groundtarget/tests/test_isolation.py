"""groundtarget stays apart: report only, nothing in Ghost imports it, it reads rallytrack only through its files and
imports no other frontier package, and its text follows the repo rules. Owner: aryan."""

from __future__ import annotations

import ast
import re
from pathlib import Path

PKG = Path(__file__).resolve().parents[1]
SERVICES = PKG.parent
REPO = SERVICES.parent
DOC = REPO / "docs" / "frontier" / "GROUNDTARGET.md"
WEB = REPO / "app" / "ghost" / "target" / "groundstrokes"
ALLOWED_SERVICES = {"groundtarget", "report"}  # report: its ledger, number check and page look, as cricketpack
SERVICE_PACKAGES = {p.name for p in SERVICES.iterdir() if (p / "__init__.py").is_file()}
PAT = re.compile(r"^\s*(from\s+groundtarget[\s.]|import\s+[^#\n]*\bgroundtarget\b)|import_module\(\s*['\"]groundtarget",
                 re.M)


def _imports(path: Path) -> set[str]:
    out = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            out |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            out.add(node.module)
    return out


def test_nothing_outside_groundtarget_imports_it():
    files = [p for p in SERVICES.rglob("*.py") if PKG not in p.parents and ".venv" not in p.parts]
    files += list((REPO / "scripts").rglob("*.py"))
    hits = [p for p in files if PAT.search(p.read_text(encoding="utf-8", errors="ignore"))]
    assert hits == []


def test_measure_coach_pipeline_and_the_trials_do_not_import_it():
    roots = [SERVICES / d for d in ("measure", "coach", "pipeline", "model")]
    files = [p for r in roots for p in r.rglob("*.py")] + list((REPO / "scripts").glob("*trial*.py"))
    assert files
    for p in files:
        assert not any(m.split(".")[0] == "groundtarget" for m in _imports(p)), p


def test_it_reads_rallytrack_only_through_its_files_and_imports_no_other_service():
    for p in PKG.rglob("*.py"):
        text = p.read_text(encoding="utf-8")
        assert "tests" in p.relative_to(PKG).parts or ("import_module" not in text and "__import__" not in text), p
        for mod in _imports(p):
            top = mod.split(".")[0]
            assert top != "rallytrack", (p.name, mod)
            if top in SERVICE_PACKAGES:
                assert top in ALLOWED_SERVICES, (p.name, mod)
                if top == "report":
                    assert mod in ("report", "report.check", "report.ledger", "report.page"), (p.name, mod)


def test_text_rules():
    files = list(PKG.rglob("*.py")) + [DOC] + [p for p in WEB.rglob("*") if p.suffix in (".ts", ".tsx")]
    assert DOC.exists() and len(files) > 15
    for p in files:
        text = p.read_text(encoding="utf-8")
        assert chr(0x2014) not in text and chr(0x2013) not in text, p.name  # no em or en dashes
        if p.suffix == ".py" or p.suffix == ".md":
            assert all(len(line) <= 120 for line in text.splitlines()), p.name
        if p.suffix == ".py" and p.name != "__init__.py" or p == PKG / "__init__.py":
            doc = ast.get_docstring(ast.parse(text)) or ""
            assert "Owner: aryan." in "\n".join(doc.splitlines()[:2]), p.name
            assert "from __future__ import annotations" in text or p.name == "__init__.py", p.name


def test_only_python_files_in_the_package():
    others = [p.name for p in PKG.rglob("*") if p.is_file() and p.suffix != ".py" and "__pycache__" not in p.parts]
    assert others == []
