"""placement stays apart: nothing imports it, it imports no frontier package (bounce, mapclick and measure only run
in agreement.py's child process), and its text follows the repo rules. Owner: aryan."""

from __future__ import annotations

import ast
import re
from pathlib import Path

PKG = Path(__file__).resolve().parents[1]
SERVICES = PKG.parent
REPO = SERVICES.parent
DOC = REPO / "docs" / "frontier" / "PLACEMENT.md"
FORBIDDEN = {"bounce", "mapclick", "measure", "coach", "pipeline", "reference", "fusion", "twoview", "racket",
             "ghostgen", "mechanics", "discovery", "onboarding", "population", "wristnet", "strike", "autocal",
             "balltrack", "visionprops", "feasible", "cues", "soundprint", "gradphys", "causal", "bodymesh",
             "wristlive", "synthview", "serve", "shotq", "anthropic", "requests", "torch", "jax", "numba"}
PAT = re.compile(r"^\s*(from\s+placement[\s.]|import\s+[^#\n]*\bplacement\b)|import_module\(\s*['\"]placement", re.M)


def _imports(path: Path) -> set[str]:
    out = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            out |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            out.add(node.module)
    return out


def test_nothing_outside_placement_imports_it():
    hits = [p for p in SERVICES.rglob("*.py") if PKG not in p.parents and ".venv" not in p.parts
            and PAT.search(p.read_text(encoding="utf-8", errors="ignore"))]
    for web in ("app", "lib", "components"):
        root = REPO / web
        if root.is_dir():
            hits += [p for p in root.rglob("*.ts*") if "services/placement" in p.read_text(errors="ignore")]
    assert hits == []
    assert PAT.search("from placement import court") and not PAT.search("# phone placement")


def test_placement_imports_no_frontier_package_and_no_measuring_code():
    for p in PKG.rglob("*.py"):
        for mod in _imports(p):
            assert not any(mod == f or mod.startswith(f + ".") for f in FORBIDDEN), (p.name, mod)
        text = p.read_text(encoding="utf-8")
        if p.name != "test_isolation.py":
            assert "import_module" not in text and "__import__" not in text, p.name


def test_text_rules_and_records_say_report_only():
    files = list(PKG.rglob("*.py")) + [DOC]
    assert DOC.exists()
    for p in files:
        text = p.read_text(encoding="utf-8")
        assert chr(0x2014) not in text and chr(0x2013) not in text, p.name
        assert all(len(line) <= 120 for line in text.splitlines()), p.name
        if p.suffix == ".py" and p.name != "__init__.py":
            doc = ast.get_docstring(ast.parse(text)) or ""
            assert "Owner: aryan." in "\n".join(doc.splitlines()[:2]), p.name
    assert len((ast.get_docstring(ast.parse((PKG / "__init__.py").read_text())) or "").splitlines()) <= 10
    others = [p.name for p in PKG.rglob("*") if p.is_file() and p.suffix != ".py" and "__pycache__" not in p.parts]
    assert others == []
    for name in ("evaluate.py", "search.py", "reality.py"):
        assert '"report_only": True' in (PKG / name).read_text()
