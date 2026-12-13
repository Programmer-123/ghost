"""serve stays apart: nothing imports it, it imports no other frontier package, and its text follows the repo rules.
Owner: aryan."""

from __future__ import annotations

import ast
import re
from pathlib import Path

PKG = Path(__file__).resolve().parents[1]
SERVICES = PKG.parent
REPO = SERVICES.parent
DOC = REPO / "docs" / "frontier" / "SERVE.md"
FRONTIER = {"autocal", "balltrack", "bodymesh", "causal", "cues", "discovery", "feasible", "fusion", "ghostgen",
            "gradphys", "mechanics", "onboarding", "population", "racket", "secondcam", "soundprint", "strike",
            "synthview", "twoview", "visionprops", "wristlive", "wristnet", "reference", "torch", "jax", "numba"}


def _imports(path: Path) -> set[str]:
    out = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            out |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            out.add(node.module)
    return out


def test_nothing_outside_serve_imports_it():
    pat = re.compile(r"^\s*(from\s+serve[\s.]|import\s+serve\b)", re.M)
    hits = [p for p in SERVICES.rglob("*.py") if PKG not in p.parents and ".venv" not in p.parts
            and pat.search(p.read_text(encoding="utf-8", errors="ignore"))]
    assert hits == []


def test_serve_imports_no_frontier_package_and_no_reference():
    for p in PKG.rglob("*.py"):
        for mod in _imports(p):
            assert mod.split(".")[0] not in FRONTIER, (p.name, mod)
            assert not mod.startswith(("coach.reference_tools", "coach.watch_both")), (p.name, mod)


def test_text_rules():
    for p in list(PKG.rglob("*.py")) + [DOC]:
        if not p.exists():
            continue
        text = p.read_text(encoding="utf-8")
        assert chr(0x2014) not in text and chr(0x2013) not in text, p.name  # no long dashes
        assert all(len(line) <= 120 for line in text.splitlines()), p.name
        if p.suffix == ".py" and p.name not in ("__init__.py",):
            doc = ast.get_docstring(ast.parse(text)) or ""
            assert "Owner: aryan." in "\n".join(doc.splitlines()[:2]), p.name


def test_only_python_files_in_the_package():
    others = [p.name for p in PKG.rglob("*") if p.is_file() and p.suffix != ".py" and "__pycache__" not in p.parts]
    assert others == []
