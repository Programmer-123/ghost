"""autocal stays apart: nothing imports it, it imports no forbidden package, and its text follows the repo rules.
Owner: aryan."""

from __future__ import annotations

import ast
import re
from pathlib import Path

PKG = Path(__file__).resolve().parents[1]
SERVICES = PKG.parent
REPO = SERVICES.parent
FORBIDDEN = {"reference", "coach.reference_tools", "coach.watch_both", "fusion", "twoview", "racket", "ghostgen",
             "mechanics", "discovery", "onboarding", "population", "wristnet", "strike", "torch", "jax", "numba"}


def _imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    out = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            out |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            out.add(node.module)
    return out


def test_nothing_outside_autocal_imports_it():
    pat = re.compile(r"^\s*(from\s+autocal[\s.]|import\s+autocal\b)", re.M)
    hits = [p for p in SERVICES.rglob("*.py") if PKG not in p.parents and pat.search(p.read_text(errors="ignore"))]
    for web in ("app", "lib", "components"):
        root = REPO / web
        if root.is_dir():
            hits += [p for p in root.rglob("*.ts*") if "autocal" in p.read_text(errors="ignore")]
    assert hits == []


def test_autocal_imports_nothing_forbidden():
    for p in PKG.rglob("*.py"):
        for mod in _imports(p):
            assert not any(mod == f or mod.startswith(f + ".") for f in FORBIDDEN), (p.name, mod)


def test_text_rules():
    for p in list(PKG.rglob("*.py")) + [REPO / "docs" / "frontier" / "AUTOCAL.md"]:
        if not p.exists():
            continue
        text = p.read_text(encoding="utf-8")
        assert chr(0x2014) not in text, p.name  # no em-dashes
        assert all(len(line) <= 120 for line in text.splitlines()), p.name
        if p.suffix == ".py" and p.name != "__init__.py":
            doc = ast.get_docstring(ast.parse(text)) or ""
            assert "Owner: aryan." in "\n".join(doc.splitlines()[:2]), p.name
