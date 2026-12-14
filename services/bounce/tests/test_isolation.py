"""bounce stays apart: nothing imports it, it imports no other frontier package, and its text follows the repo rules.
Owner: aryan."""

from __future__ import annotations

import ast
import re
from pathlib import Path

PKG = Path(__file__).resolve().parents[1]
SERVICES = PKG.parent
REPO = SERVICES.parent
# The frontier packages (REVIEW.md) and the trials' private modules: bounce imports none of them.
FORBIDDEN = {"reference", "coach.reference_tools", "coach.watch_both", "coach.trial_run", "coach.trial_log", "fusion",
             "twoview", "racket", "ghostgen", "mechanics", "discovery", "onboarding", "population", "wristnet",
             "strike", "autocal", "balltrack", "visionprops", "feasible", "cues", "soundprint", "gradphys", "causal",
             "bodymesh", "wristlive", "synthview", "serve", "torch", "jax", "numba"}


def _imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    out = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            out |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            out.add(node.module)
    return out


# The only files outside bounce allowed to import it, each named: mapclick's floormap.py imports bounce read only so
# hand-clicked floor_px is checked by bounce's own fit (agreed by the lead, 14 Dec 2026; nothing imports mapclick,
# which mapclick's own isolation test checks). Any other importer still fails this test.
ALLOWED_IMPORTERS = {SERVICES / "mapclick" / "floormap.py"}


def test_nothing_outside_bounce_imports_it():
    pat = re.compile(r"^\s*(from\s+bounce[\s.]|import\s+[^#\n]*\bbounce\b)|import_module\(\s*['\"]bounce", re.M)
    hits = [p for p in SERVICES.rglob("*.py") if PKG not in p.parents and p not in ALLOWED_IMPORTERS
            and pat.search(p.read_text(errors="ignore"))]
    for web in ("app", "lib", "components"):
        root = REPO / web
        if root.is_dir():
            hits += [p for p in root.rglob("*.ts*") if re.search(r"services/bounce|\bbounce\.json", p.read_text(
                errors="ignore"))]
    assert hits == []
    assert pat.search("from bounce import fit") and not pat.search("# a ball's bounce")


def test_bounce_imports_nothing_forbidden():
    for p in PKG.rglob("*.py"):
        for mod in _imports(p):
            assert not any(mod == f or mod.startswith(f + ".") for f in FORBIDDEN), (p.name, mod)


def test_text_rules():
    for p in list(PKG.rglob("*.py")) + [REPO / "docs" / "frontier" / "BOUNCE.md"]:
        if not p.exists():
            continue
        text = p.read_text(encoding="utf-8")
        assert chr(0x2014) not in text, p.name  # no em-dashes
        assert all(len(line) <= 120 for line in text.splitlines()), p.name
        if p.suffix == ".py" and p.name != "__init__.py":
            doc = ast.get_docstring(ast.parse(text)) or ""
            assert "Owner: aryan." in "\n".join(doc.splitlines()[:2]), p.name
