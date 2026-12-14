"""mapclick stays apart: nothing imports it, it imports bounce only in floormap.py and no other frontier package, and
its text follows the repo rules. Owner: aryan."""

from __future__ import annotations

import ast
import re
from pathlib import Path

PKG = Path(__file__).resolve().parents[1]
SERVICES = PKG.parent
REPO = SERVICES.parent
DOC = REPO / "docs" / "frontier" / "MAPCLICK.md"
# Frontier packages, the trials' private modules and anything with a network or a model: mapclick imports none.
FORBIDDEN = {"reference", "coach.reference_tools", "coach.watch_both", "coach.trial_run", "coach.trial_log",
             "coach.agent", "coach.session_agent", "coach.env", "anthropic", "requests", "fusion", "twoview",
             "racket", "ghostgen", "mechanics", "discovery", "onboarding", "population", "wristnet", "strike",
             "autocal", "balltrack", "visionprops", "feasible", "cues", "soundprint", "gradphys", "causal", "bodymesh",
             "wristlive", "synthview", "serve", "shotq", "torch", "jax", "numba"}
PAT = re.compile(r"^\s*(from\s+mapclick[\s.]|import\s+[^#\n]*\bmapclick\b)|import_module\(\s*['\"]mapclick", re.M)


def _imports(path: Path) -> set[str]:
    out = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            out |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            out.add(node.module)
    return out


def test_nothing_outside_mapclick_imports_it():
    hits = [p for p in SERVICES.rglob("*.py") if PKG not in p.parents and ".venv" not in p.parts
            and PAT.search(p.read_text(encoding="utf-8", errors="ignore"))]
    for web in ("app", "lib", "components"):
        root = REPO / web
        if root.is_dir():
            hits += [p for p in root.rglob("*.ts*") if "mapclick" in p.read_text(errors="ignore")]
    assert hits == []
    assert PAT.search("from mapclick import io") and not PAT.search("# mapclick writes it")


def test_the_coach_measure_pipeline_and_trial_code_do_not_import_mapclick():
    roots = [SERVICES / d for d in ("coach", "measure", "pipeline")]
    files = [p for r in roots if r.is_dir() for p in r.rglob("*.py")]
    files += [p for p in SERVICES.rglob("*.py") if "trial" in p.name and PKG not in p.parents]
    assert len(files) > 20
    assert [p for p in files if any(m == "mapclick" or m.startswith("mapclick.") for m in _imports(p))] == []


def test_mapclick_imports_nothing_forbidden_and_bounce_only_in_floormap():
    for p in PKG.rglob("*.py"):
        for mod in _imports(p):
            assert not any(mod == f or mod.startswith(f + ".") for f in FORBIDDEN), (p.name, mod)
            if mod == "bounce" or mod.startswith("bounce."):
                assert p == PKG / "floormap.py", (p.name, mod)
        if p.name != "test_isolation.py":  # no loading by name, so the import tests see every import
            text = p.read_text(encoding="utf-8")
            assert "import_module" not in text and "__import__" not in text, p.name


def test_text_rules():
    files = list(PKG.rglob("*.py")) + [DOC]
    assert DOC.exists()
    for p in files:
        text = p.read_text(encoding="utf-8")
        assert chr(0x2014) not in text and chr(0x2013) not in text, p.name  # no em or en dashes
        assert all(len(line) <= 120 for line in text.splitlines()), p.name
        if p.suffix == ".py" and p.name != "__init__.py":
            doc = ast.get_docstring(ast.parse(text)) or ""
            assert "Owner: aryan." in "\n".join(doc.splitlines()[:2]), p.name
    assert len((ast.get_docstring(ast.parse((PKG / "__init__.py").read_text())) or "").splitlines()) <= 10


def test_only_python_files_in_the_package_and_records_say_report_only():
    others = [p.name for p in PKG.rglob("*") if p.is_file() and p.suffix != ".py" and "__pycache__" not in p.parts]
    assert others == []
    assert '"report_only": True' in (PKG / "session.py").read_text() and '"report_only": True' in (
        PKG / "maps.py").read_text()
