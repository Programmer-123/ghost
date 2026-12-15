"""bowltarget stays apart: report only, nothing imports it, it imports only targetmode's statistics, and its text
follows the repo rules. Owner: aryan."""

from __future__ import annotations

import ast
import re
from pathlib import Path

from bowltarget import pitch as pt

PKG = Path(__file__).resolve().parents[1]
SERVICES = PKG.parent
REPO = SERVICES.parent
DOC = REPO / "docs" / "frontier" / "BOWLTARGET.md"
WEB = REPO / "app" / "ghost" / "target" / "bowling"
OWN = {"bowltarget", "targetmode"}
SERVICE_PACKAGES = {p.name for p in SERVICES.iterdir() if (p / "__init__.py").is_file()} - OWN


def _imports(path: Path) -> set[str]:
    out = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            out |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            out.add(node.module)
    return out


def test_nothing_outside_bowltarget_imports_it():
    pat = re.compile(r"^\s*(from\s+bowltarget[\s.]|import\s+[^#\n]*\bbowltarget\b)|import_module\(\s*['\"]bowltarget",
                     re.M)
    hits = [p for p in SERVICES.rglob("*.py") if PKG not in p.parents and ".venv" not in p.parts
            and pat.search(p.read_text(encoding="utf-8", errors="ignore"))]
    assert hits == []


def test_it_imports_no_other_service_and_only_targetmodes_statistics():
    for p in PKG.rglob("*.py"):
        text = p.read_text(encoding="utf-8")
        assert "tests" in p.relative_to(PKG).parts or ("import_module" not in text and "__import__" not in text), p
        for mod in _imports(p):
            top = mod.split(".")[0]
            assert top not in SERVICE_PACKAGES, (p.name, mod)
            if top == "targetmode":
                assert p.name == "stats.py" and mod == "targetmode", (p.name, mod)


def test_text_rules():
    files = list(PKG.rglob("*.py")) + [DOC] + [p for p in WEB.rglob("*") if p.suffix in (".ts", ".tsx")]
    for p in files:
        if not p.exists():
            continue
        text = p.read_text(encoding="utf-8")
        assert chr(0x2014) not in text and chr(0x2013) not in text, p.name  # no em or en dashes
        if p.suffix == ".py":
            assert all(len(line) <= 120 for line in text.splitlines()), p.name
            doc = ast.get_docstring(ast.parse(text)) or ""
            assert "Owner: aryan." in "\n".join(doc.splitlines()[:2]), p.name


def test_only_python_files_in_the_package():
    others = [p.name for p in PKG.rglob("*") if p.is_file() and p.suffix != ".py" and "__pycache__" not in p.parts]
    assert others == []


def test_every_output_is_report_only():
    text = (PKG / "io.py").read_text(encoding="utf-8")
    assert '"report_only": true' in text and "O_EXCL" in text


def test_the_pitch_agrees_with_strikes_cricket_pack():
    """Read, not imported: strike's cricket pack must still say 20.12 m and a release 18.9 m from the stumps."""
    text = (SERVICES / "strike" / "packs" / "cricket_bowling_world.py").read_text(encoding="utf-8")
    assert "20.12 m" in text
    assert float(re.search(r"^RELEASE_TO_STUMPS_M = ([\d.]+)", text, re.M).group(1)) == pt.RELEASE_Y_M


def test_the_web_page_keeps_to_itself():
    """The page lives in its own folder, imports nothing from the squash target page's files, and names no package
    that other isolation tests keep out of the web code."""
    files = [p for p in WEB.rglob("*") if p.suffix in (".ts", ".tsx")]
    assert {p.name for p in files} >= {"page.tsx", "bowl.ts", "bowling-page.tsx", "pitch-map.tsx"}
    for p in files:
        text = p.read_text(encoding="utf-8")
        # ../../look, ../../colours and the swing view's css are shared Ghost files; ../target* is the squash page.
        assert not re.search(r"""(from\s+|import\s+)["'](\.\./(target|target-page|target-wall)\b|@/app/ghost/target/"""
                             r"""(?!bowling/))""", text), p.name
        for word in ("autocal", "mapclick", "services/bounce", "bounce.json", "services/placement", "services/serve"):
            assert word not in text, (p.name, word)
