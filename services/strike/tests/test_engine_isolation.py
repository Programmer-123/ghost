"""The engine core stays apart: nothing outside it imports it (measure, the coach, the pipeline, the trial code
and the rest of strike included), it imports nothing that measures or coaches, and its text follows the repo
rules. Owner: aryan."""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path

STRIKE = Path(__file__).resolve().parents[1]
SERVICES = STRIKE.parent
REPO = SERVICES.parent
DOC = REPO / "docs" / "frontier" / "ENGINE_CORE.md"
CORE = ("labels", "contact", "kit", "pack_v2", "adapt_v1", "lint_v2", "guards", "ledger", "style", "flight")
MODULES = [STRIKE / "kernel" / f"{m}.py" for m in CORE] + sorted((STRIKE / "packs_v2").glob("*.py"))
TESTS = sorted((STRIKE / "tests").glob("test_engine_*.py"))
PACK_FILES = sorted((STRIKE / "packs_v2").glob("*.json"))
NAMES = [f"strike.kernel.{m}" for m in CORE] + ["strike.packs_v2"]
# what the core may import of strike: itself, and the v1 pack and lint it adapts and extends
ALLOWED_STRIKE = set(NAMES) | {"strike.kernel.pack", "strike.kernel.lint"}
# report-only packages allowed to read the core and the v2 packs; their own isolation tests keep measure, the
# coach, the pipeline and the trial code away from them
READERS = (SERVICES / "cricketpack", SERVICES / "packdemo")
# Reads the pack files as plain data for a planning report: imports nothing from here, feeds nothing to a player.
PLAIN_READERS = (SERVICES / "strokebank" / "cuemap.py",)
FORBIDDEN = {"coach", "model", "measure", "pipeline", "trial", "fixpolicy", "shotq", "serve", "fusion", "sync",
             "acoustic", "wrist", "anthropic", "requests", "socket", "subprocess", "strike.packs", "strike.checks",
             "strike.demo", "strike.io", "strike.validate", "strike.sports"}


def _imports(text: str) -> list[str]:
    out = []
    for node in ast.walk(ast.parse(text)):
        if isinstance(node, ast.Import):
            out += [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            out.append("." * node.level + (node.module or ""))
    return out


def _uses_core(name: str) -> bool:
    return any(name == n or name.startswith(n + ".") for n in NAMES)


def test_nothing_outside_the_core_imports_it() -> None:
    mine = set(MODULES) | set(TESTS)
    users = []
    for root in (SERVICES, REPO / "scripts"):
        for p in root.rglob("*.py") if root.is_dir() else []:
            if p in mine or any(x.startswith(".") or x in ("__pycache__", "site-packages") for x in p.parts) \
                    or any(r in p.parents for r in READERS):
                continue
            text = p.read_text(encoding="utf-8", errors="ignore")
            if any(_uses_core(m) for m in _imports(text)) or ("packs_v2" in text and p not in PLAIN_READERS):
                users.append(str(p.relative_to(REPO)))
    assert users == []


def test_it_imports_nothing_that_measures_or_coaches() -> None:
    for p in MODULES:
        text = p.read_text(encoding="utf-8")
        for m in _imports(text):
            assert not m.startswith("."), (p.name, m)
            assert not any(m == f or m.startswith(f + ".") for f in FORBIDDEN), (p.name, m)
            if m.startswith("strike"):
                assert m in ALLOWED_STRIKE, (p.name, m)
        assert "import_module" not in text and "__import__" not in text, p.name


def test_text_rules() -> None:
    assert DOC.exists() and PACK_FILES
    for p in MODULES + TESTS + PACK_FILES + [DOC]:
        text = p.read_text(encoding="utf-8")
        assert chr(0x2014) not in text and chr(0x2013) not in text, p.name
        assert all(len(line) <= 120 for line in text.splitlines()), p.name
        if p.suffix == ".py":
            doc = ast.get_docstring(ast.parse(text)) or ""
            assert "Owner: aryan." in "\n".join(doc.splitlines()[:3]), p.name
    assert "Owner: aryan." in DOC.read_text(encoding="utf-8")


def test_pack_files_say_report_only_and_hold_no_data_rows() -> None:
    for p in PACK_FILES:
        d = json.loads(p.read_text(encoding="utf-8"))
        assert d["version"] == 2 and d["status"].startswith("REPORT ONLY")
        assert not re.search(r"\b(?:hits|rows|samples|strikes)\b\s*\"?\s*:", p.read_text(encoding="utf-8"))
