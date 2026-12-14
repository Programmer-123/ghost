"""House rules for the package's own text and imports. Owner: aryan.

No em-dash, short lines, docstrings, no model names, no reference imports, nothing outside imports the package.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1]
SERVICES = PACKAGE.parent
DOC = SERVICES.parent / "docs" / "frontier" / "VISIONPROPS.md"
FILES = sorted(PACKAGE.rglob("*.py")) + ([DOC] if DOC.exists() else [])


def test_no_em_dash_and_short_lines():
    for p in FILES:
        for k, line in enumerate(p.read_text(encoding="utf-8").splitlines(), start=1):
            assert chr(0x2014) not in line, (p.name, k)
            assert len(line) <= 120, (p.name, k, len(line))


def test_every_module_has_a_docstring_that_names_the_owner():
    for p in PACKAGE.rglob("*.py"):
        if p.name == "__init__.py" and p.parent.name == "tests":
            continue
        doc = ast.get_docstring(ast.parse(p.read_text(encoding="utf-8")))
        assert doc and "Owner: aryan." in doc.splitlines()[0], p.name


def test_no_model_name_is_written_anywhere():
    families = "|".join(("o" + "pus", "son" + "net", "hai" + "ku"))      # spelled in pieces so this file passes
    pattern = re.compile("cla" + r"ude-[a-z0-9]|\b(" + families + r")\b", re.IGNORECASE)
    for p in FILES:
        assert not pattern.search(p.read_text(encoding="utf-8")), p.name


def test_no_forbidden_import():
    forbidden = re.compile(r"^\s*(from|import)\s+(reference\b|coach\.reference_tools|coach\.watch_both|"
                           r"coach\.session_agent)", re.M)
    for p in PACKAGE.rglob("*.py"):
        assert not forbidden.search(p.read_text(encoding="utf-8")), p.name


def test_nothing_outside_the_package_imports_it():
    importer = re.compile(r"^\s*(from|import)\s+visionprops\b", re.M)
    users = [p for p in SERVICES.rglob("*.py") if PACKAGE not in p.parents and ".venv" not in p.parts
             and importer.search(p.read_text(encoding="utf-8", errors="replace"))]
    assert users == []


def test_only_python_files_in_the_package():
    others = [p.name for p in PACKAGE.rglob("*") if p.is_file() and p.suffix != ".py"
              and "__pycache__" not in p.parts]
    assert others == []
