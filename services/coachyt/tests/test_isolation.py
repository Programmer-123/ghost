"""coachyt stays apart, imports torch only in the network files, and its text follows the repo rules. Owner: aryan."""

from __future__ import annotations

import ast
import re
from pathlib import Path

PKG = Path(__file__).resolve().parents[1]
SERVICES = PKG.parent
OTHERS = {p.name for p in SERVICES.iterdir() if p.is_dir() and p != PKG and not p.name.startswith((".", "_"))}
NETWORK = {"anthropic", "requests", "socket", "subprocess", "urllib", "http", "yt_dlp"}
IMPORTER = re.compile(r"^\s*(from\s+coachyt\b|import\s+[^#\n]*\bcoachyt\b)", re.M)
LINE_IMPORT = re.compile(r"^\s*(?:from|import)\s+(\w+)", re.M)


def test_nothing_outside_the_package_imports_it():
    users = [p for p in SERVICES.rglob("*.py") if PKG not in p.parents and ".venv" not in p.parts
             and IMPORTER.search(p.read_text(encoding="utf-8", errors="ignore"))]
    assert users == []


def test_it_imports_no_other_package_here_and_never_the_network():
    for p in PKG.rglob("*.py"):
        text = p.read_text(encoding="utf-8")
        names = set(LINE_IMPORT.findall(text))
        assert not names & (OTHERS | NETWORK - ({"subprocess"} if p.name == "ask.py" else set())), p.name
        if p.name != "test_isolation.py":
            for bad in ("from " + "causal", "import " + "causal", "suggest_next" + "_block", "import_module"):
                assert bad not in text, (p.name, bad)
        if p.name not in ("net.py", "eyes.py", "stillnet.py", "test_net.py", "test_stillnet.py"):
            assert "torch" not in names, p.name


def test_text_rules():
    for p in PKG.rglob("*.py"):
        text = p.read_text(encoding="utf-8")
        assert chr(0x2014) not in text and chr(0x2013) not in text, p.name
        assert all(len(line) <= 120 for line in text.splitlines()), p.name
        if p.name != "__init__.py":
            doc = ast.get_docstring(ast.parse(text)) or ""
            assert "Owner: aryan." in "\n".join(doc.splitlines()[:2]), p.name
            assert "from __future__ import annotations" in text, p.name
