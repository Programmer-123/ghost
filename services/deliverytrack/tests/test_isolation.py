"""Isolation and the text rules: imports, importers, files, docstrings, errors and threads. Owner: aryan."""

from __future__ import annotations

import ast
import os
import re
import subprocess
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parents[1]
SERVICES = PKG.parent
REPO = SERVICES.parent
DOC = REPO / "docs" / "frontier" / "DELIVERYTRACK.md"
ALLOWED_REPO = ("measure.frames", "measure.session", "measure.watch", "wrist.load", "sync", "acoustic.onsets",
                "acoustic.audio", "physics")
THIRD_PARTY = ("numpy", "scipy", "cv2", "yaml", "pytest")
FORBIDDEN = ("rallytrack", "bowltarget", "bounce", "serve", "balltrack", "fusion", "autocal", "twoview", "mapclick",
             "torch", "jax", "numba")
AMERICAN = ("color", "behavior", "analyze", "center", "meter", "favor", "labeled", "modeling", "initialize",
            "normalize", "gray")
# rallytrack's own test and bowltarget's own test scan every file in services with these; none may match here.
OTHERS = (re.compile(r"^\s*(from|import)\s+rallytrack\b", re.M),
          re.compile(r"^\s*(from\s+bowltarget[\s.]|import\s+[^#\n]*\bbowltarget\b)|import_module\(\s*['\"]bowltarget",
                     re.M))
IMPORTER = re.compile(r"^\s*(from\s+deliverytrack\b|import\s+[^#\n]*\bdeliverytrack\b)|"
                      r"import_module\(\s*['\"]deliverytrack", re.M)


def _files() -> list[Path]:
    return sorted(p for p in PKG.rglob("*.py") if "__pycache__" not in p.parts)


def _imports(path: Path) -> list[str]:
    out = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            out += [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            out.append(node.module)
    return out


def test_only_python_files_and_the_bars_in_the_package():
    others = [p.name for p in PKG.rglob("*") if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".py"]
    assert others == ["BARS.md"]


def test_only_allowed_imports_and_never_rallytrack_or_bowltarget():
    std = set(sys.stdlib_module_names)
    for path in _files():
        text = path.read_text(encoding="utf-8")
        for pat in OTHERS:
            assert not pat.search(text), f"{path.name} would trip another package's isolation test"
        for name in _imports(path):
            top = name.split(".")[0]
            assert top not in FORBIDDEN, f"{path.name} imports {name}"
            if top in std or top in THIRD_PARTY or top == "deliverytrack" or name == "__future__":
                continue
            assert any(name == a or name.startswith(a + ".") for a in ALLOWED_REPO), f"{path.name} imports {name}"
        if path.parent.name != "tests":
            assert "import_module" not in text and "__import__" not in text, path.name


def test_nothing_outside_imports_deliverytrack():
    for path in SERVICES.rglob("*.py"):
        if PKG in path.parents or "__pycache__" in path.parts or ".venv" in path.parts:
            continue
        assert not IMPORTER.search(path.read_text(encoding="utf-8", errors="ignore")), path
    assert IMPORTER.search("from deliverytrack import run") and not IMPORTER.search("# deliverytrack's rows")


def test_coach_measure_model_the_trial_runner_and_the_web_never_name_it():
    roots = [SERVICES / r for r in ("coach", "measure", "model") if (SERVICES / r).is_dir()]
    roots += [REPO / r for r in ("app", "components", "lib") if (REPO / r).is_dir()]
    files = [p for r in roots for p in r.rglob("*") if p.suffix in (".py", ".ts", ".tsx", ".js", ".mjs")
             and "node_modules" not in p.parts]
    files += sorted((REPO / "scripts").glob("*trial*.py")) + [p for p in SERVICES.glob("*trial*/**/*.py")]
    assert len(roots) >= 4 and len(files) > 20
    for p in files:
        assert "deliverytrack" not in p.read_text(encoding="utf-8", errors="ignore"), p


def test_text_rules():
    files = _files() + [PKG / "BARS.md"] + ([DOC] if DOC.exists() else [])
    for path in files:
        text = path.read_text(encoding="utf-8")
        assert chr(0x2014) not in text and chr(0x2013) not in text, f"{path.name}: a long dash"
        if path.suffix != ".py":
            continue
        assert all(len(ln) <= 120 for ln in text.splitlines()), f"{path.name}: a line over 120 characters"
        doc = ast.get_docstring(ast.parse(text), clean=False) or ""
        assert "Owner: aryan." in "\n".join(doc.splitlines()[:2]), f"{path.name}: no owner in the docstring's start"
        assert "from __future__ import annotations" in text, path.name
        low = text.lower() if path.name != "test_isolation.py" else ""  # this file names the words it looks for
        for word in AMERICAN:
            assert not re.search(rf"\b{word}(s|ed|ing)?\b", low), f"{path.name}: American spelling {word!r}"


def test_errors_are_value_errors_and_randomness_is_seeded():
    for path in _files():
        if path.parent.name == "tests":
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                bases = [b.id if isinstance(b, ast.Name) else getattr(b, "attr", "") for b in node.bases]
                if any(b.endswith("Error") or b == "Exception" for b in bases):
                    assert any(b in ("ValueError", "DeliveryError") for b in bases), node.name
            if isinstance(node, ast.Raise) and node.exc is not None:
                f = node.exc.func if isinstance(node.exc, ast.Call) else node.exc
                name = f.id if isinstance(f, ast.Name) else getattr(f, "attr", "")
                assert name in ("DeliveryError", "InputError", "ValueError", "exc"), f"{path.name} raises {name}"
        text = path.read_text(encoding="utf-8")
        assert not re.search(r"np\.random\.(?!default_rng|SeedSequence|Generator)[a-z_]+\(", text), path.name
        assert "default_rng()" not in text and "import random" not in text, path.name


def test_one_thread_is_set_before_numpy_loads():
    code = "import os, sys; import deliverytrack; print('numpy' in sys.modules, os.environ.get('OMP_NUM_THREADS'))"
    env = {k: v for k, v in os.environ.items() if k not in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                                                              "MKL_NUM_THREADS")}
    out = subprocess.run([sys.executable, "-c", code], cwd=SERVICES, env=env, capture_output=True, text=True,
                         check=True)
    assert out.stdout.split() == ["False", "1"]
