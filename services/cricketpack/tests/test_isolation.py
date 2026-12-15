"""cricketpack stays apart: measure, the coach, the pipeline and the trial code never import it or name the
cricket packs, it imports only the engine core and the report look, and its text follows the repo rules.
Owner: aryan."""

from __future__ import annotations

import ast
import re
from pathlib import Path

PKG = Path(__file__).resolve().parents[1]
SERVICES = PKG.parent
REPO = SERVICES.parent
DOC = REPO / "docs" / "frontier" / "CRICKET.md"
PACKS = [SERVICES / "strike" / "packs_v2" / f"{n}.json" for n in ("cricket_fast_bowling", "cricket_batting")]
PRODUCT = ("measure", "coach", "pipeline", "trial")
ALLOWED = {"strike.kernel.contact", "strike.kernel.guards", "strike.kernel.kit", "strike.kernel.ledger",
           "strike.kernel.lint_v2", "strike.kernel.pack_v2", "strike.kernel.style", "strike.packs_v2",
           "report", "report.ledger", "report.check", "report.page", "numpy", "pytest"}
IMPORTER = re.compile(r"^\s*(from\s+cricketpack\b|import\s+[^#\n]*\bcricketpack\b)|import_module\(\s*['\"]cricketpack",
                      re.M)
LINE_IMPORT = re.compile(r"^\s*(?:from|import)\s+([\w.]+)", re.M)


def _imports(path: Path) -> set[str]:
    out = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            out |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            out.add(node.module)
    return out


def test_measure_coach_pipeline_and_trial_never_import_it_or_the_cricket_packs() -> None:
    roots = [SERVICES / r for r in PRODUCT if (SERVICES / r).is_dir()]
    roots += [p for p in SERVICES.iterdir() if p.is_dir() and "trial" in p.name]
    files = [p for r in roots for p in r.rglob("*.py")] + sorted((REPO / "scripts").glob("*trial*.py"))
    assert len(roots) >= 3 and files
    for p in files:
        text = p.read_text(encoding="utf-8", errors="ignore")
        assert not IMPORTER.search(text), p
        assert "cricket_fast_bowling" not in text and "cricket_batting" not in text and "packs_v2" not in text, p


def test_nothing_outside_the_package_imports_it() -> None:
    users = [p for p in SERVICES.rglob("*.py") if PKG not in p.parents and ".venv" not in p.parts
             and IMPORTER.search(p.read_text(encoding="utf-8", errors="ignore"))]
    assert users == []
    assert IMPORTER.search("from cricketpack import page") and not IMPORTER.search("# the cricketpack package")


def test_it_imports_only_the_engine_core_and_the_report_look() -> None:
    import sys
    for p in PKG.rglob("*.py"):
        text = p.read_text(encoding="utf-8")
        for mod in _imports(p):
            top = mod.split(".")[0]
            if top == "cricketpack" or top in sys.stdlib_module_names:
                continue
            assert mod in ALLOWED, (p.name, mod)
        for m in LINE_IMPORT.findall(text):  # any line, docstrings too, as other packages' tests read them
            assert m.split(".")[0] not in ("bowltarget", "fixpolicy", "equiplab", "targetmode", "measure",
                                           "coach", "pipeline", "anthropic", "requests", "socket"), (p.name, m)
        if p.name != "test_isolation.py":
            assert "import_module" not in text and "__import__" not in text, p.name


def test_text_rules() -> None:
    assert DOC.exists()
    for p in list(PKG.rglob("*.py")) + [DOC] + PACKS:
        text = p.read_text(encoding="utf-8")
        assert chr(0x2014) not in text and chr(0x2013) not in text, p.name  # no em or en dashes
        assert all(len(line) <= 120 for line in text.splitlines()), p.name
        if p.suffix == ".py":
            doc = ast.get_docstring(ast.parse(text)) or ""
            assert "Owner: aryan." in "\n".join(doc.splitlines()[:3]), p.name
    assert "Owner: aryan." in DOC.read_text(encoding="utf-8")


def test_only_python_files_in_the_package() -> None:
    others = [p.name for p in PKG.rglob("*") if p.is_file() and p.suffix != ".py" and "__pycache__" not in p.parts]
    assert others == []


def test_the_target_practice_files_still_have_the_copied_shape() -> None:
    """Read, not imported: the target practice report must still write the keys targetfiles.py reads."""
    src = SERVICES / "bowltarget"
    report = (src / "report.py").read_text(encoding="utf-8")
    assert '"kind": "bowl_target_practice"' in report and "tally=n" in report
    zone = (src / "zone.py").read_text(encoding="utf-8")
    for key in ('"in"', '"miss"', '"unsure"', '"no_pitch"', '"judged"'):
        assert key in zone, key
    targets = (src / "targets.py").read_text(encoding="utf-8")
    assert all(k in targets for k in ('"length_from_m"', '"length_to_m"', '"line_from_m"', '"line_to_m"'))
    table = (src / "deliveries.py").read_text(encoding="utf-8")
    assert '"kind": "bowl_deliveries"' in table and '"column_labels"' in table
    assert '"pace_kph"' in table
    stats = (src / "stats.py").read_text(encoding="utf-8")
    assert '"release_height_m"' in stats and '"front_knee_deg"' in stats


def test_the_shot_gate_constant_matches_fixpolicy() -> None:
    from cricketpack import gate
    text = (SERVICES / "fixpolicy" / "stats.py").read_text(encoding="utf-8")
    assert float(re.search(r"^GATE_K = ([\d.]+)", text, re.M).group(1)) == gate.GATE_K
