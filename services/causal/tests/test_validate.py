"""Tests for causal.validate: a small plan runs every bar, and --real never passes on nothing. Owner: aryan."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

from causal import validate as v
from causal.core import CausalError

SMALL = v.Plan(c1_runs=4, c2_runs=6, c3_runs=2, c3_null_runs=2, c3_range_runs=1, c3_extra_runs=2, deals=9,
               c4_runs=3, c5_runs=6, c6_runs=4, c8_runs=3, c8_draws=100, c7_deals=9)
SERVICES = Path(__file__).resolve().parents[2]


def test_small_plan_runs_every_bar():
    checks = v.synthetic_checks(SMALL, log=lambda m: None)
    ids = [c.id for c in checks]
    for bar in ("C1", "C2", "C3", "C3c", "C4", "C5", "C6", "C7", "C8", "C8o"):
        assert bar in ids, bar
    assert all(c.result in ("PASS", "FAIL", "REPORT") for c in checks)
    assert all(c.bar for c in checks if c.result in ("PASS", "FAIL"))
    assert all(len(c.line()) <= 160 and chr(0x2014) not in c.line() for c in checks)
    c7 = next(c for c in checks if c.id == "C7")
    assert c7.result == "PASS"


def test_seed_sets_differ():
    assert v.seed_set(0).seed0 == 0 and v.seed_set(1).seed0 != 0
    with pytest.raises(CausalError):
        v.seed_set(-1)


def test_real_with_no_session_is_not_run(tmp_path, capsys):
    checks, code, rep = v.real_checks(sessions_dir=tmp_path)
    assert code == 3 and rep is None and checks[0].result == "NOT RUN"
    assert "0 of 0" in checks[0].value
    out = tmp_path / "out.json"
    assert v.main(["--real", "--sessions-dir", str(tmp_path), "--json", str(out)]) == 3
    printed = capsys.readouterr().out
    assert "NOT RUN" in printed and "exit 3" in printed
    saved = json.loads(out.read_text())
    assert saved["exit_code"] == 3 and saved["report_only"] is True


def test_real_with_an_unreadable_session_is_not_run(tmp_path):
    (tmp_path / "2026-12-08-data1").mkdir()
    (tmp_path / "2026-12-08-data1" / "hits.parquet").write_bytes(b"not a parquet file")
    checks, code, _ = v.real_checks(sessions_dir=tmp_path)
    assert code == 3 and checks[0].result == "NOT RUN" and "of" in checks[0].value


def test_nothing_outside_the_package_imports_it_and_it_imports_no_forbidden_module():
    forbidden = {"reference", "coach.reference_tools", "coach.watch_both", "fusion", "twoview", "racket", "ghostgen",
                 "mechanics", "discovery", "onboarding", "population", "wristnet", "strike", "autocal", "balltrack",
                 "cues", "soundprint", "gradphys", "visionprops"}
    for path in (SERVICES / "causal").rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else (
                [node.module] if isinstance(node, ast.ImportFrom) and node.module else [])
            for name in names:
                assert name not in forbidden and name.split(".")[0] not in forbidden - {"coach"}, (path, name)
    for path in SERVICES.rglob("*.py"):
        if "causal" in path.relative_to(SERVICES).parts[:1] or ".venv" in path.parts:
            continue
        text = path.read_text(errors="ignore")
        assert "from causal" not in text and "import causal" not in text, path
