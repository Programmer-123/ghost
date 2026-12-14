"""Tests for causal.validate: a small plan runs every bar, and --real never passes on nothing. Owner: aryan."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

from causal import calib
from causal import report as crep
from causal import validate as v
from causal.core import UNKNOWN, CausalError

SMALL = v.Plan(c1_runs=4, c2_runs=6, c3_runs=2, c3_null_runs=2, c3_range_runs=1, c3_extra_runs=2, deals=9,
               c3_null16_runs=2, c4_runs=3, c4_more_sets=1, c4_strong_runs=2, c5_runs=6, c6_runs=4, c8_runs=3,
               c8_draws=100, c7_deals=9, fix_runs=1)
SERVICES = Path(__file__).resolve().parents[2]


def test_small_plan_runs_every_bar():
    checks = v.synthetic_checks(SMALL, log=lambda m: None)
    ids = [c.id for c in checks]
    for bar in ("C1", "C2", "C3", "C3c", "C4", "C5", "C6", "C7", "C8", "C8o"):
        assert bar in ids, bar
    assert len(ids) == len(set(ids) - {"C4x", "C4y"}) + sum(i in ("C4x", "C4y") for i in ids)  # ids are unique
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


def _session(folder: Path, name: str, seed: int) -> None:
    """A made-up session written as a hit table in tmp_path (the rows of model.synthetic.session)."""
    from measure.build import write_table
    from model import synthetic

    (folder / name).mkdir(parents=True)
    write_table(synthetic.session(seed=seed, per_block=8).rows, folder / name / "hits.parquet")


def test_real_verdict_path_and_too_few_blocks(tmp_path, monkeypatch):
    from causal import analysis
    monkeypatch.setattr(analysis.rules, "rules_shifts", lambda *a, **k: None)  # RULES is not under test here
    _session(tmp_path, "2026-01-01-data1-causaltest", 0)
    checks, code, rep = v.real_checks(sessions_dir=tmp_path, deals=9, draws=50)
    assert code == 3 and checks[0].result == "NOT RUN" and rep is not None
    assert "8 blocks" in checks[0].value and " of " in checks[0].value
    assert "p " not in checks[0].value and "not a result" in checks[0].details["message"]
    assert "not_a_result" in checks[0].details
    _session(tmp_path, "2026-01-02-data2-causaltest", 1)
    checks, code, rep = v.real_checks(sessions_dir=tmp_path, deals=9, draws=50)
    assert checks[0].result in ("PASS", "FAIL") and code == {"PASS": 0, "FAIL": 1}[checks[0].result]
    assert rep["across_sessions"]["pre_registered"]["instances"] == 16
    assert "16 blocks" in checks[1].value
    # a table read from disk: block means and shifts are MEASURED, anything fitted from them is not
    assert rep["label"] == "MEASURED" and "[FITTED from MEASURED hits / PREDICTED]" in checks[0].what
    lines = crep.text(rep).splitlines()
    heads = {h: [ln for ln in lines if ln.startswith(h)] for h in ("1. What", "2. Drift", "3. Two", "4. Instr",
                                                                   "5. Inter", "6. Per", "=== Across", "   Result on")}
    assert all(heads.values()), heads
    for h in ("1. What", "2. Drift"):
        assert all("[MEASURED]" in ln for ln in heads[h]), h
    for h in ("3. Two", "4. Instr", "6. Per", "=== Across", "   Result on"):
        assert all("[FITTED from MEASURED hits]" in ln and "[MEASURED]" not in ln for ln in heads[h]), h
    assert "slope FITTED from MEASURED hits" in heads["5. Inter"][0]
    assert any(ln.lstrip().startswith("[FITTED from MEASURED hits] slope of observed") for ln in lines)
    assert checks[2].id == "R1r" and checks[2].value.startswith("yes")


def _fake_court(monkeypatch, slope, low, high, p, kind="slow", sessions=None):
    """real_checks on a stubbed report: one session read, 16 scored blocks, the given pooled slope."""
    res = {"available": True, "blocks": 16, "slope": slope, "low": low, "high": high, "p_above_zero": p}
    rep = {"label": "MEASURED", "sessions": [{"session": "s", "labels": {"predicted": "PREDICTED"},
                                              "blocks": [{"name": "b", "kind": kind, "hits": 19}]}],
           "across_sessions": {"fitted_label": "FITTED from MEASURED hits", "pre_registered": {
               "result": res, "verdict": calib.verdict(res), "counts_as_the_registered_test": True}}}
    monkeypatch.setattr(v.cio, "data_sessions", lambda d=None: ["2026-12-08-data1"])
    monkeypatch.setattr(v.cio, "load_session", lambda name, d=None: object())
    monkeypatch.setattr(v.cio, "usable_counts", lambda t: (300, 320))
    monkeypatch.setattr(v.crep, "build", lambda *a, **k: rep)
    return v.real_checks(sessions)


def test_court_test_fails_when_its_own_falsification_line_fires(monkeypatch):
    checks, code, _ = _fake_court(monkeypatch, 0.31, 0.29, 0.33, 0.0001)
    assert checks[0].details["verdict"].startswith("not supported")
    assert checks[0].result == "FAIL" and code == 1
    checks, code, _ = _fake_court(monkeypatch, 0.9, 0.6, 1.2, 0.001)
    assert checks[0].result == "PASS" and code == 0 and checks[2].value.startswith("yes")
    checks, code, _ = _fake_court(monkeypatch, 0.9, -0.1, 1.9, 0.2)
    assert checks[0].result == "FAIL" and code == 1


def test_a_session_subset_is_not_the_registered_test(monkeypatch):
    checks, code, _ = _fake_court(monkeypatch, 0.9, 0.6, 1.2, 0.001, sessions=["2026-12-08-data1"])
    assert checks[0].result == "PASS" and checks[0].details["registered"] is False
    assert checks[2].value.startswith("NO: a --session subset")
    assert "NOT the registered test" in checks[0].details["message"]


def test_court_test_does_not_score_a_block_named_in_no_plan(monkeypatch):
    checks, code, _ = _fake_court(monkeypatch, 0.9, 0.6, 1.2, 0.001, kind=UNKNOWN)
    assert code == 3 and checks[0].result == "NOT RUN" and "--plan" in checks[0].details["message"]
    assert "p " not in checks[0].value


def test_more_c4_sets_use_the_same_gate_with_fewer_draws():
    full = v._c4_session(0.1, 1_040_106)
    quick = v._c4_session(0.1, 1_040_106, 20)
    assert full[0] == quick[0] == 3
    assert [x[:2] for x in full[1]] == [x[:2] for x in quick[1]] == [(1_040_106, "slow")]
    assert full[2] == quick[2]
