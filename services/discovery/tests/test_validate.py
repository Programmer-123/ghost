"""The validate command: exit codes, NOT RUN on real data, the court check, and small checks run for real.

All simulated data MOCK. Owner: aryan.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from discovery import simulate, study, validate
from discovery.validate import FAIL, NOT_RUN, PASS, REPORT, Check


def test_real_without_a_session_is_not_run_and_exits_3(tmp_path: Path, capsys) -> None:
    checks = validate.real_checks("2026-12-05-data1", tmp_path / "out", sessions_dir=tmp_path / "sessions")
    assert {c.result for c in checks} == {NOT_RUN} and validate.exit_code(checks, real=True) == 3
    assert any("0 of 0 usable hits" in c.measured for c in checks)
    assert {c.label for c in checks} == {"n/a"}                  # a row that compared nothing is not PREDICTED
    assert validate.exit_code([], real=True) == 3


def test_the_court_check_reports_only_with_enough_hits_on_both_days(tmp_path: Path) -> None:
    study.run_study(31, tmp_path / "big")
    big = validate.court_check(tmp_path / "big" / "study-31.jsonl")
    assert [c.result for c in big] == [PASS, REPORT] and "190 of 190 usable hits" in big[1].measured
    assert big[0].label == "MOCK" and big[1].label == "MOCK"
    study.run_study(32, tmp_path / "small", config=simulate.SimConfig(per_block=6))
    small = validate.court_check(tmp_path / "small" / "study-32.jsonl")
    assert small[1].result == NOT_RUN and "60 of 60" in small[1].measured
    assert "p " not in small[1].measured and "p_value" not in small[1].measured
    assert "not_a_result" in small[1].numbers
    assert validate.exit_code(small, real=True) == 3 and validate.exit_code(big, real=True) == 0


def test_a_tampered_registry_fails_the_court_check(tmp_path: Path) -> None:
    study.run_study(33, tmp_path)
    path = tmp_path / "study-33.jsonl"
    path.write_text(path.read_text(encoding="utf-8").replace('"screened_out"', '"screened_in"', 1), encoding="utf-8")
    checks = validate.court_check(path)
    assert checks[0].result == FAIL and checks[1].result == NOT_RUN and validate.exit_code(checks, real=True) == 1
    assert checks[0].label == "n/a" and checks[1].label == "n/a"


def test_exit_codes_and_marginal_marks() -> None:
    ok = Check("D1", "x", "0%", "at most 5%", PASS)
    assert validate.exit_code([ok], real=False) == 0 and validate.exit_code([ok], real=True) == 0
    assert validate.exit_code([ok, Check("D2", "x", "1", "2", FAIL)], real=False) == 1
    assert validate._near_max(0.046, 0.05) and not validate._near_max(0.04, 0.05)
    assert validate._near_min(0.75, 0.70) and not validate._near_min(0.80, 0.70)
    line = Check("D2", "y " * 100, "75%", "at least 70%", PASS, marginal=True).lines()
    assert all(len(text) <= 120 for text in line) and "MARGINAL" in " ".join(line)


def test_small_tamper_and_evaluator_checks_pass(tmp_path: Path) -> None:
    tamper = validate.check_tamper(tmp_path, trials=60)[0]
    assert tamper.result == PASS and tamper.measured == "60 of 60"
    assert validate.check_evaluator(tmp_path)[0].result == PASS


def test_seed_sets_change_the_draws(tmp_path: Path) -> None:
    a = validate.check_studies(tmp_path / "a", n=2, seed0=10_000)
    b = validate.check_studies(tmp_path / "b", n=2, seed0=10_000 + validate.SEED_SET_STEP)
    assert [c.id for c in a] == ["D1", "D2", "E2", "L1", "L2"] == [c.id for c in b]
    with pytest.raises(ValueError):
        validate.synthetic(seed_set=-1)


def test_main_real_writes_json_only_where_asked(tmp_path: Path, monkeypatch, capsys) -> None:
    monkeypatch.setattr(validate.dio, "session_exists", lambda *a, **k: False)
    out = tmp_path / "report.json"
    code = validate.main(["--real", "--out", str(tmp_path / "none"), "--json", str(out)])
    text = capsys.readouterr().out
    assert code == 3 and "NOT RUN" in text and "exit code 3" in text
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["report_only"] is True and report["exit_code"] == 3
    assert all(c["result"] == NOT_RUN for c in report["checks"])
    assert all(len(line) <= 120 for line in text.splitlines())
