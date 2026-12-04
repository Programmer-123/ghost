"""The validate command: its checks on small runs, the court test's NOT RUN path and its exit codes. Owner: aryan."""

from __future__ import annotations

import json
from dataclasses import replace

import pytest

from mechanics import io as mio
from mechanics import validate as va
from mechanics.tests.conftest import QUICK
from model import synthetic


@pytest.fixture(scope="module")
def small_run() -> dict:
    return va.chain_population(4, 99, draws=2)


def test_the_chain_bars_on_a_small_run(small_run):
    for check in (va.check_m1(small_run), va.check_m2(small_run), va.check_m5(small_run), va.check_m7(small_run)):
        assert check.status == "PASS", check.line()
    assert va.check_m3(small_run).numbers["clean"] == 1.0
    assert set(va.check_m4(small_run).numbers["median_abs_ms"]) == set(va.ch.SIGNALS)
    assert va.check_m6(2, 99).status == "PASS"
    assert "passes by construction" in va.check_m7(small_run).value
    m2b = va.check_m2b(99, n=3)
    assert m2b.status == "REPORT" and m2b.numbers["median_true_percent"]["pelvis"] > 5.0
    assert max(m2b.numbers["worst_points"].values()) <= 3.0


def test_the_real_swings_run_and_keep_the_identities():
    m8 = va.check_m8()
    assert m8.status == "REPORT" and m8.numbers == {"ran": 3, "of": 3} and m8.label == "PREDICTED"
    assert all(len(line) <= 113 for line in m8.lines)
    assert va.check_r1().status == "PASS" and va.check_r2().status == "PASS"


def test_no_session_means_not_run_and_exit_3(tmp_path):
    check = va.check_court(sessions_dir=tmp_path)
    assert check.status == "NOT RUN" and check.value == "0 of 0 hits compared"
    assert "p =" not in " ".join(check.line()) and "LR" not in " ".join(check.line())
    assert va.exit_code([check], real=True) == 3
    assert va.exit_code([check], real=False) == 0


def test_too_few_hits_give_no_verdict_and_keep_the_fit_out_of_the_table(monkeypatch):
    small = synthetic.session(seed=3, per_block=8)
    monkeypatch.setattr(va.mio, "session_exists", lambda name, d=None: True)
    monkeypatch.setattr(va.mio, "load_tables", lambda names, d=None: [small])
    check = va.check_court(("a", "b"), settings=QUICK)
    assert check.status == "NOT RUN" and f"of {len(small.rows)} hits usable" in check.value
    shown = " ".join(check.line()) + " ".join(check.lines)
    assert "p =" not in shown and "LR" not in shown
    assert "not_a_result" in check.numbers
    assert check.label == "MOCK"  # MOCK input gives MOCK output, even through the court path


def test_a_full_court_run_gives_a_verdict_with_counts(monkeypatch, mock_table):
    table = mock_table
    monkeypatch.setattr(va.mio, "session_exists", lambda name, d=None: True)
    monkeypatch.setattr(va.mio, "load_tables", lambda names, d=None: [table])
    check = va.check_court(("a",), settings=QUICK)
    assert check.status in ("PASS", "FAIL", "UNDECIDED")
    assert check.value.startswith(f"{check.numbers['usable']} of {len(table.rows)} hits usable")
    assert va.exit_code([check], real=True) == {"PASS": 0, "FAIL": 1, "UNDECIDED": 3}[check.status]


def test_the_real_command_exits_3_and_writes_its_table(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(va, "check_m8", lambda: va.Check("M8", "stub", "0 of 0", "", "REPORT", label="PREDICTED"))
    out = tmp_path / "real.json"
    assert va.main(["--real", "--session", "no-such-session", "--json", str(out)]) == 3
    written = json.loads(out.read_text())
    assert written["exit_code"] == 3 and written["report_only"] is True and written["label"] == "PREDICTED"
    printed = capsys.readouterr().out
    assert "NOT RUN" in printed and max(len(line) for line in printed.splitlines()) <= 120


def test_seed_sets_and_marks():
    assert va.seed_set(0) == va.FULL and va.seed_set(1).seed != va.FULL.seed
    with pytest.raises(ValueError):
        va.seed_set(-1)
    close = va.Check("X1", "a check", "2.8", "at most 3", "PASS", marginal=True)
    assert "MARGINAL" in close.line()[-1] and va.summary([close]).endswith("MARGINAL: X1")
    assert va._near_max(2.8, 3.0) and not va._near_max(2.0, 3.0)
    assert va._near_min(0.85, 0.80) and not va._near_min(1.0, 0.95) and not va._near_min(0.995, 0.95)
    assert va.exit_code([replace(close, status="FAIL")], real=False) == 1


def test_the_json_carries_labels_and_report_only(tmp_path):
    report = va.as_report([va.check_s4()], "synthetic", 1.0, 0, 0)
    path = mio.write_report(tmp_path / "v.json", report)
    written = json.loads(path.read_text())
    assert written["label"] == "MOCK" and written["report_only"] is True and written["checks"][0]["id"] == "S4"
