"""The two commands: --real never exits 0 after comparing nothing; fit names what is missing. Owner: aryan."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from wristnet import fit as wfit
from wristnet import io as wio
from wristnet import validate


def test_validate_real_without_sessions_says_not_run_and_exits_3(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                                 capsys: pytest.CaptureFixture[str]):
    monkeypatch.setattr(wio, "PROCESSED_SESSIONS", tmp_path)
    out_json = tmp_path / "out" / "real.json"
    assert validate.main(["--real", "--json", str(out_json)]) == 3
    text = capsys.readouterr().out
    assert "NOT RUN: no court session exists yet" in text and "--test-session 2026-12-06-data2" in text
    assert "0 PASS, 0 FAIL, 0 REPORT, 1 NOT RUN" in text and "exit 3" in text
    assert "MEASURED" not in text and "PREDICTED" not in text  # nothing was measured or scored
    report = json.loads(out_json.read_text())
    assert report["report_only"] is True and report["exit_code"] == 3
    assert report["label"] is None and report["inputs_label"] is None
    assert report["checks"][0]["result"] == "NOT RUN" and report["checks"][0]["label"] is None


def test_validate_real_that_cannot_score_exits_3(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]):
    def no_windows(session: str) -> wio.SessionWindows:
        raise wio.SessionDataError(f"no watch clock fits for {session}")

    monkeypatch.setattr(wio, "session_exists", lambda session: True)
    monkeypatch.setattr(wio, "windows", no_windows)
    assert validate.main(["--real", "--session", "a", "--test-session", "b"]) == 3
    text = capsys.readouterr().out
    assert "NOT RUN: the watch windows could not be cut: no watch clock fits for a" in text
    assert "0 PASS, 0 FAIL, 0 REPORT, 1 NOT RUN" in text and not any(ln.endswith(" PASS") for ln in text.splitlines())


def _court(n_test: int, gain: float, p: float) -> dict:
    return {"test_session": "sun", "target": "wall_y_m", "label": "PREDICTED",
            "gain": {"value": gain, "p_within_block_shuffle": p},
            "usable": {"sat": {"usable": 40, "of": 50}, "sun": {"usable": n_test, "of": 30}}}


def test_court_verdict_needs_enough_test_hits_before_it_can_pass_or_fail():
    few = _court(wfit.COURT_MIN_TEST_HITS - 1, 0.3, 0.001)
    assert wfit.court_status(few) == "NOT RUN" and wfit.court_verdict(few).startswith("NOT RUN")
    assert "sun: 19 of 30 hits usable" in wfit.court_verdict(few) and "0.300" not in wfit.court_verdict(few)
    assert wfit.court_value(few) == "no verdict: 19 of 30 Sunday hits (need 20)"
    assert wfit.court_value(_court(20, 0.3, 0.001)).startswith("+0.300 (p 0.001")
    assert wfit.court_status(_court(20, 0.3, 0.001)) == "PASS"
    assert wfit.court_status(_court(20, 0.3, 0.05)) == "FAIL"  # p must be below 0.05
    assert wfit.court_status(_court(20, -0.01, 0.001)) == "FAIL"
    assert wfit.court_status({**_court(20, 0.3, 0.001), "test_session": None}) == "NOT RUN"


def test_fit_on_a_missing_session_exits_2_with_a_plain_message(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                                capsys: pytest.CaptureFixture[str]):
    monkeypatch.setattr(wio, "PROCESSED_SESSIONS", tmp_path)
    assert wfit.main(["--session", "nope"]) == 2
    assert "no hit table for session nope" in capsys.readouterr().err


def test_check_lines_carry_id_value_bar_and_result():
    line = validate.Check("W9", "something", "+0.100", ">= 0.1", "PASS").line()
    assert line.startswith("W9") and line.rstrip().endswith("PASS") and "+0.100" in line
