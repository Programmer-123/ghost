"""The two commands: --real with no court session says so and exits 0; fit names what is missing. Owner: aryan."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from wristnet import fit as wfit
from wristnet import io as wio
from wristnet import validate


def test_validate_real_without_sessions_says_so_and_exits_0(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                            capsys: pytest.CaptureFixture[str]):
    monkeypatch.setattr(wio, "PROCESSED_SESSIONS", tmp_path)
    out_json = tmp_path / "out" / "real.json"
    assert validate.main(["--real", "--json", str(out_json)]) == 0
    text = capsys.readouterr().out
    assert "No court session exists yet" in text and "--test-session 2026-12-06-data2" in text
    assert "MEASURED" not in text  # nothing was measured
    report = json.loads(out_json.read_text())
    assert report["report_only"] is True and report["checks"][0]["result"] == "REPORT"


def test_fit_on_a_missing_session_exits_2_with_a_plain_message(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                                capsys: pytest.CaptureFixture[str]):
    monkeypatch.setattr(wio, "PROCESSED_SESSIONS", tmp_path)
    assert wfit.main(["--session", "nope"]) == 2
    assert "no hit table for session nope" in capsys.readouterr().err


def test_check_lines_carry_id_value_bar_and_result():
    line = validate.Check("W9", "something", "+0.100", ">= 0.1", "PASS").line()
    assert line.startswith("W9") and line.rstrip().endswith("PASS") and "+0.100" in line
