"""Tests for causal.report: the command prints every table, labelled, and writes only where told. Owner: aryan."""

from __future__ import annotations

import json

import pytest

from causal import report


def test_synthetic_report_prints_six_labelled_tables(capsys, tmp_path, monkeypatch):
    from causal import analysis
    monkeypatch.setattr(analysis.rules, "rules_shifts", lambda *a, **k: None)  # RULES is tested in test_analysis
    out_path = tmp_path / "r.json"
    assert report.main(["--synthetic", "--deals", "19", "--json", str(out_path)]) == 0
    text = capsys.readouterr().out
    for head in ("1. What each instruction did", "2. Drift across", "3. Two slopes", "4. Instructions as instruments",
                 "5. Interventional calibration", "6. Per fix"):
        line = next(ln for ln in text.splitlines() if ln.startswith(head))
        assert "MOCK" in line and "report only" in line
    assert "MEASURED" not in text and "This run is NOT the registered test" in text
    saved = json.loads(out_path.read_text())
    assert saved["report_only"] is True and saved["label"] == "MOCK"
    assert "_arrays" not in saved["sessions"][0]


def test_arguments(capsys):
    with pytest.raises(SystemExit):
        report.main([])
    with pytest.raises(SystemExit):
        report.main(["--synthetic", "--session", "2026-12-05-data1"])


def test_missing_session_says_so(capsys, tmp_path):
    assert report.main(["--session", "2026-12-05-data1", "--sessions-dir", str(tmp_path)]) == 2
    assert "Nothing was written" in capsys.readouterr().err
