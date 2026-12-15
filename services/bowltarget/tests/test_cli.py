"""The command line: check, mock, report, and the label command's refusals. Owner: aryan."""

from __future__ import annotations

import json

import pytest
import yaml

from bowltarget import io
from bowltarget import mock
from bowltarget.cli import main


def test_mock_writes_a_new_folder_and_refuses_an_old_one(tmp_path, capsys):
    assert main(["mock", "--out", str(tmp_path / "m")]) == 0
    out = capsys.readouterr().out
    assert out.startswith(f"MOCK session {mock.NAME}:")
    raw = yaml.safe_load((tmp_path / "m" / "raw" / mock.NAME / "session.yaml").read_text())
    assert raw["mock"] is True and list(raw["bowling"]["targets"]) == list(mock.KINDS)
    assert main(["mock", "--out", str(tmp_path / "m")]) == 2
    assert "already exists" in capsys.readouterr().err


def test_check_on_the_mock_session(tmp_path, capsys):
    p = mock.write(tmp_path / "m")
    assert main(["check", str(p["session"])]) == 0
    out = capsys.readouterr().out
    assert "Block yorkers: yorker, 0.40 m to 2.00 m" in out and "to a left-hand batter" in out


def test_report_mock(tmp_path, capsys):
    assert main(["report", "--mock", "--out", str(tmp_path / "o")]) == 0
    out = capsys.readouterr().out
    assert "good-length: 11 of 23 in the zone" in out and "short: 6 of 10 in the zone" in out
    folder = tmp_path / "o" / mock.NAME
    rep = json.loads((folder / "target_practice.json").read_text())
    assert rep["label"] == "MOCK" and rep["report_only"] is True
    assert main(["report", "--mock", "--out", str(tmp_path / "o")]) == 0  # a second run never overwrites
    assert (folder / "target_practice_2.html").is_file()


@pytest.mark.parametrize("name, text", [
    ("radar.json", json.dumps({"deliveries": [{"delivery_id": "d001", "pace_kph": 131.0}]})),
    ("radar.csv", "delivery_id,pace_kph\nd001,131\nd002,\n"),
])
def test_report_from_files_with_a_radar_file(tmp_path, capsys, name, text):
    p = mock.write(tmp_path / "m")
    radar = tmp_path / name
    radar.write_text(text)
    assert main(["report", "--config", str(p["session"]), "--labels", str(p["labels"]), "--radar", str(radar),
                 "--out", str(tmp_path / "o")]) == 0
    capsys.readouterr()
    table = io.read_json(tmp_path / "o" / mock.NAME / "deliveries.json")
    assert next(r for r in table["rows"] if r["delivery_id"] == "d001")["pace_kph"] == 131.0


def test_report_needs_its_files(tmp_path, capsys):
    assert main(["report"]) == 2
    assert "needs --config" in capsys.readouterr().err
    p = mock.write(tmp_path / "m")
    assert main(["report", "--config", str(p["session"]), "--labels", str(tmp_path / "none.jsonl")]) == 2


def test_report_refuses_to_write_into_raw_data(tmp_path, capsys):
    p = mock.write(tmp_path / "m")
    bad = io.REPO / "data" / "raw" / "bowltarget-test-never"
    assert main(["report", "--config", str(p["session"]), "--labels", str(p["labels"]), "--out", str(bad)]) == 2
    assert not bad.exists()


def test_label_needs_a_clip_and_a_session(capsys):
    assert main(["label"]) == 2
    assert "give --clip and --session" in capsys.readouterr().err


@pytest.mark.parametrize("name", ["../x", "a/b", ".hidden"])
def test_label_refuses_odd_session_names(tmp_path, name, capsys):
    """Refused before any server starts."""
    assert main(["label", "--mock", "--session", name, "--out", str(tmp_path)]) == 2
    assert not (tmp_path / "labels").exists()
