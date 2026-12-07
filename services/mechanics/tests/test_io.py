"""Reading swing and watch files, and writing reports only where allowed. Owner: aryan."""

from __future__ import annotations

import json

import numpy as np
import pytest

from mechanics import io as mio
from mechanics.errors import MechanicsError, SwingFileError
from mechanics.labels import fit_width, stamp

REPORT = {"report_only": True, "label": "MOCK", "x": float("nan"), "n": np.int64(3), "a": np.arange(2)}


def test_a_report_is_written_as_plain_json_where_asked(tmp_path):
    out = mio.write_report(tmp_path / "deep" / "r.json", REPORT)
    written = json.loads(out.read_text())
    assert written == {"report_only": True, "label": "MOCK", "x": None, "n": 3, "a": [0, 1]}


@pytest.mark.parametrize("rel", ["data/raw/x.json", "data/processed/trials/x.json", "docs/showcase/x.json"])
def test_forbidden_places_are_refused(tmp_path, rel):
    with pytest.raises(MechanicsError, match="never writes under"):
        mio.write_report(tmp_path / rel, REPORT)
    assert not (tmp_path / rel).exists()


@pytest.mark.parametrize("rel", ["data/processed/sessions/s1/x.json", "data/processed/x.json"])
def test_data_processed_is_refused_outside_frontier(tmp_path, rel):
    with pytest.raises(MechanicsError, match="only inside data/processed/frontier"):
        mio.write_report(tmp_path / rel, REPORT)
    assert not (tmp_path / rel).exists()
    out = mio.write_report(tmp_path / "data/processed/frontier/mechanics/x.json", REPORT)
    assert out.is_file()


def test_a_report_needs_its_label_and_a_json_name(tmp_path):
    with pytest.raises(MechanicsError, match="report_only"):
        mio.write_report(tmp_path / "r.json", {"label": "MOCK"})
    with pytest.raises(MechanicsError, match="ends in .json"):
        mio.write_report(tmp_path / "r.txt", REPORT)


def test_the_default_folder_is_the_packages_own():
    assert mio.DEFAULT_OUT_DIR.relative_to(mio.REPO).as_posix() == "data/processed/frontier/mechanics"


def test_damaged_swing_files_say_what_is_wrong(tmp_path):
    with pytest.raises(SwingFileError, match="no swing file"):
        mio.read_swing(tmp_path / "missing.json")
    (tmp_path / "bad.json").write_text("{")
    with pytest.raises(SwingFileError, match="not valid JSON"):
        mio.read_swing(tmp_path / "bad.json")
    (tmp_path / "short.json").write_text(json.dumps({"frames": [{"joints": [[0, 0, 0]] * 5}]}))
    with pytest.raises(SwingFileError, match="33 joints"):
        mio.read_swing(tmp_path / "short.json")


def test_watch_windows_are_read_in_seconds(tmp_path):
    path = tmp_path / "w.json"
    path.write_text(json.dumps({"t_ms": [-20, -10, 0, 10, 20], "roll_rate_dps": [1, 2, 3, 2, 1]}))
    w = mio.read_watch_window(path)
    assert np.allclose(w["t_s"], [-0.02, -0.01, 0.0, 0.01, 0.02]) and w["roll_deg"] is None
    path.write_text(json.dumps({"t_ms": [0, 1, 2, 3, 4], "roll_rate_dps": [1, 2]}))
    with pytest.raises(SwingFileError, match="samples"):
        mio.read_watch_window(path)
    many = tmp_path / "many.json"
    many.write_text(json.dumps({"hits": [{"block": "b1", "t_ms": [0, 10, 20, 30, 40], "roll_rate_dps": [1] * 5}]}))
    hits = mio.read_watch_windows(many)
    assert hits[0]["block"] == "b1" and np.allclose(hits[0]["t_s"][-1], 0.04)


def test_session_names_are_checked_before_anything_is_opened(tmp_path):
    for bad in ("../x", ".hidden", "a/b", ""):
        assert mio.session_exists(bad, tmp_path) is False
    with pytest.raises(MechanicsError, match="not a session name"):
        mio.load_tables(["../x"], tmp_path)
    with pytest.raises(MechanicsError, match="at least one session"):
        mio.load_tables([], tmp_path)
    assert mio.session_exists("2026-12-05-data1", tmp_path) is False


def test_labels_are_only_mock_or_predicted_and_lines_fit():
    assert stamp({"x": 1}, "MOCK") == {"report_only": True, "label": "MOCK", "x": 1}
    with pytest.raises(ValueError):
        stamp({"x": 1}, "MEASURED")
    wrapped = fit_width(["  " + "word " * 60, "short"])
    assert max(len(line) for line in wrapped) <= 120 and wrapped[-1] == "short"
    assert all(line.startswith("  ") for line in wrapped[:-1])
