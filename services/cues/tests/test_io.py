"""Tests for cues.io: where reports may be written and what is never read. Owner: aryan."""

from __future__ import annotations

import json
import os

import pytest

from coach.hits import REPO_ROOT

from cues import io as cio
from cues.core import CuesError

OK = {"report_only": True, "x": 1}


def test_reports_go_to_a_given_path_and_must_say_report_only(tmp_path):
    out = cio.write_json(tmp_path / "a" / "r.json", OK)
    assert json.loads(out.read_text())["report_only"] is True
    with pytest.raises(CuesError, match="report_only"):
        cio.write_json(tmp_path / "b.json", {"x": 1})


@pytest.mark.parametrize("parts", [("data", "raw", "x.json"), ("data", "Raw", "x.json"),
                                   ("DATA", "RAW", "s", "x.json"),
                                   ("data", "processed", "sessions", "x.json"), ("data", "processed", "trials", "x"),
                                   ("data", "Processed", "frontier", "other", "x.json"),
                                   ("docs", "showcase", "results.json"), ("docs", "Showcase", "Results.json")])
def test_never_written_inside_the_repo_data_folders(parts):
    path = REPO_ROOT.joinpath(*parts)
    before = path.read_bytes() if path.is_file() else None
    with pytest.raises(CuesError):
        cio.write_json(path, OK)
    assert (path.read_bytes() if path.is_file() else None) == before


def test_a_symlink_into_data_raw_is_followed_and_refused(tmp_path):
    link = tmp_path / "sneaky"
    os.symlink(REPO_ROOT / "data" / "raw", link)
    with pytest.raises(CuesError, match="data/raw"):
        cio.write_json(link / "x.json", OK)


def test_an_existing_report_in_the_own_folder_is_never_overwritten(tmp_path, monkeypatch):
    data = tmp_path / "data"
    monkeypatch.setattr(cio, "DATA", data)
    monkeypatch.setattr(cio, "DEFAULT_OUT", data / "processed" / "frontier" / "cues")
    first = cio.write_json(data / "processed" / "frontier" / "cues" / "v.json", OK)
    assert first.exists()
    with pytest.raises(CuesError, match="never overwrites"):
        cio.write_json(data / "processed" / "frontier" / "CUES" / "v.json", OK)
    with pytest.raises(CuesError, match="outside"):
        cio.write_json(data / "processed" / "sessions" / "v.json", OK)


def test_trials_and_env_files_are_never_read(tmp_path):
    link = tmp_path / "t"
    os.symlink(REPO_ROOT / "data" / "processed" / "trials", link)
    for p in (link / "cues.jsonl", REPO_ROOT / "data" / "Processed" / "TRIALS" / "x.jsonl", tmp_path / ".env.local"):
        with pytest.raises(CuesError, match="never"):
            cio.read_deliveries(p)
    with pytest.raises(CuesError, match="blind trial"):
        cio.default_log("2026-12-09-trial1", tmp_path)
    with pytest.raises(CuesError, match="blind trial"):
        cio.load_session("2026-12-09-trial1", tmp_path)


def test_a_missing_log_is_empty_and_a_broken_one_is_an_error(tmp_path):
    assert cio.read_deliveries(tmp_path / "none.jsonl") == ([], 0)
    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"player": "p"}\n', encoding="utf-8")
    with pytest.raises(CuesError, match="missing"):
        cio.read_deliveries(bad)
    bad.write_text("not json\n", encoding="utf-8")
    with pytest.raises(CuesError, match="not JSON"):
        cio.read_deliveries(bad)
