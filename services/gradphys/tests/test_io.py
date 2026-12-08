"""The write guard and the readers' refusals. Every write goes to pytest's tmp_path. Owner: aryan."""

from __future__ import annotations

import json
import os

import pytest

from gradphys import io
from gradphys.errors import InputFileError, WriteRefused

OK = {"report_only": True, "x": 1}


def fake_repo(tmp_path):
    for d in ("data/raw", "data/processed/trials", "data/processed/sessions", "data/processed/frontier/gradphys",
              "docs/showcase"):
        (tmp_path / d).mkdir(parents=True)
    return tmp_path


def test_writes_a_new_file_in_its_own_folder_and_outside_data(tmp_path):
    repo = fake_repo(tmp_path)
    p = io.write_json(repo / "data/processed/frontier/gradphys/a.json", OK, repo)
    assert json.loads(p.read_text())["report_only"] is True
    assert io.write_json(tmp_path / "elsewhere" / "b.json", OK, repo).is_file()


@pytest.mark.parametrize("rel", ["data/raw/x.json", "Data/RAW/x.json", "data/processed/trials/x.json",
                                 "DATA/Processed/Trials/x.json", "data/processed/sessions/x.json",
                                 "docs/showcase/results.json", "data/processed/frontier/causal/x.json"])
def test_refuses_forbidden_places_in_any_case(tmp_path, rel):
    repo = fake_repo(tmp_path)
    with pytest.raises(WriteRefused):
        io.write_json(repo / rel, OK, repo)


def test_refuses_a_symlinked_folder_and_a_symlinked_final_file(tmp_path):
    repo = fake_repo(tmp_path)
    (tmp_path / "out").mkdir()
    os.symlink(repo / "data/raw", tmp_path / "out" / "link")
    with pytest.raises(WriteRefused):
        io.write_json(tmp_path / "out" / "link" / "x.json", OK, repo)
    os.symlink(repo / "data/processed/trials/secret.json", tmp_path / "out" / "file.json")
    with pytest.raises(WriteRefused):
        io.write_json(tmp_path / "out" / "file.json", OK, repo)
    assert not (repo / "data/processed/trials/secret.json").exists()


def test_never_replaces_a_file(tmp_path):
    repo = fake_repo(tmp_path)
    target = tmp_path / "r.json"
    target.write_text("keep")
    with pytest.raises(WriteRefused):
        io.write_json(target, OK, repo)
    assert target.read_text() == "keep"
    os.symlink(tmp_path / "r.json", tmp_path / "s.json")
    with pytest.raises(WriteRefused):
        io.write_json(tmp_path / "s.json", OK, repo)
    assert target.read_text() == "keep"


def test_refuses_a_report_without_report_only(tmp_path):
    with pytest.raises(WriteRefused):
        io.write_json(tmp_path / "x.json", {"x": 1}, fake_repo(tmp_path))


def test_readers_refuse_trials_and_bad_files(tmp_path):
    with pytest.raises(InputFileError):
        io.read_swing(io.REPO / "data" / "processed" / "trials" / "x.json")
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    with pytest.raises(InputFileError):
        io.read_swing(bad)
    with pytest.raises(InputFileError):
        io.read_swing(tmp_path / "missing.json")
    with pytest.raises(InputFileError):
        io.load_session("2026-12-09-trial1", sessions_dir=tmp_path)


def test_session_names_lists_data_sessions_only(tmp_path):
    for name in ("2026-12-05-data1", "2026-12-09-trial1", "notes"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "hits.parquet").write_bytes(b"")
    assert io.session_names(tmp_path) == ["2026-12-05-data1"]
