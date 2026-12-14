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


def _trial_and_spy(tmp_path, monkeypatch):
    """A sessions folder holding a trial session, and a spy on every hit-table and swing-file open."""
    import coach.hits
    import mechanics.io

    sessions = tmp_path / "sessions"
    trial = sessions / "2026-12-09-trial"
    (trial / "swings").mkdir(parents=True)
    (trial / "hits.parquet").write_bytes(b"secret order")
    (trial / "swings" / "h1.json").write_text("{}")
    opened = []

    def spy(path, *a, **k):
        opened.append(str(path))
        raise AssertionError(f"opened {path}")

    monkeypatch.setattr(coach.hits, "read_parquet", spy)
    monkeypatch.setattr(mechanics.io, "read_swing", spy)
    return sessions, trial, opened


def test_a_data_named_symlink_to_a_trial_folder_is_never_listed_or_opened(tmp_path, monkeypatch):
    sessions, trial, opened = _trial_and_spy(tmp_path, monkeypatch)
    os.symlink(trial, sessions / "2026-12-05-data")
    assert io.session_names(sessions) == []
    with pytest.raises(InputFileError):
        io.load_session("2026-12-05-data", sessions)
    with pytest.raises(InputFileError):
        io.hit_swing("2026-12-05-data", "h1", sessions)
    # the same through a folder outside the sessions folder that holds a trials folder
    (tmp_path / "data/processed/trials/2026-12-06-data").mkdir(parents=True)
    os.symlink(tmp_path / "data/processed/trials/2026-12-06-data", sessions / "2026-12-06-data")
    assert io.session_names(sessions) == []
    with pytest.raises(InputFileError):
        io.load_session("2026-12-06-data", sessions)
    assert opened == []


def test_a_hits_file_or_swing_file_linked_to_a_trial_is_never_opened(tmp_path, monkeypatch):
    sessions, trial, opened = _trial_and_spy(tmp_path, monkeypatch)
    data = sessions / "2026-12-05-data"
    (data / "swings").mkdir(parents=True)
    os.symlink(trial / "hits.parquet", data / "hits.parquet")
    os.symlink(trial / "swings" / "h1.json", data / "swings" / "h1.json")
    assert io.session_names(sessions) == []
    with pytest.raises(InputFileError):
        io.load_session("2026-12-05-data", sessions)
    with pytest.raises(InputFileError):
        io.hit_swing("2026-12-05-data", "h1", sessions)
    assert opened == []


def test_a_real_data_session_folder_is_accepted(tmp_path):
    sessions = tmp_path / "sessions"
    (sessions / "2026-12-05-data").mkdir(parents=True)
    (sessions / "2026-12-05-data" / "hits.parquet").write_bytes(b"")
    folder = io.session_folder("2026-12-05-data", sessions)
    assert folder == (sessions / "2026-12-05-data").resolve()
    assert io.session_file(folder, "hits.parquet") == folder / "hits.parquet"
    assert io.session_names(sessions) == ["2026-12-05-data"]


def test_a_damaged_swing_file_is_an_input_error(tmp_path):
    swing = json.loads((io.REPO / "data" / "samples" / "swing_sample.json").read_text())
    swing["frames"][3]["joints"][14] = None  # one null joint
    bad = tmp_path / "null_joint.json"
    bad.write_text(json.dumps(swing))
    with pytest.raises(InputFileError):
        io.read_swing(bad)
