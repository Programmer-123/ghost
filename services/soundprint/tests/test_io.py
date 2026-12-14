"""The write guard (symlinks, letter case, no overwrite), trial refusal and the label file. Owner: aryan."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from soundprint import io as sio
from soundprint.core import SoundprintError

PAYLOAD = {"report_only": True, "label": "MOCK"}


def _repo(tmp_path: Path) -> Path:
    for sub in ("data/raw/sessions", "data/processed/sessions", "data/processed/trials", "docs/showcase"):
        (tmp_path / sub).mkdir(parents=True)
    return tmp_path


def test_reports_go_to_the_packages_own_folder_and_are_never_overwritten(tmp_path: Path):
    root = _repo(tmp_path)
    target = root / "data" / "processed" / "frontier" / "soundprint" / "a.json"
    assert sio.write_json(target, PAYLOAD, repo_root=root) == target.resolve()
    assert json.loads(target.read_text())["report_only"] is True
    with pytest.raises(SoundprintError, match="never overwrites"):
        sio.write_json(target, PAYLOAD, repo_root=root)
    with pytest.raises(SoundprintError, match="never overwrites"):
        sio.write_json(root / "DATA" / "Processed" / "FRONTIER" / "SoundPrint" / "a.json", PAYLOAD, repo_root=root)


@pytest.mark.parametrize("rel", ["data/raw/x.json", "Data/RAW/sessions/x.json", "data/processed/x.json",
                                 "data/processed/trials/x.json", "DATA/processed/sessions/s/x.json",
                                 "docs/showcase/results.json", "docs/Showcase/RESULTS.json"])
def test_writes_into_data_raw_data_processed_or_results_are_refused_in_any_case(tmp_path: Path, rel: str):
    root = _repo(tmp_path)
    with pytest.raises(SoundprintError):
        sio.write_json(root / rel, PAYLOAD, repo_root=root)
    assert not (root / rel).exists()


def test_a_symlink_into_data_raw_is_followed_and_refused(tmp_path: Path):
    root = _repo(tmp_path)
    (root / "out").symlink_to(root / "data" / "raw", target_is_directory=True)
    with pytest.raises(SoundprintError, match="data/raw"):
        sio.write_json(root / "out" / "x.json", PAYLOAD, repo_root=root)
    own = root / "data" / "processed" / "frontier" / "soundprint"
    own.mkdir(parents=True)
    (own / "link.json").symlink_to(root / "data" / "raw" / "y.json")
    with pytest.raises(SoundprintError):
        sio.write_json(own / "link.json", PAYLOAD, repo_root=root)
    assert not (root / "data" / "raw" / "y.json").exists()


def test_a_path_outside_the_data_folders_is_written_and_report_only_is_required(tmp_path: Path):
    root = _repo(tmp_path)
    assert sio.write_json(root / "elsewhere" / "r.json", PAYLOAD, repo_root=root).is_file()
    with pytest.raises(SoundprintError, match="report_only"):
        sio.write_json(root / "elsewhere" / "s.json", {"label": "MOCK"}, repo_root=root)


@pytest.mark.parametrize("name", ["2026-12-09-trial1", "2026-12-09-TRIAL2", "", "../x", "a/b"])
def test_trial_sessions_and_bad_names_are_refused(name: str):
    with pytest.raises(SoundprintError):
        sio.check_session_name(name)


def test_the_label_file_is_read_and_a_broken_one_is_an_input_error(tmp_path: Path):
    p = tmp_path / "s.json"
    assert sio.read_labels(p) == ({}, "PREDICTED")
    p.write_text(json.dumps({"label": "MOCK", "hits": [{"hit_id": "a", "u_m": 0.01, "v_m": 0.0},
                                                       {"hit_id": "b", "u_m": None, "v_m": 0.0}]}))
    marks, label = sio.read_labels(p)
    assert marks == {"a": (0.01, 0.0)} and label == "MOCK"
    p.write_text("{not json")
    with pytest.raises(SoundprintError, match="can't read"):
        sio.read_labels(p)
    with pytest.raises(SoundprintError, match="--labels"):
        sio.label_file("s", "camera")


def _fake_repo(tmp_path: Path) -> Path:
    root = _repo(tmp_path)
    for sub in ("data/processed/sessions/s1", "data/processed/trials/T1", "data/processed/frontier", "services/x"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    (root / "services" / "x" / "code.py").write_text("ORIGINAL = 1\n")
    (root / "docs" / "showcase" / "SHOWCASE.md").write_text("original doc\n")
    return root


@pytest.mark.parametrize("target", ["data/processed/sessions/s1", "data/processed/trials/T1", "outside"])
def test_a_symlinked_own_folder_is_refused(tmp_path: Path, target: str):
    root = _fake_repo(tmp_path)
    dest = root / target
    dest.mkdir(parents=True, exist_ok=True)
    own = root / "data" / "processed" / "frontier" / "soundprint"
    own.symlink_to(dest, target_is_directory=True)
    with pytest.raises(SoundprintError):
        sio.write_json(own / "new.json", PAYLOAD, repo_root=root)
    assert list(dest.iterdir()) == []


def test_a_symlinked_frontier_folder_is_refused(tmp_path: Path):
    root = _fake_repo(tmp_path)
    (root / "data" / "processed" / "frontier").rmdir()
    (root / "data" / "processed" / "frontier").symlink_to(root / "data" / "processed" / "sessions",
                                                          target_is_directory=True)
    with pytest.raises(SoundprintError):
        sio.write_json(root / "data" / "processed" / "frontier" / "soundprint" / "n.json", PAYLOAD, repo_root=root)
    assert not (root / "data" / "processed" / "sessions" / "soundprint").exists()


@pytest.mark.parametrize("rel", ["services/x/code.py", "docs/showcase/SHOWCASE.md"])
def test_no_existing_file_is_overwritten_anywhere(tmp_path: Path, rel: str):
    root = _fake_repo(tmp_path)
    before = (root / rel).read_text()
    with pytest.raises(SoundprintError, match="never overwrites"):
        sio.write_json(root / rel, PAYLOAD, repo_root=root)
    assert (root / rel).read_text() == before


def test_a_final_file_that_is_a_symlink_is_refused_anywhere(tmp_path: Path):
    root = _fake_repo(tmp_path)
    (root / "link.json").symlink_to(root / "elsewhere.json")  # dangling: would create elsewhere.json
    with pytest.raises(SoundprintError, match="symlink"):
        sio.write_json(root / "link.json", PAYLOAD, repo_root=root)
    assert not (root / "elsewhere.json").exists()


def test_the_read_guard_refuses_trials_by_path_or_name_in_any_case(tmp_path: Path):
    (tmp_path / "data" / "Processed" / "TRIALS").mkdir(parents=True)
    (tmp_path / "d").symlink_to(tmp_path / "data" / "Processed" / "TRIALS", target_is_directory=True)
    for p in (tmp_path / "d" / "x.json", tmp_path / "data" / "processed" / "trials" / "y.json",
              tmp_path / "raw" / "2026-12-09-Trial2" / "phone" / "a.wav"):
        with pytest.raises(SoundprintError, match="trial"):
            sio.guard_read(p, "a file")
    with pytest.raises(SoundprintError, match="trial"):
        sio.guard_read(tmp_path / "raw" / "dryrun-trial", "the raw session folder", session_folder=True)
    assert sio.guard_read(tmp_path / "raw" / "2026-12-08-data1", "the raw session folder", session_folder=True)
    for clip in ("../a.wav", "phone/a.wav", "a\\b.wav", ".."):
        with pytest.raises(SoundprintError, match="path separator"):
            sio.check_clip_name(clip)
    assert sio.check_clip_name("clipB00.wav") == "clipB00.wav"
