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
