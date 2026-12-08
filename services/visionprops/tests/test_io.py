"""The guards: no write in data/raw or data/processed, no overwrite, no blind trials, any case. Owner: aryan.

Our own folder data/processed/frontier/visionprops is the one exception for writes. Symlinks are followed first.
"""

from __future__ import annotations

import json
import os

import pytest

from visionprops import io as vio
from visionprops.errors import GuardError, InputError


@pytest.fixture
def repo(tmp_path):
    root = tmp_path / "repo"
    for part in ("data/raw/sessions", "data/processed/sessions", "data/processed/trials", "docs/showcase"):
        (root / part).mkdir(parents=True)
    (root / "data/processed/trials/order.json").write_text("{}")
    return root


def test_a_new_file_is_written_once_and_never_overwritten(tmp_path):
    p = tmp_path / "out" / "report.json"
    vio.write_json(p, {"report_only": True, "x": float("nan")})
    assert json.loads(p.read_text()) == {"report_only": True, "x": None}
    with pytest.raises(GuardError):
        vio.write_json(p, {"report_only": True, "x": 2})
    assert json.loads(p.read_text())["x"] is None


def test_a_symlinked_final_file_is_refused_even_when_dangling(tmp_path, repo):
    target = repo / "data/raw/sessions/session.yaml"
    target.write_text("keep")
    link = tmp_path / "link.json"
    link.symlink_to(target)
    with pytest.raises(GuardError):
        vio.write_new(link, "x", repo)
    dangling = tmp_path / "dangling.json"
    dangling.symlink_to(repo / "data/raw/sessions/new.yaml")
    with pytest.raises(GuardError):
        vio.write_new(dangling, "x", repo)
    assert target.read_text() == "keep" and not (repo / "data/raw/sessions/new.yaml").exists()


@pytest.mark.parametrize("where", ["data/raw/x.json", "data/Raw/x.json", "DATA/raw/sessions/x.json",
                                   "data/processed/x.json", "data/Processed/other/x.json",
                                   "docs/showcase/results.json"])
def test_forbidden_places_are_refused_in_any_case(repo, where):
    with pytest.raises(GuardError):
        vio.check_write_target(repo / where, repo)


def test_a_symlinked_folder_into_data_raw_is_refused(tmp_path, repo):
    link = tmp_path / "innocent"
    link.symlink_to(repo / "data/raw", target_is_directory=True)
    with pytest.raises(GuardError):
        vio.write_new(link / "x.json", "x", repo)


def test_our_own_folder_is_allowed(repo):
    p = vio.write_new(repo / "data/processed/frontier/visionprops/v.json", "{}", repo)
    assert p.read_text() == "{}"
    assert vio.check_write_target(repo / "data/Processed/Frontier/VisionProps/w.json", repo)


def test_every_output_says_report_only(tmp_path):
    with pytest.raises(GuardError):
        vio.write_json(tmp_path / "a.json", {"x": 1})


@pytest.mark.parametrize("where", ["data/processed/trials/order.json", "data/Processed/TRIALS/order.json"])
def test_the_trials_are_never_opened(repo, where):
    with pytest.raises(GuardError):
        vio.check_read(repo / where, repo)


def test_a_symlink_into_the_trials_is_refused(tmp_path, repo):
    f = tmp_path / "swing.json"
    f.symlink_to(repo / "data/processed/trials/order.json")
    d = tmp_path / "folder"
    d.symlink_to(repo / "data/processed/trials", target_is_directory=True)
    for p in (f, d / "order.json"):
        with pytest.raises(GuardError):
            vio.check_read(p, repo)


def test_a_session_whose_swings_lead_into_the_trials_is_refused(tmp_path, repo):
    sessions = tmp_path / "sessions"
    (sessions / "2026-12-05-data1").mkdir(parents=True)
    os.symlink(repo / "data/processed/trials", sessions / "2026-12-05-data1" / "swings")
    with pytest.raises(GuardError):
        vio.list_swings("2026-12-05-data1", sessions)


def test_a_trial_session_is_refused_by_name(tmp_path):
    with pytest.raises(GuardError):
        vio.list_swings("2026-12-09-trial", tmp_path)
    with pytest.raises(InputError):
        vio.list_swings("../trials", tmp_path)


def test_a_malformed_swing_file_is_an_input_error(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    with pytest.raises(InputError):
        vio.load_swing(bad)
    other = tmp_path / "other.json"
    other.write_text('{"frames": 3}')
    with pytest.raises(InputError):
        vio.load_swing(other)


def test_next_free_never_reuses_a_name(tmp_path):
    first = vio.next_free(tmp_path, "validate-real")
    first.write_text("{}")
    assert vio.next_free(tmp_path, "validate-real").name == "validate-real-2.json"


def test_a_session_with_one_file_leading_into_the_trials_is_refused_before_loading(tmp_path, repo):
    session = repo / "data/processed/sessions" / "2026-12-05-data1"
    (session / "swings").mkdir(parents=True)
    (session / "swings" / "h000.json").write_text("{}")
    assert vio.check_session_tree("2026-12-05-data1", repo / "data/processed/sessions", repo) == 2
    os.symlink(repo / "data/processed/trials/order.json", session / "hits.parquet")
    with pytest.raises(GuardError):
        vio.check_session_tree("2026-12-05-data1", repo / "data/processed/sessions", repo)
    os.remove(session / "hits.parquet")
    os.symlink(repo / "data/processed/TRIALS", session / "swings" / "more")
    with pytest.raises(GuardError):
        vio.check_session_tree("2026-12-05-data1", repo / "data/processed/sessions", repo)


@pytest.mark.parametrize("nested", ["data/processed/trials/data/processed/frontier/visionprops/x.json",
                                    "data/processed/sessions/s1/data/processed/frontier/visionprops/x.json",
                                    "DATA/Processed/Trials/data/processed/frontier/visionprops/x.json",
                                    "services/data/processed/frontier/visionprops/live/registry.jsonl"])
def test_a_path_that_only_contains_the_own_folder_is_refused(repo, nested):
    with pytest.raises(GuardError):
        vio.check_write_target(repo / nested, repo)
    with pytest.raises(GuardError):
        vio.write_new(repo / nested, "x", repo)
    assert not (repo / nested).exists()


def test_the_own_folder_itself_is_allowed_in_any_case(repo):
    assert vio.check_write_target(repo / "data/processed/frontier/visionprops/live/registry.jsonl", repo)
    assert vio.check_write_target(repo / "Data/Processed/Frontier/VisionProps/x.json", repo)


def test_a_trials_folder_anywhere_is_refused_for_writes(tmp_path, repo):
    with pytest.raises(GuardError):
        vio.check_write_target(tmp_path / "copy" / "data" / "processed" / "trials" / "x.json", repo)


def test_appending_only_to_a_regular_registry_in_the_own_folder(tmp_path, repo):
    own = repo / "data/processed/frontier/visionprops/live"
    own.mkdir(parents=True)
    (own / "registry.jsonl").write_text("")
    assert vio.check_append_target(own / "registry.jsonl", repo)
    other = tmp_path / "elsewhere.jsonl"
    other.write_text("")
    with pytest.raises(GuardError):
        vio.check_append_target(other, repo)
    os.symlink(other, own / "linked.jsonl")
    with pytest.raises(GuardError):
        vio.check_append_target(own / "linked.jsonl", repo)
    trial = repo / "data/processed/trials/registry.jsonl"
    trial.write_text("")
    with pytest.raises(GuardError):
        vio.check_append_target(trial, repo)


@pytest.mark.parametrize("name", ["2026-12-09-TRIAL", "2026-12-09-Trial", "2026-12-09-trial"])
def test_a_trial_session_name_is_refused_in_any_case(tmp_path, name):
    with pytest.raises(GuardError):
        vio.check_session_name(name)
    with pytest.raises(GuardError):
        vio.list_swings(name, tmp_path)
