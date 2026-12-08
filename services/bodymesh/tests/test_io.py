"""Tests for the write guard and the session guards. Every path is under pytest's tmp_path. Owner: aryan."""

from __future__ import annotations

import json
import os

import pytest

from bodymesh import io
from bodymesh.core import BodymeshError


@pytest.fixture()
def root(tmp_path):
    r = tmp_path / "repo"
    for sub in ("data/raw/sessions", "data/processed/sessions", "data/processed/trials", "docs/showcase"):
        (r / sub).mkdir(parents=True)
    return r


def test_allowed_places(root, tmp_path):
    own = root / "data" / "processed" / "frontier" / "bodymesh" / "a.json"
    assert io.check_out_path(own, root) == own.resolve()
    assert io.check_out_path(tmp_path / "elsewhere" / "b.json", root) == (tmp_path / "elsewhere" / "b.json")


@pytest.mark.parametrize("rel", ["data/raw/x.json", "data/raw/sessions/s/x.json", "data/processed/sessions/x.json",
                                 "data/processed/trials/x.json", "Data/Raw/x.json", "DATA/processed/Sessions/x.json",
                                 "data/processed/frontier/other/x.json", "docs/showcase/results.json"])
def test_refused_places(root, rel):
    with pytest.raises(BodymeshError):
        io.check_out_path(root / rel, root)


def test_symlinked_folder_and_final_file_are_followed(root, tmp_path):
    link = tmp_path / "link"
    link.symlink_to(root / "data" / "raw")
    with pytest.raises(BodymeshError, match="data/raw"):
        io.check_out_path(link / "x.json", root)
    final = tmp_path / "out.json"
    final.symlink_to(root / "data" / "processed" / "sessions" / "never.json")  # dangling, into data/processed
    with pytest.raises(BodymeshError):
        io.check_out_path(final, root)
    own_link = root / "data" / "processed" / "frontier" / "bodymesh"
    own_link.mkdir(parents=True)
    sneaky = own_link / "x.json"
    sneaky.symlink_to(root / "data" / "raw" / "y.json")
    with pytest.raises(BodymeshError):
        io.check_out_path(sneaky, root)


def test_write_is_new_only_and_report_only(root):
    target = root / "data" / "processed" / "frontier" / "bodymesh" / "r.json"
    io.write_json_new(target, {"report_only": True, "x": float("nan")}, root)
    assert json.loads(target.read_text()) == {"report_only": True, "x": None}
    with pytest.raises(BodymeshError, match="already exists"):
        io.write_json_new(target, {"report_only": True, "x": 2}, root)
    assert json.loads(target.read_text())["x"] is None
    with pytest.raises(BodymeshError, match="report_only"):
        io.write_json_new(target.with_name("s.json"), {"x": 1}, root)


def test_session_guards(tmp_path):
    sessions = tmp_path / "processed" / "sessions"
    trials = tmp_path / "processed" / "trials" / "2026-12-09-trial"
    outside = tmp_path / "x" / "2026-12-06-data2"
    for p in (sessions / "2026-12-05-data1", sessions / "2026-12-09-trial", trials, outside):
        p.mkdir(parents=True)
    (sessions / "2026-12-07-data3").symlink_to(trials)  # a data name that leads into the trials
    (sessions / "2026-12-06-data2").symlink_to(tmp_path / "x" / "2026-12-06-data2")  # outside the sessions folder
    assert io.session_folder("2026-12-05-data1", sessions) == (sessions / "2026-12-05-data1").resolve()
    for bad in ("2026-12-09-trial", "2026-12-09-TRIAL", "2026-12-09-Trial", "../trials", "2026-12-07-data3",
                "2026-12-06-data2", "2026-12-05-data1/../../trials", "", "2026-12-05-pilot"):
        with pytest.raises(BodymeshError):
            io.session_folder(bad, sessions)
    assert io.data_sessions(sessions) == ["2026-12-05-data1"]


def test_a_swing_file_that_leads_outside_its_session_is_refused(tmp_path):
    sessions = tmp_path / "sessions"
    swings = sessions / "2026-12-05-data1" / "swings"
    swings.mkdir(parents=True)
    secret = tmp_path / "trials" / "order.json"
    secret.parent.mkdir()
    secret.write_text("{}")
    (swings / "h001.json").symlink_to(secret)
    with pytest.raises(BodymeshError, match="outside"):
        io.session_clips("2026-12-05-data1", sessions, tmp_path / "outputs")


def test_outputs_folder_stays_in_its_place(tmp_path):
    assert io.outputs_folder("2026-12-05-data1", tmp_path).name == "2026-12-05-data1"
    with pytest.raises(BodymeshError):
        io.outputs_folder("2026-12-09-trial", tmp_path)
    with pytest.raises(BodymeshError):
        io.outputs_folder("2026-12-05-data1", io.REPO_ROOT / "data" / "raw")



def test_a_symlinked_own_folder_is_refused_for_every_write(root, tmp_path):
    # added after the review: the own folder as a symlink into a session folder let a write land there
    target = root / "data" / "processed" / "sessions" / "2026-12-05-data9"
    target.mkdir()
    own = root / "data" / "processed" / "frontier" / "bodymesh"
    own.parent.mkdir(parents=True)
    own.symlink_to(target)
    with pytest.raises(BodymeshError, match="symlink"):
        io.write_json_new(own / "a.json", {"report_only": True}, root)
    with pytest.raises(BodymeshError, match="symlink"):
        io.check_out_path(tmp_path / "elsewhere.json", root)
    with pytest.raises(BodymeshError, match="symlink"):
        io.outputs_folder("2026-12-05-data1", None, root)
    assert list(target.iterdir()) == []


def test_the_own_folder_must_match_in_letter_case(root):
    # added after the review: on a case-sensitive disk Frontier/Bodymesh is another folder under data/processed
    for rel in ("data/processed/Frontier/Bodymesh/d.json", "data/processed/frontier/BODYMESH/e.json"):
        with pytest.raises(BodymeshError, match="letter case"):
            io.write_json_new(root / rel, {"report_only": True}, root)
    assert sorted(p.name for p in (root / "data" / "processed").iterdir()) == ["sessions", "trials"]
    with pytest.raises(BodymeshError):
        io.outputs_folder("2026-12-05-data1", root / "data" / "processed" / "Frontier" / "bodymesh" / "outputs", root)
