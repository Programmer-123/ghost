"""The write guard and the read guard, on folders in tmp_path only. Owner: aryan."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from wristlive import io as lio


def _root(tmp_path: Path) -> Path:
    for sub in ("data/raw/sessions", "data/processed/sessions/2026-12-05-data1", "data/processed/trials",
                "docs/showcase"):
        (tmp_path / sub).mkdir(parents=True)
    return tmp_path


@pytest.mark.parametrize("rel", ["data/raw/x.json", "DATA/Raw/x.json", "data/processed/sessions/x.json",
                                 "data/processed/trials/x.json", "data/processed/x.json", "docs/showcase/results.json",
                                 "data/processed/frontier/wristlive/../causal/x.json",
                                 "data/processed/Frontier/../sessions/x.json"])
def test_write_guard_refuses_forbidden_places(tmp_path: Path, rel: str):
    root = _root(tmp_path)
    with pytest.raises(lio.WriteError):
        lio.check_new(root / rel, root)


def test_write_guard_allows_its_own_folder_letter_for_letter_and_outside_data(tmp_path: Path):
    root = _root(tmp_path)
    assert lio.check_new(root / "data/processed/frontier/wristlive/a.json", root)
    assert lio.check_new(root / "elsewhere/a.json", root)
    with pytest.raises(lio.WriteError):  # changed after the review: the allow-list is matched case-sensitively
        lio.check_new(root / "data/processed/FRONTIER/WristLive/a.json", root)
    assert not (root / "data/processed/FRONTIER").exists()


def test_write_guard_refuses_an_own_folder_or_sub_folder_that_is_a_link(tmp_path: Path):
    root = _root(tmp_path)
    (root / "services/coach").mkdir(parents=True)
    (root / "data/processed/frontier").mkdir()
    own = root / "data/processed/frontier/wristlive"
    os.symlink(root / "services/coach", own)
    with pytest.raises(lio.WriteError, match="own folder"):
        lio.write_new(own / "x.json", {"report_only": True}, root)
    os.unlink(own)
    own.mkdir()
    os.symlink(root / "services/coach", own / "sub")
    with pytest.raises(lio.WriteError, match="link"):
        lio.write_new(own / "sub" / "y.json", {"report_only": True}, root)
    assert list((root / "services/coach").iterdir()) == []


def test_never_overwrites_and_refuses_a_symlink_in_place(tmp_path: Path):
    root = _root(tmp_path)
    target = root / "data/processed/frontier/wristlive/r.json"
    lio.write_new(target, {"report_only": True, "x": 1}, root)
    with pytest.raises(lio.WriteError, match="already exists"):
        lio.write_new(target, {"report_only": True}, root)
    link = root / "data/processed/frontier/wristlive/link.json"
    os.symlink(root / "data/raw/sessions/new.json", link)
    with pytest.raises(lio.WriteError):
        lio.check_new(link, root)
    with pytest.raises(lio.WriteError, match="report_only"):
        lio.write_new(root / "elsewhere/b.json", {"x": 1}, root)


def test_a_symlinked_own_folder_cannot_lead_into_data_processed(tmp_path: Path):
    root = _root(tmp_path)
    (root / "data/processed/frontier").mkdir()
    os.symlink(root / "data/processed/sessions/2026-12-05-data1", root / "data/processed/frontier/wristlive")
    with pytest.raises(lio.WriteError, match="own folder"):
        lio.check_new(root / "data/processed/frontier/wristlive/x.json", root)


@pytest.mark.parametrize("name", ["2026-12-09-trial", "2026-12-09-Trial3", "../2026-12-05-data1", "", "x/y",
                                  "2026-12-05-sat"])
def test_read_guard_refuses_names_without_the_data_role(name: str):
    with pytest.raises(lio.InputError):
        lio.check_name(name)


def test_read_guard_refuses_a_session_or_file_that_resolves_into_trials(tmp_path: Path):
    root = _root(tmp_path)
    base = root / "data/processed/sessions"
    secret = root / "data/processed/trials/2026-12-09-trial"
    secret.mkdir()
    (secret / "hits.parquet").write_text("secret")
    os.symlink(secret, base / "2026-12-05-data2")
    with pytest.raises(lio.InputError, match="trial"):
        lio.session_folder("2026-12-05-data2", base)
    os.symlink(root / "data/processed/trials", base / "2026-12-05-data3")
    with pytest.raises(lio.InputError):
        lio.session_folder("2026-12-05-data3", base)
    real = base / "2026-12-05-data1"
    os.symlink(secret / "hits.parquet", real / "hits.parquet")
    folder = lio.session_folder("2026-12-05-data1", base)
    with pytest.raises(lio.InputError, match="trial"):
        lio.inside_file(real / "hits.parquet", folder, "hits.parquet")
    other = root / "elsewhere"
    other.mkdir()
    os.symlink(other, base / "2026-12-05-data4")
    with pytest.raises(lio.InputError, match="not directly"):
        lio.session_folder("2026-12-05-data4", base)
    assert lio.data_sessions(base) == []  # data2 and data3 lead into trials, data4 elsewhere, data1's file too


def test_watch_export_walk_refuses_links_and_trials(tmp_path: Path):
    root = _root(tmp_path)
    export = root / "data/raw/sessions/2026-12-05-data1/watch/export1"
    export.mkdir(parents=True)
    (export / "Gyroscope.csv").write_text("t,x,y,z\n")
    lio.check_export(export, "watch export")  # plain files: fine
    secret = root / "data/processed/trials/2026-12-09-trial1"
    secret.mkdir()
    (secret / "WristMotion.csv").write_text("secret")
    os.symlink(secret / "WristMotion.csv", export / "WristMotion.csv")
    with pytest.raises(lio.InputError, match="link"):
        lio.check_export(export, "watch export")
    os.unlink(export / "WristMotion.csv")
    os.symlink(secret, export / "more")
    with pytest.raises(lio.InputError, match="link"):
        lio.check_export(export, "watch export")


def test_a_session_folder_linked_to_another_data_session_is_refused(tmp_path: Path):
    root = _root(tmp_path)
    base = root / "data/processed/sessions"
    os.symlink(base / "2026-12-05-data1", base / "2026-12-05-data2")
    with pytest.raises(lio.InputError, match="link"):
        lio.session_folder("2026-12-05-data2", base)
    assert lio.session_folder("2026-12-05-data1", base) == (base / "2026-12-05-data1").resolve()
