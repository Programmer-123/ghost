"""Tests for cues.io: where reports may be written and what is never read. Owner: aryan.

Every test works on a fake repo under tmp_path (cues.io's REPO_ROOT, DATA, TRIALS, DEFAULT_OUT and
PROCESSED_SESSIONS monkeypatched), never on the real data/ folder.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from cues import io as cio
from cues.core import CuesError
from cues.tests.conftest import write_parquet as _parquet

OK = {"report_only": True, "x": 1}


def _files(folder: Path) -> list[str]:
    return sorted(str(p.relative_to(folder)) for p in folder.rglob("*"))


def test_reports_go_to_a_given_path_and_must_say_report_only(tmp_path):
    out = cio.write_json(tmp_path / "a" / "r.json", OK)
    assert json.loads(out.read_text())["report_only"] is True
    with pytest.raises(CuesError, match="report_only"):
        cio.write_json(tmp_path / "b.json", {"x": 1})


@pytest.mark.parametrize("parts", [("data", "raw", "x.json"), ("data", "Raw", "x.json"),
                                   ("DATA", "RAW", "s", "x.json"),
                                   ("data", "processed", "sessions", "x.json"), ("data", "processed", "trials", "x"),
                                   ("Data", "Processed", "Trials", "x.json"),
                                   ("data", "Processed", "frontier", "other", "x.json"),
                                   ("data", "processed", "frontier", "cues", "..", "..", "trials", "x.json"),
                                   ("docs", "showcase", "results.json"), ("docs", "Showcase", "Results.json")])
def test_never_written_inside_the_fake_repo_data_folders(fake, parts):
    root, _ = fake
    before = _files(root)
    results = (root / "docs" / "showcase" / "results.json").read_bytes()
    with pytest.raises(CuesError):
        cio.write_json(root.joinpath(*parts), OK)
    assert _files(root) == before
    assert (root / "docs" / "showcase" / "results.json").read_bytes() == results


def test_symlinks_are_refused_for_the_file_and_the_folder(fake, tmp_path):
    root, _ = fake
    data = root / "data"
    ext = tmp_path / "ext"
    ext.mkdir()
    os.symlink(data / "raw", ext / "sneaky")  # a folder outside the repo that points into data/raw
    with pytest.raises(CuesError, match="symlink"):
        cio.write_json(ext / "sneaky" / "x.json", OK)
    src = root / "code.py"
    src.write_text("x = 1\n", encoding="utf-8")
    os.symlink(src, ext / "l.json")  # the final file is a symlink to a source file
    with pytest.raises(CuesError, match="symlink"):
        cio.write_json(ext / "l.json", OK)
    os.symlink(data / "raw" / "new.json", ext / "dangling.json")
    with pytest.raises(CuesError, match="symlink"):
        cio.write_json(ext / "dangling.json", OK)
    assert src.read_text(encoding="utf-8") == "x = 1\n"
    assert not (data / "raw" / "new.json").exists()


@pytest.mark.parametrize("target", [("processed", "trials"), ("processed", "sessions"), ("raw",)])
def test_an_own_folder_that_is_a_symlink_is_refused(fake, target):
    root, _ = fake
    data = root / "data"
    own = data / "processed" / "frontier" / "cues"
    own.rmdir()
    os.symlink(data.joinpath(*target), own)
    with pytest.raises(CuesError, match="symlink"):
        cio.write_json(own / "r.json", OK)
    assert not (data.joinpath(*target) / "r.json").exists()


def test_no_existing_file_is_ever_overwritten(fake, tmp_path):
    root, _ = fake
    own = root / "data" / "processed" / "frontier" / "cues"
    first = cio.write_json(own / "v.json", OK)
    assert first.exists()
    with pytest.raises(CuesError, match="never overwrites"):
        cio.write_json(own / "v.json", OK)
    with pytest.raises(CuesError, match="never overwrites"):
        cio.write_json(root / "data" / "processed" / "frontier" / "CUES" / "v.json", OK)
    readme = root / "README.md"
    readme.write_text("keep\n", encoding="utf-8")
    with pytest.raises(CuesError, match="never overwrites"):
        cio.write_json(readme, OK)
    outside = tmp_path / "mine.json"
    outside.write_text("keep\n", encoding="utf-8")
    with pytest.raises(CuesError, match="never overwrites"):
        cio.write_json(outside, OK)
    assert readme.read_text(encoding="utf-8") == "keep\n" and outside.read_text(encoding="utf-8") == "keep\n"
    with pytest.raises(CuesError, match="outside"):
        cio.write_json(root / "data" / "processed" / "sessions" / "v.json", OK)


def test_trials_and_env_files_are_never_read(fake, tmp_path):
    root, _ = fake
    trials = root / "data" / "processed" / "trials"
    link = tmp_path / "t"
    os.symlink(trials, link)
    for p in (link / "cues.jsonl", root / "data" / "Processed" / "TRIALS" / "x.jsonl", tmp_path / ".env.local"):
        with pytest.raises(CuesError, match="never"):
            cio.read_deliveries(p)
    with pytest.raises(CuesError, match="blind trial"):
        cio.default_log("2026-12-09-trial1", tmp_path)
    with pytest.raises(CuesError, match="blind trial"):
        cio.load_session("2026-12-09-trial1", tmp_path)


def test_a_hit_table_symlinked_into_trials_is_refused_before_it_is_opened(fake):
    root, opened = fake
    sessions, trials = root / "data" / "processed" / "sessions", root / "data" / "processed" / "trials"
    _parquet(trials / "secret.parquet")
    folder = sessions / "2026-12-08-data3"
    folder.mkdir()
    os.symlink(trials / "secret.parquet", folder / "hits.parquet")
    for given in (sessions, None):  # a given sessions folder, and the default one
        with pytest.raises(CuesError, match="trials"):
            cio.load_session("2026-12-08-data3", given)
    assert opened == []


def test_a_session_folder_symlinked_into_trials_is_refused_with_the_default_folder(fake, tmp_path):
    root, opened = fake
    sessions, trials = root / "data" / "processed" / "sessions", root / "data" / "processed" / "trials"
    (trials / "x").mkdir()
    _parquet(trials / "x" / "hits.parquet")
    os.symlink(trials / "x", sessions / "2026-12-08-data4")
    with pytest.raises(CuesError, match="trials"):
        cio.load_session("2026-12-08-data4")
    with pytest.raises(CuesError, match="trials"):
        cio.session_folder("2026-12-08-data4")
    elsewhere = tmp_path / "trial-copy" / "2026-12-08-trial2"  # a trial session kept outside data/
    elsewhere.mkdir(parents=True)
    _parquet(elsewhere / "hits.parquet")
    os.symlink(elsewhere, sessions / "2026-12-08-data5")
    with pytest.raises(CuesError, match="blind trial"):
        cio.load_session("2026-12-08-data5")
    assert opened == []


def test_a_good_session_is_read_and_a_broken_session_yaml_is_an_input_error(fake):
    root, opened = fake
    folder = root / "data" / "processed" / "sessions" / "2026-12-08-data1"
    folder.mkdir()
    _parquet(folder / "hits.parquet")
    assert cio.load_session("2026-12-08-data1").rows
    assert len(opened) == 1
    raw = root / "data" / "raw" / "sessions" / "2026-12-08-data1"
    raw.mkdir()
    (raw / "session.yaml").write_text("phone: [unclosed\n  - x: :\n", encoding="utf-8")
    with pytest.raises(CuesError, match="session.yaml"):
        cio.load_session("2026-12-08-data1")


def test_a_missing_log_is_empty_and_a_broken_one_is_an_error_that_counts_its_rows(tmp_path):
    assert cio.read_deliveries(tmp_path / "none.jsonl") == ([], 0)
    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"player": "p"}\n', encoding="utf-8")
    with pytest.raises(CuesError, match="missing"):
        cio.read_deliveries(bad)
    bad.write_text('not json\n{"a": 1}\n', encoding="utf-8")
    with pytest.raises(CuesError, match="0 of 2 cue rows.*not JSON"):
        cio.read_deliveries(bad)
