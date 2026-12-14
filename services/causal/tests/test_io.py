"""Tests for causal.io: reading tables, refusing trial sessions, and where reports may be written. Owner: aryan."""

from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pytest

from coach.hits import REPO_ROOT

from causal import io as cio
from causal.core import NORMAL, CausalError


def test_from_table_on_the_synthetic_session(synthetic_table):
    hits, rows = cio.from_table(synthetic_table)
    assert hits.label == "MOCK"
    assert len(rows) == hits.n >= cio.MIN_HITS
    assert hits.names[0] == "normal" and hits.kinds[-1] == NORMAL
    assert len(hits.instructed_blocks()) == 8
    assert hits.noise_sd == {}  # the hit table has no per-feature uncertainty column
    assert cio.usable_counts(synthetic_table) == (hits.n, len(synthetic_table.rows))


def test_from_table_refuses_trial_blocks(synthetic_table):
    rows = [dict(r, block="T01") for r in synthetic_table.rows]
    with pytest.raises(CausalError, match="blind trial"):
        cio.from_table(replace(synthetic_table, rows=rows))


def test_load_session_refuses_a_trial_name_without_reading(tmp_path):
    with pytest.raises(CausalError, match="blind trial"):
        cio.load_session("2026-12-09-trial", sessions_dir=tmp_path)
    with pytest.raises(CausalError, match="can't read session"):
        cio.load_session("2026-12-05-data1", sessions_dir=tmp_path)
    with pytest.raises(CausalError):
        cio.load_session("  ")


def test_data_sessions_lists_names_only(tmp_path):
    for name in ("2026-12-05-data1", "2026-12-08-data2", "2026-12-09-trial", "2026-12-03-pilot", "notes"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "hits.parquet").write_bytes(b"")
    (tmp_path / "2026-12-06-data3").mkdir()  # no hit table
    assert cio.data_sessions(tmp_path) == ["2026-12-05-data1", "2026-12-08-data2"]
    assert cio.data_sessions(tmp_path / "missing") == []


def test_plan_file(tmp_path):
    good = tmp_path / "plan.json"
    good.write_text(json.dumps({"B01": "normal", "B02": "slow"}))
    assert cio.read_plan(good) == {"B01": "normal", "B02": "slow"}
    bad = tmp_path / "bad.json"
    bad.write_text("[1, 2]")
    with pytest.raises(CausalError):
        cio.read_plan(bad)
    with pytest.raises(CausalError):
        cio.read_plan(tmp_path / "none.json")


def test_plain_makes_json_values():
    out = cio.plain({"a": np.float64(1.5), "b": np.nan, "c": np.array([1, 2]), "_private": 1, "d": np.bool_(True)})
    assert out == {"a": 1.5, "b": None, "c": [1, 2], "d": True}


def test_write_json_places(tmp_path):
    path = cio.write_json(tmp_path / "x" / "r.json", {"report_only": True, "v": np.float32(2.0)})
    assert json.loads(path.read_text()) == {"report_only": True, "v": 2.0}
    with pytest.raises(CausalError, match="report_only"):
        cio.write_json(tmp_path / "y.json", {"v": 1})
    for bad in (REPO_ROOT / "docs" / "showcase" / "results.json", REPO_ROOT / "data" / "raw" / "x.json",
                REPO_ROOT / "data" / "processed" / "trials" / "x.json"):
        with pytest.raises(CausalError):
            cio.write_json(bad, {"report_only": True})
    assert cio.DEFAULT_OUT == REPO_ROOT / "data" / "processed" / "frontier" / "causal"


def test_write_json_follows_symlinks_and_ignores_case(tmp_path, monkeypatch):
    monkeypatch.setattr(cio, "REPO_ROOT", tmp_path)
    (tmp_path / "data" / "processed").mkdir(parents=True)
    for link, target in (("data/raw", "elsewhere_raw"), ("data/processed/trials", "elsewhere_trials")):
        (tmp_path / target).mkdir()
        (tmp_path / link).symlink_to(tmp_path / target, target_is_directory=True)
    for bad in ("data/raw/x.json", "data/processed/trials/x.json", "elsewhere_raw/x.json", "elsewhere_trials/x.json",
                "data/Raw/x.json", "data/processed/Trials/x.json", "docs/showcase/Results.json"):
        with pytest.raises(CausalError):
            cio.write_json(tmp_path / bad, {"report_only": True})
        assert not (tmp_path / bad).exists(), bad
    assert not list((tmp_path / "elsewhere_raw").iterdir()) and not list((tmp_path / "elsewhere_trials").iterdir())
    ok = tmp_path / "data" / "processed" / "frontier" / "causal" / "ok.json"
    assert cio.write_json(ok, {"report_only": True}) == ok and ok.exists()
