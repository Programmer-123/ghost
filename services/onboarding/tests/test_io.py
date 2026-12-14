"""Reports go only where they may, as plain JSON. Owner: aryan."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from coach.hits import REPO_ROOT
from onboarding import io
from onboarding.io import OnboardingIOError, write_json


def test_reports_never_go_to_forbidden_folders(tmp_path):
    for bad in (REPO_ROOT / "data" / "raw" / "x.json", REPO_ROOT / "docs" / "showcase" / "results.json",
                REPO_ROOT / "data" / "processed" / "trials" / "x.json"):
        with pytest.raises(OnboardingIOError):
            write_json(bad, {"report_only": True})
    p = write_json(tmp_path / "r.json", {"a": math.inf, "b": np.float64(1.5), "c": {1, 2}, "report_only": True})
    assert json.loads(p.read_text()) == {"a": "never", "b": 1.5, "c": [1, 2], "report_only": True}


@pytest.fixture
def standin(tmp_path, monkeypatch):
    """The guard's folders pointed at a stand-in repo under tmp_path, so nothing under the real data/ is touched."""
    root = tmp_path / "standin"
    for parts in (("data", "raw"), ("data", "processed", "trials"), ("data", "processed", "frontier"),
                  ("docs", "showcase")):
        root.joinpath(*parts).mkdir(parents=True)
    monkeypatch.setattr(io, "REPO_ROOT", root)
    monkeypatch.setattr(io, "FORBIDDEN", (root / "data" / "raw", root / "data" / "processed" / "trials",
                                          root / "docs" / "showcase"))
    monkeypatch.setattr(io, "PROCESSED", root / "data" / "processed")
    return root


def _files(root):
    return sorted(str(p.relative_to(root)) for p in root.rglob("*"))


def test_the_guard_folds_case_as_a_case_insensitive_disk_would(standin):
    before = _files(standin)
    for bad in (standin / "data" / "Raw" / "x.json", standin / "DATA" / "raw" / "x.json",
                standin / "data" / "processed" / "Trials" / "x.json", standin / "docs" / "Showcase" / "results.json",
                standin / "data" / "processed" / ".." / "RAW" / "y.json"):
        with pytest.raises(OnboardingIOError, match="never go under"):
            write_json(bad, {"report_only": True})
    assert _files(standin) == before  # refused before any folder or file was made


def test_the_guard_follows_symlinks_into_forbidden_folders(standin):
    (standin / "sneaky").symlink_to(standin / "data" / "raw")
    (standin / "folded").symlink_to(standin / "docs" / "SHOWCASE")  # a link whose target differs only in case
    for bad in (standin / "sneaky" / "x.json", standin / "folded" / "results.json"):
        with pytest.raises(OnboardingIOError, match="never go under"):
            write_json(bad, {"report_only": True})
    assert not any((standin / "data" / "raw").iterdir())


def test_an_existing_report_under_data_processed_is_never_overwritten(standin):
    old = standin / "data" / "processed" / "frontier" / "old.json"
    old.write_text("{}")
    for same in (old, standin / "data" / "Processed" / "frontier" / "old.json",
                 standin / "data" / "processed" / "FRONTIER" / "OLD.json"):
        with pytest.raises(OnboardingIOError, match="never overwritten"):
            write_json(same, {"report_only": True})
    assert old.read_text() == "{}"
    new = write_json(standin / "data" / "processed" / "frontier" / "onboarding" / "new.json", {"report_only": True})
    assert json.loads(new.read_text()) == {"report_only": True}
    assert io.is_under(standin / "data" / "Processed" / "x", standin / "data" / "processed")
    assert not io.is_under(standin / "data" / "processed-old" / "x", standin / "data" / "processed")
