"""Shared test helpers for the cues package: a fake repo under tmp_path. Owner: aryan.

The fixture `fake` points cues.io (REPO_ROOT, DATA, TRIALS, DEFAULT_OUT, PROCESSED_SESSIONS) and coach.hits
(PROCESSED_SESSIONS, RAW_SESSIONS, read_parquet) at a fake repo, so no test touches the real data/ folder.
"""

from __future__ import annotations

from pathlib import Path

import pytest

import coach.hits as hits

from cues import io as cio


def write_parquet(path: Path) -> None:
    """A MOCK hit table (model.synthetic.session, seed 0) written as hits.parquet."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    from model import synthetic

    pq.write_table(pa.Table.from_pylist([dict(r) for r in synthetic.session(seed=0).rows]), path)


@pytest.fixture
def fake(tmp_path, monkeypatch):
    """A fake repo: data/raw/sessions, data/processed/{sessions,trials,frontier/cues}, docs/showcase/results.json.
    read_parquet is wrapped so a test can see every hit table that was opened."""
    root = tmp_path / "repo"
    data = root / "data"
    for d in ("raw/sessions", "processed/sessions", "processed/trials", "processed/frontier/cues"):
        (data / d).mkdir(parents=True)
    (root / "docs" / "showcase").mkdir(parents=True)
    (root / "docs" / "showcase" / "results.json").write_text("{}\n", encoding="utf-8")
    monkeypatch.setattr(cio, "REPO_ROOT", root)
    monkeypatch.setattr(cio, "DATA", data)
    monkeypatch.setattr(cio, "TRIALS", data / "processed" / "trials")
    monkeypatch.setattr(cio, "DEFAULT_OUT", data / "processed" / "frontier" / "cues")
    monkeypatch.setattr(cio, "PROCESSED_SESSIONS", data / "processed" / "sessions")
    monkeypatch.setattr(hits, "PROCESSED_SESSIONS", data / "processed" / "sessions")
    monkeypatch.setattr(hits, "RAW_SESSIONS", data / "raw" / "sessions")
    opened: list[str] = []
    real = hits.read_parquet

    def spy(path):
        opened.append(str(Path(path).resolve()))
        return real(path)

    monkeypatch.setattr(hits, "read_parquet", spy)
    return root, opened
