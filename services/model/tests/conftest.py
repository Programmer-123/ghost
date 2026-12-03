"""Shared fixtures: the made-up session written as a real hits.parquet in a temporary sessions folder,
and a stored model trained on it. Everything stays in pytest's temporary folders, and every number is
made up (model/synthetic.py); the real stored model and docs/showcase are never touched."""

from __future__ import annotations

from pathlib import Path

import pytest

from coach.hits import HitTable, load_table
from model import store, synthetic
from model.data import dataset
from model.evaluate import evaluate, lobo

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")

DAY = "2026-12-05-syn"  # named like a claim day, so the gate and the report treat it as real
SHUFFLES = 39  # the smallest count whose best p (1/40) is below the 0.05 bar


def write_session(sessions_dir: Path, name: str, seed: int = 0, null: bool = False) -> Path:
    t = synthetic.session(seed=seed, null=null, name=name)
    folder = sessions_dir / name
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "hits.parquet"
    pq.write_table(pa.Table.from_pylist(t.rows), path)
    return path


@pytest.fixture(scope="session")
def sessions_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    d = tmp_path_factory.mktemp("sessions")
    write_session(d, DAY, seed=0)
    write_session(d, "2026-12-09-trial", seed=3)
    return d


@pytest.fixture(scope="session")
def real_table(sessions_dir: Path) -> HitTable:
    t = load_table(DAY, sessions_dir=sessions_dir)
    assert not t.mock and t.player == "player1"
    return t


@pytest.fixture(scope="session")
def passing_model(real_table: HitTable) -> store.StoredModel:
    """Trained on the real-looking table, labelled MEASURED, and passing decide() on held-out blocks."""
    ds = dataset(real_table)
    ev = evaluate(ds, lobo(ds), shuffles=SHUFFLES, models=("average", "gp"), do_ablation=False)
    m = store.build(ds, ev, real_table.player)
    assert m.label == "MEASURED" and store.decide(m.held_out)[0], store.decide(m.held_out)
    return m
