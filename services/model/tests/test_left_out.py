"""The model's rows when a session left the hand speed out on purpose (coach/hit_table.py LEFT_OUT: a 4K60
session). The rule: a feature any row's session left out is left out for all of them, nothing is filled in, no
60 fps row is dropped for lacking it, and 120 and 240 fps tables are exactly what they were. Every number is made
up (model/synthetic.py, MOCK); the stored model lives in temporary folders only."""

from __future__ import annotations

import copy
import dataclasses
from pathlib import Path

import numpy as np
import pytest

from coach.hit_table import FEATURE_COLUMNS, LEFT_OUT
from coach.hits import HitTable, load_table
from model import agent, data, store, synthetic
from model.data import FEATURES, ModelDataError, dataset, select_rows, usable_features
from model.evaluate import combine
from model.tests.conftest import DAY, HELD_OUT_DAY, pa, pq

WHY = LEFT_OUT["hand_speed_mps"]
EIGHT = tuple(c for c in FEATURES if c != "hand_speed_mps")


def at_60(table: HitTable, name: str | None = None) -> HitTable:
    """The same hits as a 4K60 session would have them: no hand speed, its reason in the flags, everything else the
    same (clean included: the clean rule doesn't ask for a hand speed left out on purpose)."""
    rows = copy.deepcopy(table.rows)
    for r in rows:
        r["hand_speed_mps"] = None
        r["fps_real"] = 59.94
        r["flags"] = "; ".join(f for f in (r.get("flags"), WHY) if f)
        if name:
            r["session"], r["hit_id"] = name, r["hit_id"].replace(table.session, name)
    return dataclasses.replace(table, session=name or table.session, rows=rows)


def _without_rule(monkeypatch) -> None:
    """model.data as main 990379d had it: no feature is ever taken off the list."""
    monkeypatch.setattr(data, "usable_features", lambda rows, features=FEATURES, require_clean=True:
                        (tuple(features), {}))


def _same_dataset(a: data.Dataset, b: data.Dataset) -> None:
    assert a.features == b.features and a.outcomes == b.outcomes and a.rows == b.rows
    assert np.array_equal(a.X, b.X) and np.array_equal(a.Y, b.Y) and np.array_equal(a.groups, b.groups)
    assert a.counts == b.counts and a.sessions == b.sessions and a.label == b.label


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_a_240_fps_table_is_exactly_what_it_was(seed, monkeypatch) -> None:
    t = synthetic.session(seed=seed)
    other = synthetic.session(seed=seed + 10, name="mock-synthetic-2026-12-06")
    assert usable_features(t.rows) == (FEATURES, {})
    for clean in (True, False):
        assert select_rows(t.rows, require_clean=clean) == select_rows(t.rows, require_clean=clean, leave_out=False)
    new, new_both = dataset(t), dataset([t, other])
    new_combined = combine(dataset(t), dataset(other))
    with monkeypatch.context() as m:
        _without_rule(m)
        was, was_both = dataset(t), dataset([t, other])
        was_combined = combine(dataset(t), dataset(other))
    _same_dataset(new, was)
    _same_dataset(new_both, was_both)
    _same_dataset(new_combined[0], was_combined[0])
    assert "left_out" not in new.counts and "left_out" not in new_combined[0].counts and new.features == FEATURES


def test_a_60_fps_table_is_used_without_hand_speed_and_no_row_is_dropped() -> None:
    t = synthetic.session(seed=0)
    t60 = at_60(t)
    ds, ds60 = dataset(t), dataset(t60)
    assert ds60.features == EIGHT and ds60.counts["left_out"] == {"hand_speed_mps": WHY}
    assert ds60.n == ds.n and [r["hit_id"] for r in ds60.rows] == [r["hit_id"] for r in ds.rows]
    assert np.array_equal(ds60.X, ds.with_features(EIGHT).X) and np.array_equal(ds60.Y, ds.Y)
    kept, counts = select_rows(t60.rows)
    assert len(kept) == ds.n and counts["features"] == list(EIGHT) and counts["left_out"] == {"hand_speed_mps": WHY}
    assert "hand_speed_mps" not in str(counts["dropped"])
    # A caller that needs every named column (discovery, cues) gets the old rule: no 60 fps row has them all.
    strict, strict_counts = select_rows(t60.rows, leave_out=False)
    assert strict == [] and "left_out" not in strict_counts


def test_240_and_60_fps_tables_together_share_the_eight_features_both_have() -> None:
    t = synthetic.session(seed=0)
    t60 = at_60(synthetic.session(seed=1, name="mock-synthetic-2026-12-20"))
    both = dataset([t, t60])
    assert both.features == EIGHT and both.counts["left_out"] == {"hand_speed_mps": WHY}
    alone, alone60 = dataset(t), dataset(t60)
    assert both.n == alone.n + alone60.n  # every 60 fps row is there
    # The 240 fps rows' hand speed is not used either: the same eight columns, nothing filled in.
    assert np.array_equal(both.X, np.vstack([alone.with_features(EIGHT).X, alone60.X]))
    assert np.isfinite(both.X).all()
    # The same on the rows of both tables at once.
    feats, left = usable_features(t.rows + t60.rows)
    assert feats == EIGHT and left == {"hand_speed_mps": WHY}


def test_combine_takes_the_features_both_sides_have_only_for_a_left_out_one() -> None:
    t = dataset(synthetic.session(seed=0))
    t60 = dataset(at_60(synthetic.session(seed=1, name="mock-synthetic-2026-12-20")))
    for a, b in ((t, t60), (t60, t)):
        both, split = combine(a, b)
        assert both.features == EIGHT and both.counts["left_out"] == {"hand_speed_mps": WHY}
        assert both.n == a.n + b.n and len(split.folds) == 1
    with pytest.raises(ModelDataError, match="same features"):  # any other difference is still refused
        combine(t.with_features(EIGHT), t.with_features(tuple(c for c in FEATURES if c != "elbow_deg")))


def test_unclean_rows_never_decide_the_feature_list_on_a_clean_run() -> None:
    t = synthetic.session(seed=0)
    rows = copy.deepcopy(t.rows)
    odd = next(r for r in rows if not r["clean"])
    odd.update(hand_speed_mps=None, flags=f"{odd['flags']}; {WHY}")
    assert usable_features(rows) == (FEATURES, {})  # an unclean row isn't one the model is given
    assert usable_features(rows, require_clean=False) == (EIGHT, {"hand_speed_mps": WHY})


# ---- the stored learned model ---------------------------------------------------------------------------

def test_a_stored_model_that_reads_hand_speed_is_not_used_on_a_60_fps_table(passing_model, sessions_dir: Path,
                                                                              tmp_path: Path) -> None:
    assert "hand_speed_mps" in passing_model.features
    store.save(passing_model, tmp_path / "models")
    day = load_table(DAY, sessions_dir=sessions_dir)
    assert agent.stored_model(day, models_dir=tmp_path / "models") is not None  # 240 fps: as before
    assert agent.model_left_out(day, models_dir=tmp_path / "models") == {}
    # A 4K60 session beside the sessions the model trained on.
    here = tmp_path / "sessions"
    for s in (DAY, HELD_OUT_DAY):
        (here / s).mkdir(parents=True)
        (here / s / "hits.parquet").write_bytes((sessions_dir / s / "hits.parquet").read_bytes())
    name = "2026-12-20-syn60"
    (here / name).mkdir()
    rows60 = at_60(day, name).rows
    pq.write_table(pa.Table.from_pylist(rows60), here / name / "hits.parquet")
    t60 = load_table(name, sessions_dir=here)
    assert not t60.mock and t60.player == passing_model.player
    assert agent.stored_model(t60, models_dir=tmp_path / "models") is None
    assert agent.learned_finder(t60, models_dir=tmp_path / "models") is None
    assert agent.fix_finder_basis(t60, models_dir=tmp_path / "models") == "RULES, not learned"
    assert agent.model_left_out(t60, models_dir=tmp_path / "models") == {"hand_speed_mps": WHY}
    # The same table read with every hand speed there would still have used it: the left-out feature is why.
    t240 = load_table(DAY, sessions_dir=here)
    assert agent.stored_model(t240, models_dir=tmp_path / "models") is not None


def test_feature_columns_are_still_the_nine() -> None:
    assert FEATURES == FEATURE_COLUMNS and len(FEATURES) == 9 and "hand_speed_mps" in FEATURES
