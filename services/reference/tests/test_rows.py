"""reference.rows: reference rows kept apart, found per session and player, and put into right-hand space."""

from __future__ import annotations

import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from coach.hits import HitTableError
from reference.normalise import normalise
from reference.rows import (MOCK_REFERENCE, exclude_reference, is_reference_row, load_reference, mock_swing_for,
                            reference_sets)
from reference.synth import mock_reference_fixture
from reference.tests.helpers import rows_with

SESSION = "2026-12-05-data1"
SESSION_YAML = """session: 2026-12-05-data1
hand: right
phone: {from_front_wall_m: 9.5, from_forehand_wall_m: 3.2, height_m: 1.3}
hitting_spot: {from_front_wall_m: 5.0, from_forehand_wall_m: 1.0}
hands: {REF-L1: left}
"""


def table_rows():
    mine = rows_with(6, player="player1", block="Normal-1")
    righty = rows_with(4, seed=1, player="ref1", block="REF-1")
    lefty = rows_with(5, seed=2, player="ref2", block="REF-L1", launch_dir_deg=-2.5)
    for k, r in enumerate(righty + lefty):
        r["hit_no"] = 100 + k
    return mine + righty + lefty


def write_session(tmp_path, rows, session=SESSION, yaml_text=SESSION_YAML):
    processed, raw = tmp_path / "processed", tmp_path / "raw"
    (processed / session).mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist(rows), processed / session / "hits.parquet")
    if yaml_text is not None:
        (raw / session).mkdir(parents=True)
        (raw / session / "session.yaml").write_text(yaml_text, encoding="utf-8")
    return processed, raw


def test_exclude_reference_keeps_the_same_kind_of_table():
    rows = table_rows()
    kept = exclude_reference(rows)
    assert isinstance(kept, list) and len(kept) == 6 and not any(is_reference_row(r) for r in kept)
    table = exclude_reference(pa.Table.from_pylist(rows))
    assert isinstance(table, pa.Table) and table.num_rows == 6
    assert set(table.column("player_id").to_pylist()) == {"player1"}
    lower = [dict(r, block="ref-2") for r in rows[:2]] + rows[2:3]
    assert exclude_reference(lower) == rows[2:3]  # REF in any case
    with pytest.raises(ValueError, match="no block column"):
        exclude_reference(pa.table({"hit_id": ["a"]}))


def test_exclude_reference_on_a_pandas_frame():
    pd = pytest.importorskip("pandas")
    frame = pd.DataFrame(table_rows())
    kept = exclude_reference(frame)
    assert isinstance(kept, pd.DataFrame) and len(kept) == 6 and set(kept["player_id"]) == {"player1"}
    with pytest.raises(ValueError, match="no block column"):
        exclude_reference(pd.DataFrame({"hit_id": ["a"]}))


def test_with_no_session_the_mock_reference_set_stands_in(tmp_path):
    sets = reference_sets(sessions_dir=tmp_path / "none")
    assert sets == [{"session": "mock-2026-12-05", "player_id": "ref1", "label": "MOCK", "date": "2026-12-05",
                     "blocks": ["REF-1", "REF-2"], "hands": {"REF-1": "right", "REF-2": "right"}, "hits": 20,
                     "clean_hits": 18}]


def test_reference_sets_are_listed_per_session_and_player(tmp_path):
    processed, raw = write_session(tmp_path, table_rows())
    sets = reference_sets(sessions_dir=processed, raw_dir=raw)
    assert [(s["player_id"], s["hits"], s["hands"], s["label"], s["date"]) for s in sets] == [
        ("ref1", 4, {"REF-1": "right"}, "MEASURED", "2026-12-05"),
        ("ref2", 5, {"REF-L1": "left"}, "MEASURED", "2026-12-05"),
    ]
    assert reference_sets(SESSION, processed, raw) == sets
    with pytest.raises(HitTableError, match="no hits.parquet"):
        reference_sets("2026-12-06-data1", processed, raw)


def test_a_left_handed_block_is_put_into_right_hand_space(tmp_path):
    processed, raw = write_session(tmp_path, table_rows())
    ref = load_reference(SESSION, "ref2", processed, raw)
    assert ref.label == "MEASURED" and ref.player == "ref2" and ref.hands == {"REF-L1": "left"}
    assert all(r["mirrored"] and r["launch_dir_deg"] == 2.5 for r in ref.rows)
    assert all(r["launch_dir_deg"] == -2.5 and "mirrored" not in r for r in ref.raw_rows)
    assert set(ref.hands_by_hit().values()) == {"left"}
    assert [r["hit_no"] for r in ref.rows] == sorted(r["hit_no"] for r in ref.rows)
    righty = load_reference(SESSION, "ref1", processed, raw)
    assert righty.rows == righty.raw_rows and set(righty.hands_by_hit().values()) == {"right"}


def test_load_reference_refuses_what_it_cannot_pick(tmp_path):
    processed, raw = write_session(tmp_path, table_rows())
    with pytest.raises(HitTableError, match="two or more reference players"):
        load_reference(SESSION, None, processed, raw)
    with pytest.raises(HitTableError, match="no reference hits for player 'ref9'"):
        load_reference(SESSION, "ref9", processed, raw)
    with pytest.raises(HitTableError, match="no hits.parquet"):
        load_reference("2026-12-06-data1", None, processed, raw)
    only_mine, raw2 = write_session(tmp_path / "b", rows_with(6, player="player1", block="Normal-1"))
    with pytest.raises(HitTableError, match="no reference hits"):
        load_reference(SESSION, None, only_mine, raw2)


def test_the_newest_session_is_the_default(tmp_path, monkeypatch):
    monkeypatch.delenv("GHOST_SESSION", raising=False)
    processed, raw = write_session(tmp_path, [r for r in table_rows() if r["player_id"] != "ref2"])
    assert load_reference(sessions_dir=processed, raw_dir=raw).session == SESSION
    monkeypatch.setenv("GHOST_SESSION", "2026-12-06-data1")
    with pytest.raises(HitTableError, match="2026-12-06-data1"):
        load_reference(sessions_dir=processed, raw_dir=raw)


def test_without_a_session_yaml_every_block_is_right_handed(tmp_path):
    processed, raw = write_session(tmp_path, table_rows(), yaml_text=None)
    assert load_reference(SESSION, "ref2", processed, raw).hands == {"REF-L1": "right"}


def test_the_mock_fixture_is_the_one_synth_makes():
    on_file = json.loads(MOCK_REFERENCE.read_text(encoding="utf-8"))
    assert on_file == json.loads(json.dumps(mock_reference_fixture()))


def test_made_up_skeletons_are_for_the_mock_set_only(tmp_path, monkeypatch):
    monkeypatch.delenv("GHOST_SESSION", raising=False)
    mock = load_reference(sessions_dir=tmp_path / "none")
    assert mock.mock and mock.label == "MOCK" and len(mock.rows) == 20
    skeletons = mock.mock_skeletons()
    assert set(skeletons) == {r["hit_id"] for r in mock.rows}
    row = mock.rows[0]
    norm = normalise(skeletons[row["hit_id"]], t_contact_s=row["t_contact_s"])
    assert norm.contact_from.startswith("sound") and skeletons[row["hit_id"]]["metadata"]["label"] == "MOCK"
    processed, raw = write_session(tmp_path, table_rows())
    with pytest.raises(HitTableError, match="MOCK reference set only"):
        load_reference(SESSION, "ref1", processed, raw).mock_skeletons()
    assert mock_swing_for({"hit_id": "x", "elbow_deg": None, "t_contact_s": None}, 0)["contactFrame"] > 0
