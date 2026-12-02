"""Reading the hit table: the real hits.parquet when there is one, else the MOCK fixture."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from coach.hit_table import HIT_TABLE_COLUMNS
from coach.hits import (MOCK_FIXTURE, HitTableError, is_reference_block, load_mock, load_table, newest_session,
                        percentile)

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")


def mock_rows() -> list[dict]:
    return json.loads(MOCK_FIXTURE.read_text(encoding="utf-8"))["rows"]


def write_parquet(folder: Path, rows: list[dict]) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "hits.parquet"
    pq.write_table(pa.Table.from_pylist(rows), path)
    return path


def test_without_a_real_table_the_mock_fixture_is_used(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GHOST_SESSION", raising=False)
    table = load_table(sessions_dir=tmp_path / "none")
    assert table.mock and table.data_label == "MOCK" and table.geometry_label == "MOCK"
    assert len(table.rows) == 24
    assert all(tuple(r) == HIT_TABLE_COLUMNS for r in table.rows)


def test_a_real_parquet_is_read_with_no_code_change(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GHOST_SESSION", raising=False)
    rows = mock_rows()
    for r in rows:
        r["session"] = "2026-12-05-data1"
    rows[3]["miss_m"] = float("nan")  # parquet NaN becomes None
    write_parquet(tmp_path / "2026-12-03-pilot", rows[:5])
    write_parquet(tmp_path / "2026-12-05-data1", list(reversed(rows)))  # out of order on disk
    (tmp_path / "2026-12-06-empty").mkdir()  # a folder without hits.parquet is skipped

    assert newest_session(tmp_path) == "2026-12-05-data1"
    table = load_table(sessions_dir=tmp_path)
    assert not table.mock and table.data_label == "MEASURED"
    assert table.session == "2026-12-05-data1"
    assert table.geometry_label == "ASSUMED"  # no session.yaml in data/raw for this test session
    assert [r["hit_no"] for r in table.rows] == sorted(r["hit_no"] for r in rows)  # put back in hit order
    assert table.row(rows[3]["hit_id"])["miss_m"] is None
    assert isinstance(table.rows[0]["speed_launch_mps"], float)


def test_ghost_session_picks_a_session(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    write_parquet(tmp_path / "2026-12-03-pilot", mock_rows()[:5])
    write_parquet(tmp_path / "2026-12-05-data1", mock_rows())
    monkeypatch.setenv("GHOST_SESSION", "2026-12-03-pilot")
    assert len(load_table(sessions_dir=tmp_path).rows) == 5
    monkeypatch.setenv("GHOST_SESSION", "2026-12-09-missing")
    with pytest.raises(HitTableError, match="no hits.parquet"):
        load_table(sessions_dir=tmp_path)


def test_a_table_missing_contract_columns_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GHOST_SESSION", raising=False)
    rows = [{k: v for k, v in r.items() if k != "miss_m"} for r in mock_rows()]
    write_parquet(tmp_path / "2026-12-05-data1", rows)
    with pytest.raises(HitTableError, match="miss_m"):
        load_table(sessions_dir=tmp_path)


def test_only_the_session_players_rows_are_read(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # A reference player's swings in the same table must never enter player1's range or folds.
    monkeypatch.delenv("GHOST_SESSION", raising=False)
    rows = mock_rows()
    ref = [dict(r, player_id="ref1", hit_id=f"ref-{i}", hit_no=100 + i, shoulder_turn_deg=90.0)
           for i, r in enumerate(rows[:3])]
    write_parquet(tmp_path / "2026-12-05-data1", rows + ref)
    table = load_table(sessions_dir=tmp_path)
    assert table.player == "player1" and len(table.rows) == 24
    assert {r["player_id"] for r in table.rows} == {"player1"}
    assert table.own_range("shoulder_turn_deg")[1] < 90.0
    other = load_table(sessions_dir=tmp_path, player="ref1")
    assert other.player == "ref1" and [r["hit_id"] for r in other.rows] == ["ref-0", "ref-1", "ref-2"]


def test_reference_blocks_are_never_player1s_rows(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Saturday's reference players hit in blocks named REF-1 and REF-L1. Even rows there labelled
    # player1 by mistake must stay out of player1's range, folds, model and notebook.
    monkeypatch.delenv("GHOST_SESSION", raising=False)
    rows = mock_rows()
    wrong = [dict(r, block=block, hit_id=f"wrong-{i}", hit_no=200 + i, shoulder_turn_deg=95.0)
             for i, (r, block) in enumerate(zip(rows[:3], ("REF-1", "ref-l1", " REF-L2")))]
    ref = [dict(r, player_id="player2", block="REF-1", hit_id=f"ref-{i}", hit_no=100 + i)
           for i, r in enumerate(rows[:2])]
    write_parquet(tmp_path / "2026-12-05-data1", rows + wrong + ref)
    table = load_table(sessions_dir=tmp_path)
    assert table.player == "player1" and len(table.rows) == 24
    assert not any(is_reference_block(r["block"]) for r in table.rows)
    assert table.own_range("shoulder_turn_deg")[1] < 95.0
    other = load_table(sessions_dir=tmp_path, player="player2")  # the reference player's own rows keep REF blocks
    assert [r["hit_id"] for r in other.rows] == ["ref-0", "ref-1"]
    assert load_mock().rows == [r for r in load_mock().rows if not is_reference_block(r["block"])]


def test_a_table_where_player1_is_only_in_reference_blocks_is_refused(tmp_path: Path,
                                                                     monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GHOST_SESSION", raising=False)
    write_parquet(tmp_path / "2026-12-05-data1", [dict(r, block="REF-1") for r in mock_rows()])
    with pytest.raises(HitTableError, match="only in REF blocks"):
        load_table(sessions_dir=tmp_path)
    assert [is_reference_block(b) for b in ("REF-1", "ref-l2", " Ref", "B01", "normal", "PREF", None, 3)] == [
        True, True, True, False, False, False, False, False]


def test_a_table_with_none_of_the_players_rows_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GHOST_SESSION", raising=False)
    write_parquet(tmp_path / "2026-12-05-data1", [dict(r, player_id="ref1") for r in mock_rows()])
    with pytest.raises(HitTableError, match="no hits for player 'player1'"):
        load_table(sessions_dir=tmp_path)


def test_values_the_contract_does_not_allow_are_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GHOST_SESSION", raising=False)
    rows = mock_rows()
    rows[2]["feed"] = "bounce"
    write_parquet(tmp_path / "2026-12-05-data1", rows)
    with pytest.raises(HitTableError, match="feed='bounce'"):
        load_table(sessions_dir=tmp_path)
    rows[2]["feed"] = None  # not measured is always allowed
    write_parquet(tmp_path / "2026-12-05-data1", rows)
    assert len(load_table(sessions_dir=tmp_path).rows) == 24


def test_unknown_hit_ids_name_the_last_hits() -> None:
    table = load_mock()
    with pytest.raises(HitTableError, match="mock-2026-12-05-024"):
        table.row("h99")


def test_own_range_is_the_10th_to_90th_percentile_of_clean_hits() -> None:
    table = load_mock()
    vals = sorted(r["shoulder_turn_deg"] for r in table.rows if r["clean"])
    lo, hi = table.own_range("shoulder_turn_deg")
    assert lo == pytest.approx(percentile(vals, 10)) and hi == pytest.approx(percentile(vals, 90))
    assert table.own_range("not_a_column") is None


def test_percentile_matches_linear_interpolation() -> None:
    assert percentile([1.0, 2.0, 3.0, 4.0], 50) == 2.5
    assert percentile([5.0], 90) == 5.0
    assert math.isclose(percentile([0.0, 10.0], 10), 1.0)
