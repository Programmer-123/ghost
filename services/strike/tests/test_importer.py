"""K7: the column-map importer, through files in tmp_path; and the maps it refuses. Owner: aryan."""

from __future__ import annotations

from pathlib import Path

import pytest

from strike import io as strike_io
from strike.checks import MOCK_COLUMN_MAP, k7, mock_launch_monitor
from strike.kernel.columns import CONVERSIONS, ColumnMapError, column_map, to_events
from strike.kernel.event import StrikeError
from strike.packs import golf_iron


def test_k7_round_trip_on_disk_and_refusal(tmp_path: Path) -> None:
    first, second = k7(tmp_path)
    assert first.status == "PASS", first.line()
    assert second.status == "PASS", second.line()
    assert (tmp_path / "mock_launch_monitor.csv").is_file() and (tmp_path / "mock_launch_monitor_back.csv").is_file()


def test_conversions_are_the_exact_definitions() -> None:
    assert CONVERSIONS[("mph", "m/s")] == 0.44704 and CONVERSIONS[("yd", "m")] == 0.9144
    assert CONVERSIONS[("in", "mm")] == 25.4


def test_a_map_from_yaml(tmp_path: Path) -> None:
    path = tmp_path / "map.yaml"
    path.write_text("label: MOCK\ncolumns:\n  Mock club speed: {field: club_speed_mps, unit: mph}\n", encoding="utf-8")
    cmap = column_map(strike_io.read_column_map(path))
    events = to_events(golf_iron.PACK, ["Mock club speed"], [{"Mock club speed": "100"}], cmap)
    assert events[0].features["club_speed_mps"] == pytest.approx(44.704) and events[0].label == "MOCK"


@pytest.mark.parametrize("change, words", [
    ({"label": "PREDICTED"}, "label"),
    ({"colour": "red"}, "colour"),
    ({"columns": {"A": {"field": "carry_m"}, "B": {"field": "carry_m"}}}, "carry_m"),
    ({"columns": {"Mock carry": {"field": "carry_m", "unit": "furlong"}}}, "furlong"),
    ({"columns": {"Mock carry": {"field": "elbow_deg"}}}, "elbow_deg"),
    ({"columns": {"Mock shot": {"field": "id", "unit": "mph"}}}, "text"),
])
def test_bad_maps_are_refused_by_name(change: dict, words: str) -> None:
    header, rows = mock_launch_monitor(per_block=1)
    with pytest.raises(ColumnMapError, match=words):
        to_events(golf_iron.PACK, header, rows, column_map({**MOCK_COLUMN_MAP, **change}))


def test_a_cell_that_is_not_a_number_names_its_row_and_column() -> None:
    header, rows = mock_launch_monitor(per_block=1)
    rows[1]["Mock carry"] = "far"
    with pytest.raises(ColumnMapError, match=r"row 2, column 'Mock carry'"):
        to_events(golf_iron.PACK, header, rows, column_map(MOCK_COLUMN_MAP))


def test_reports_never_go_into_raw_data_or_the_trials() -> None:
    for where in (strike_io.RAW_DIR / "x.json", strike_io.PROCESSED_DIR / "trials" / "x.json"):
        with pytest.raises(StrikeError):
            strike_io.report_path(where)
