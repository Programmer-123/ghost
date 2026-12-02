"""The hit table contract in code must match the one written in SHOWCASE.md."""

from __future__ import annotations

import re
from pathlib import Path

from coach.hit_table import (
    ALLOWED_VALUES,
    FEATURE_COLUMNS,
    GROUPS,
    HIT_TABLE_COLUMNS,
    OUTCOME_COLUMNS,
    unit_of,
)

SHOWCASE = Path(__file__).resolve().parents[3] / "docs" / "showcase" / "SHOWCASE.md"


def _contract_rows() -> dict[str, list[str]]:
    text = SHOWCASE.read_text(encoding="utf-8")
    section = text.split("## Hit table contract", 1)[1].split("\n## ", 1)[0]
    rows: dict[str, list[str]] = {}
    for line in section.splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) != 2 or cells[0] in ("Group", "---") or set(cells[0]) <= {"-"}:
            continue
        rows[cells[0]] = re.findall(r"`([a-z_]+)`", cells[1])
    return rows


def test_showcase_contract_matches_code():
    rows = _contract_rows()
    assert list(rows) == list(GROUPS)
    for group, cols in GROUPS.items():
        # The quality row also lists the flag values auto, hand, failed in backticks.
        listed = [c for c in rows[group] if c not in ("auto", "hand", "failed")]
        assert listed == list(cols), group


def test_columns_are_unique():
    assert len(HIT_TABLE_COLUMNS) == len(set(HIT_TABLE_COLUMNS))


def test_features_and_outcomes_are_contract_columns():
    assert set(FEATURE_COLUMNS) <= set(HIT_TABLE_COLUMNS)
    assert set(OUTCOME_COLUMNS) <= set(HIT_TABLE_COLUMNS)


def test_units_from_names():
    assert unit_of("speed_launch_mps") == "m/s"
    assert unit_of("roll_rate_dps") == "deg/s"
    assert unit_of("sync_unc_ms") == "ms"
    assert unit_of("wall_y_m") == "m"
    assert unit_of("flight_time_s") == "s"
    assert unit_of("hit_id") is None
    assert unit_of("clean") is None
    assert unit_of("fps_real") == "fps"
    assert unit_of("minutes_since_warmup") == "min"
    assert unit_of("contact_z_m") == "m"


def test_the_columns_the_audit_asked_for_are_there():
    # Audit H9: who, how it was filmed and fed, where contact was, and the side-wall flag.
    for col in ("player_id", "fps_real", "event", "feed", "contact_x_m", "contact_z_m", "side_wall_first",
                "cam_spot", "scale_source", "minutes_since_warmup"):
        assert col in HIT_TABLE_COLUMNS, col
    # Audit H4: a Series 4 has no compass, so an absolute heading would act as a block label.
    assert "heading_deg" not in HIT_TABLE_COLUMNS
    assert "heading_change_deg" in FEATURE_COLUMNS


def test_allowed_values_are_for_contract_columns_and_written_in_showcase():
    text = SHOWCASE.read_text(encoding="utf-8").split("## Hit table contract", 1)[1].split("\n## ", 1)[0]
    assert set(ALLOWED_VALUES) <= set(HIT_TABLE_COLUMNS)
    for col, values in ALLOWED_VALUES.items():
        for v in values:
            assert f"`{v}`" in text, (col, v)
