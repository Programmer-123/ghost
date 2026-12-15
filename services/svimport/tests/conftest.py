"""Shared MOCK fixtures: svimport's made-up export, written and read once per run. Owner: aryan."""

from __future__ import annotations

from pathlib import Path

import pytest

from svimport import columns, mock, table


@pytest.fixture(scope="session")
def mock_export(tmp_path_factory) -> Path:
    return mock.write(tmp_path_factory.mktemp("svmock"))


@pytest.fixture(scope="session")
def imported(mock_export) -> table.Imported:
    return table.read_export(mock_export, "P00", columns.load())


def write_csv_export(path: Path, header: list[str], rows: list[list[object]]) -> Path:
    """A Shots-sheet CSV, as a user's own export would be."""
    import csv

    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)
    return path
