"""Shared test fixtures: model/synthetic.py's session and the MOCK fixture, each made once. Owner: aryan."""

from __future__ import annotations

import pytest

from coach.hits import HitTable
from model import synthetic
from strike import io as strike_io


@pytest.fixture(scope="session")
def table() -> HitTable:
    """model/synthetic.py's session, seed 0 (MOCK): 190 rows, 184 usable."""
    return synthetic.session()


@pytest.fixture(scope="session")
def fixture_table() -> HitTable:
    """coach/tests/fixtures/mock_hits.json (MOCK)."""
    return strike_io.mock_table()
