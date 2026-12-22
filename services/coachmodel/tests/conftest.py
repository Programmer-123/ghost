"""Shared small worlds for the tests, built once per test module (no global state is patched). Owner: aryan."""

from __future__ import annotations

import pytest

from coachmodel import data
from coachmodel import params as P

TINY = P.SIZES["tiny"]


@pytest.fixture(scope="module")
def spec_world():
    return data.specialist("wall_drive", TINY, 11, procs=1)


@pytest.fixture(scope="module")
def test_world():
    return data.test_world("wall_drive", TINY, 11, procs=1)
