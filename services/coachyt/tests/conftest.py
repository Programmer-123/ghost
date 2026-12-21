"""One MOCK dataset, shared by the tests. Owner: aryan."""

from __future__ import annotations

import pytest

from coachyt import fixture


@pytest.fixture(scope="session")
def mock_root(tmp_path_factory):
    return fixture.build(tmp_path_factory.mktemp("yt"), channels=16, videos=2, clips=3)
