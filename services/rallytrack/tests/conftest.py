"""Shared fixtures: one MOCK session on the tests' own seeds, made and solved once. Owner: aryan.

Everything here is MOCK. The seeds are core.TEST_BASE, apart from development's and validate's.
"""

from __future__ import annotations

from typing import Any

import pytest

from rallytrack import core
from rallytrack import events as evm
from rallytrack import run
from rallytrack import synth as sy
from rallytrack.sport import TENNIS


@pytest.fixture(scope="package")
def mock_session() -> tuple[Any, Any]:
    return sy.make_sessions(sy.VERDICT, [core.session_seed(core.TEST_BASE, 0, "verdict", 0)], names=["test-0"])[0]


@pytest.fixture(scope="package")
def analysed(mock_session: tuple[Any, Any]) -> dict[str, Any]:
    inputs, _ = mock_session
    return run.analyse(inputs, TENNIS, TENNIS.surface("hard"), settings=(evm.SETTINGS[0], evm.SETTINGS[3]))


@pytest.fixture(scope="package")
def regenerated() -> Any:
    """The same session made again from the same seed, its truth thrown away at once."""
    inputs, _ = sy.make_sessions(sy.VERDICT, [core.session_seed(core.TEST_BASE, 0, "verdict", 0)], names=["test-0"])[0]
    return inputs
