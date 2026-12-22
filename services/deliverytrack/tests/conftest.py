"""Shared fixtures: one MOCK session on the tests' own seeds, made and solved once. Owner: aryan.

Everything here is MOCK. The seeds are core.TEST_BASE, apart from development's and validate's.
"""

from __future__ import annotations

from typing import Any

import pytest

from deliverytrack import core
from deliverytrack import events as evm
from deliverytrack import run
from deliverytrack import synth as sy


def _seed() -> Any:
    return core.session_seed(core.TEST_BASE, 0, "verdict", 0)


@pytest.fixture(scope="package")
def mock_session() -> tuple[Any, Any]:
    return sy.make_sessions(sy.VERDICT, [_seed()], names=["test-0"])[0]


@pytest.fixture(scope="package")
def analysed(mock_session: tuple[Any, Any]) -> dict[str, Any]:
    inputs, _ = mock_session
    return run.analyse(inputs, settings=(evm.SETTINGS[0], evm.SETTINGS[3]))


@pytest.fixture(scope="package")
def regenerated() -> Any:
    """The same session made again from the same seed, its truth thrown away at once."""
    inputs, _ = sy.make_sessions(sy.VERDICT, [_seed()], names=["test-0"])[0]
    return inputs
