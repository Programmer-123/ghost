"""Shared fixtures for the fusion tests: a few simulated swings, fused once for every test file. Owner: aryan.

Every swing here comes from fusion/synth.py, so every number these tests make is MOCK.
"""

from __future__ import annotations

import pytest

from fusion import checks

SEEDS = 15  # the brief asks for at least 15 simulated swings in the tests
EXTRA_SEEDS = 5  # the dearer variants (outliers, Markov noise, 3D points) run on the first few seeds only


@pytest.fixture(scope="session")
def runs() -> list[dict[str, checks.Score]]:
    """15 simulated swings, each fused with the gyro and with the camera alone."""
    return [checks.run_seed(seed, ("gyro", "camera")) for seed in range(SEEDS)]


@pytest.fixture(scope="session")
def table(runs: list[dict[str, checks.Score]]) -> dict[str, checks.Check]:
    """The checks table of those 15 swings, by id."""
    return {check.id: check for check in checks.table(runs)}


@pytest.fixture(scope="session")
def extra_runs() -> list[dict[str, checks.Score]]:
    """The first few swings again, fused the other ways the bars need."""
    return [checks.run_seed(seed, ("clean", "dirty", "markov_plain", "markov_bias", "points"))
            for seed in range(EXTRA_SEEDS)]
