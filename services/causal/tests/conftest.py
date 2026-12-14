"""Shared MOCK fixtures for the causal tests: simulated sessions made once per test session. Owner: aryan."""

from __future__ import annotations

import pytest

from causal import io as cio
from causal import sim


@pytest.fixture(scope="session")
def default_hits():
    """One session of the default MOCK world (confounding, noise, spill-over, drift and block noise planted)."""
    return sim.simulate(sim.world(), seed=3)


@pytest.fixture(scope="session")
def causal_hits():
    """One session of the causal MOCK world: no mishit and no feature noise."""
    return sim.simulate(sim.world(planted_bias=0.0, noise_sd=0.0), seed=4)


@pytest.fixture(scope="session")
def synthetic_table():
    """The repo's own made-up session (model.synthetic.session), MOCK."""
    return cio.synthetic_table(0)
