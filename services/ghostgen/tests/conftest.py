"""Shared MOCK fixtures for the ghostgen tests: one planted player, 60 swings, one fitted model. Owner: aryan."""

from __future__ import annotations

import pytest

from ghostgen import checks, synthetic
from ghostgen.basis import Basis
from ghostgen.model import fit_model


@pytest.fixture(scope="session")
def basis() -> Basis:
    return Basis()


@pytest.fixture(scope="session")
def planted(basis):
    return synthetic.planted(basis)


@pytest.fixture(scope="session")
def swings(planted):
    return synthetic.mock_swings(planted, 60, seed=1000)[0]


@pytest.fixture(scope="session")
def preps(swings, basis):
    return checks.prepare_all(swings, basis)


@pytest.fixture(scope="session")
def gm(preps, basis, planted):
    return fit_model(preps, basis, planted.hand, planted.height_m, mock=True, seed=0)
