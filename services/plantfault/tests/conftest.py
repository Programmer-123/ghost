"""Shared fixtures: one small deck, built once. Owner: aryan."""

from __future__ import annotations

import pytest

from plantfault import deck


@pytest.fixture(scope="session")
def small():
    return deck.build(n=60, seed=123)


@pytest.fixture(scope="session")
def full():
    return deck.build()
