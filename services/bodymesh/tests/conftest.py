"""Shared fixtures for the bodymesh tests: a few MOCK clips, refined once. Owner: aryan.

The clips use development seeds (tune.DEV_SEEDS), never validate's seeds. Every number here is MOCK.
"""

from __future__ import annotations

import pytest

from bodymesh.refine import refine
from bodymesh.sim import make_clip

SEEDS = (50_100, 50_101, 50_102)


@pytest.fixture(scope="session")
def clips():
    return [make_clip(seed) for seed in SEEDS]


@pytest.fixture(scope="session")
def refined(clips):
    return [refine(s.clip) for s in clips]
