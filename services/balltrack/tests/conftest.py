"""Shared fixtures: one small model trained once for the whole test run, on the tests' own seeds. Owner: aryan.

Everything here is MOCK. The seeds are core.TEST_BASE, apart from development's and validate's.
"""

from __future__ import annotations

from dataclasses import dataclass

import pytest

from balltrack import detector, validate
from balltrack.core import TEST_BASE, TEST_SIZES
from balltrack.render import MISMATCH, VERDICT, Clip


@dataclass
class Trained:
    seeds: validate.Seeds
    train: list[Clip]
    cal: list[Clip]
    test: list[Clip]
    model: detector.Model
    scored: validate.Scored


@pytest.fixture(scope="session")
def trained() -> Trained:
    import cv2

    cv2.setNumThreads(1)
    seeds = validate.seed_set(0, base=TEST_BASE)
    train = validate.clips(VERDICT, seeds, "train", TEST_SIZES.train)
    cal = validate.clips(VERDICT, seeds, "calibrate", TEST_SIZES.calibrate)
    model = detector.train(train, cal, seeds.model)
    test = validate.clips(VERDICT, seeds, "test", TEST_SIZES.test)
    return Trained(seeds, train, cal, test, model, validate.score(model, test))


@pytest.fixture(scope="session")
def mismatch_clips() -> list[Clip]:
    return validate.clips(MISMATCH, validate.seed_set(0, base=TEST_BASE), "mismatch", 2)
