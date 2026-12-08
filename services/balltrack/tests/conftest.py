"""Shared fixtures: one small model trained once for the whole test run, on the tests' own seeds. Owner: aryan.

Everything here is MOCK. The seeds are core.TEST_BASE, apart from development's and validate's. For every balltrack
test, the shared fixtures included, OpenCV's video reader and writer refuse (no_video_file), so no test or fixture
reads or writes a video file: frames are made in memory. Every fixture here is package-scoped, so the guard is undone
when the balltrack tests end. A session-scoped guard stayed in place for every later package in a full run and broke
36 of their tests (batch suite, 8 Dec).
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import numpy as np
import pytest

from balltrack import detector, validate
from balltrack.core import TEST_BASE, TEST_SIZES
from balltrack.render import MISMATCH, VERDICT, Clip


@pytest.fixture(scope="package", autouse=True)
def no_video_file() -> Iterator[None]:
    import cv2

    def refuse(*a: object, **k: object) -> None:
        raise AssertionError("a balltrack test must not read or write a video file")

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(cv2, "VideoCapture", refuse)
        mp.setattr(cv2, "VideoWriter", refuse)
        yield


@dataclass
class Trained:
    seeds: validate.Seeds
    train: list[Clip]
    cal: list[Clip]
    test: list[Clip]
    model: detector.Model
    scored: validate.Scored
    rows: list[tuple[np.ndarray, np.ndarray]]  # each training clip's labelled spot rows
    cal_spots: list[Any]  # the calibration clips' spots, worked out once

    def base(self, n_train: int, n_cal: int) -> tuple[np.ndarray, np.ndarray, list[Any]]:
        """MOCK rows of the first training clips and spots of the first calibration clips, for real_check."""
        X = np.concatenate([r[0] for r in self.rows[:n_train]])
        y = np.concatenate([r[1] for r in self.rows[:n_train]])
        return X, y, self.cal_spots[:n_cal]


@pytest.fixture(scope="package")
def trained(no_video_file: None) -> Trained:
    """detector.train's own steps (training_rows, fit_rows, calibrate), with each clip's rows kept for reuse."""
    import cv2

    cv2.setNumThreads(1)
    seeds = validate.seed_set(0, base=TEST_BASE)
    train = validate.clips(VERDICT, seeds, "train", TEST_SIZES.train)
    cal = validate.clips(VERDICT, seeds, "calibrate", TEST_SIZES.calibrate)
    rows = [detector.training_rows([c]) for c in train]
    cal_spots = detector.calibration_spots(cal)
    X = np.concatenate([r[0] for r in rows])
    y = np.concatenate([r[1] for r in rows])
    model = detector.calibrate(detector.fit_rows(X, y, seeds.model), cal_spots)
    test = validate.clips(VERDICT, seeds, "test", TEST_SIZES.test)
    return Trained(seeds, train, cal, test, model, validate.score(model, test), rows, cal_spots)


@pytest.fixture(scope="package")
def mismatch_clips(no_video_file: None) -> list[Clip]:
    return validate.clips(MISMATCH, validate.seed_set(0, base=TEST_BASE), "mismatch", 2)


@pytest.fixture(scope="package")
def mismatch_scored(trained: Trained, mismatch_clips: list[Clip]) -> validate.Scored:
    """The shared model scored on the mismatch clips (no wall_point beside it), worked out once."""
    return validate.score(trained.model, mismatch_clips, with_wall_point=False)
