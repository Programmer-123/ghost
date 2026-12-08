"""Shared words, errors, seeds and fixed settings of the balltrack package. Owner: aryan.

Every setting here was fixed in code before the first full validate run. The pass bars are the spec's
(docs/frontier/BALLTRACK.md section 3) and are never loosened.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

REPORT_ONLY = True
MOCK, PREDICTED, MEASURED, ASSUMED = "MOCK", "PREDICTED", "MEASURED", "ASSUMED"
HAND_CLICKS = "hand clicks"  # the label of a hand click: a label a person gave, never a MEASURED ball position

FPS = 240.0
BALL_M = 0.040  # physics/ball.py BALL_DIAMETER_M, as measure/wall_point.py
BALL_R_M = BALL_M / 2

# The pass bars (spec 13, synthetic, MOCK). Readings are fixed in validate.py's docstring and in the code.
B1_PX, B1_SHARE = 3.0, 0.90  # within 3 px on at least 90% of held-out visible frames
B2_SHARE = 0.02  # false finds on ball-free frames below 2%
B3_CM = 5.0  # median wall-impact error at most 5 cm through wall_point.py's turn fit
B4_CONF, B4_SHARE = 0.90, 0.85  # of finds reported at 90% confidence or more, at least 85% within 3 px
B5_SECONDS = 25.0  # the package tests, one thread, model re-trained in them

FIND_MIN = 0.5  # a frame's best spot below this calibrated confidence is "not found"
RIGHT_PX = B1_PX  # a find is right when it is within this many pixels of the true ball centre
MARGIN = 0.10  # a PASS near its bar is MARGINAL: see near_min and near_max for the exact rule
# The rule each MARGINAL flag uses, printed beside the flag (worded after the review; no flag changed).
MARGIN_MIN_TEXT = "at or above the bar by less than the smaller of 10% of the bar and half the room left to 100%"
MARGIN_MAX_TEXT = "at or below the bar and within 10% of it"

# Seeds. Development used DEV_BASE only (scratch runs while building); the tests use TEST_BASE; validate's seed
# set k uses VALIDATE_BASE with k. No seed is shared between the three.
DEV_BASE = 777
TEST_BASE = 4242
VALIDATE_BASE = 20261208
ROLES = {"train": 1, "calibrate": 2, "test": 3, "mismatch": 4, "model": 5}


class BalltrackError(ValueError):
    """Something this package can't use, with what went wrong and what to do about it."""


class InputError(BalltrackError):
    """An input file or folder that can't be read or must not be opened (validate exits 2)."""


def clip_seed(base: int, set_k: int, role: str, i: int) -> np.random.SeedSequence:
    """The seed of clip i of one role (train, calibrate, test, mismatch) in one seed set. Fixed before results:
    a clip's role comes from its seed's place, never from what it shows, so no clip is on two sides."""
    if role not in ROLES:
        raise BalltrackError(f"unknown role {role!r}; use one of {', '.join(ROLES)}")
    return np.random.SeedSequence([int(base), int(set_k), ROLES[role], int(i)])


@dataclass(frozen=True)
class Sizes:
    """How many clips each side gets. The split is by clip and fixed before any result."""

    train: int
    calibrate: int
    test: int
    mismatch: int


VALIDATE_SIZES = Sizes(train=96, calibrate=32, test=60, mismatch=40)
TEST_SIZES = Sizes(train=14, calibrate=8, test=10, mismatch=6)


def near_min(value: float, bar: float) -> bool:
    """A share that must reach `bar` and sits above it by less than the smaller of 10% of the bar and half the
    room left to 1 (MARGIN_MIN_TEXT)."""
    return bar <= value < bar + min(MARGIN * bar, 0.5 * (1.0 - bar))


def near_max(value: float, bar: float) -> bool:
    """A value that must stay below or at `bar` and sits within 10% of it (MARGIN_MAX_TEXT)."""
    return (1.0 - MARGIN) * bar <= value <= bar


__all__ = ["ASSUMED", "B1_PX", "B1_SHARE", "B2_SHARE", "B3_CM", "B4_CONF", "B4_SHARE", "B5_SECONDS", "BALL_M",
           "BALL_R_M", "BalltrackError", "DEV_BASE", "FIND_MIN", "FPS", "HAND_CLICKS", "InputError", "MARGIN_MAX_TEXT",
           "MARGIN_MIN_TEXT", "MEASURED",
           "MOCK", "PREDICTED", "REPORT_ONLY", "RIGHT_PX", "Sizes", "TEST_BASE", "TEST_SIZES", "VALIDATE_BASE",
           "VALIDATE_SIZES", "clip_seed", "near_max", "near_min"]
