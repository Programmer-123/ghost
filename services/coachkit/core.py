"""Shared words, errors, the registered bars, seed families and exit codes of coachkit. Owner: aryan.

Words: MOCK = anything a simulated run prints. ASSUMED = a chosen size with no measurement behind it. PREDICTED =
arithmetic on published or assumed numbers. MEASURED = read by a real radar from a real ball. Nothing here is
MEASURED yet.
"""

from __future__ import annotations

import numpy as np

REPORT_ONLY = True
MOCK, PREDICTED, MEASURED, ASSUMED = "MOCK", "PREDICTED", "MEASURED", "ASSUMED"
PASS, FAIL, REPORT, NOT_RUN = "PASS", "FAIL", "REPORT", "NOT RUN"
EXIT_PASS, EXIT_FAIL, EXIT_ERROR, EXIT_NOT_RUN = 0, 1, 2, 3
C0 = 299_792_458.0
G = 9.81
MPH = 0.44704  # m/s in one mile per hour


class KitError(ValueError):
    """Something coachkit can't use, with what went wrong and what to do about it (the command line exits 2)."""


class LostShot(KitError):
    """One reading was broken on its way in. The box writes the hit down as not read and carries on."""


# ---- seeds: three families that never meet ------------------------------------------------------------------------
DEV_BASE, TEST_BASE, VALIDATE_BASE = 51_221, 6_161, 20_261_221


def rng_for(family: str, *place: int) -> np.random.Generator:
    """The random stream of one simulated thing. Its place, never what it shows, picks it."""
    bases = {"dev": DEV_BASE, "test": TEST_BASE, "validate": VALIDATE_BASE}
    if family not in bases:
        raise KitError(f"unknown seed family {family!r}; use dev, test or validate")
    return np.random.default_rng(np.random.SeedSequence([bases[family], *[int(p) for p in place]]))


def db(x: np.ndarray | float) -> np.ndarray | float:
    return 10.0 * np.log10(x)


def undb(x: np.ndarray | float) -> np.ndarray | float:
    return 10.0 ** (np.asarray(x, float) / 10.0)
