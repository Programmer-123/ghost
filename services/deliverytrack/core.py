"""Shared words, errors, the registered bars, seed families and the MARGINAL rule of deliverytrack. Owner: aryan.

The bar numbers and words are BARS.md beside this file (registered by the coordinator on 15 Dec 2026 before any
deliverytrack code existed, and committed first). A test pins the constants below to that text. A bar that fails is
printed as FAIL; no number here moves to rescue it.

Words: MOCK = anything a simulated run prints. ASSUMED = a planted or chosen size with no measurement behind it.
PREDICTED = arithmetic, or a real number placed by the model rather than seen. MEASURED = a real number the picture
showed, by rallytrack's rule (table.py). TIMING = a time taken on this machine.

The MARGINAL rule, the exit codes and the machine words are rallytrack.core's, copied (rallytrack's own isolation test
forbids importing rallytrack from outside it).
"""

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):  # one thread, set before numpy loads
    os.environ.setdefault(_var, "1")

import numpy as np  # noqa: E402

REPORT_ONLY = True
MOCK, PREDICTED, MEASURED, ASSUMED, TIMING = "MOCK", "PREDICTED", "MEASURED", "ASSUMED", "TIMING"
PASS, FAIL, REPORT, NOT_RUN = "PASS", "FAIL", "REPORT", "NOT RUN"


class DeliveryError(ValueError):
    """Something deliverytrack can't use, with what went wrong and what to do about it (the command line exits 2)."""


class InputError(DeliveryError):
    """An input that cannot be read or must not be opened (exit 2)."""


# ---- the registered MOCK bars (BARS.md section 2), validate seed set 0, settings all on ---------------------------
C1_MIN = 0.90  # a pitching point for at least this share of deliveries that pitch in view
C1F_MAX = 0.05  # reported pitching points not within C1F_NEAR_M of a true touch-down: at most this share
C1F_NEAR_M = 0.5
C2A_MAX_CM = 8.0  # median pitching point error
C2B_MAX_CM = 20.0  # 90th percentile pitching point error
C3_MIN = 0.90  # truth inside the row's own 2 SD ellipse (e' C^-1 e <= 4) on at least this share of found
C3_CHI2 = 4.0
C4_EDGE_M = 0.10  # truth within this of a length edge of the good length zone
C4_WRONG_MAX = 0.03  # wrong among the ones called
C4_UNSURE_MAX = 0.25  # "too close to call" share
C5_MS = 4.0  # pitch instant within this of truth ...
C5_MIN = 0.90  # ... on at least this share of found deliveries
C6_KPH = 2.0  # release speed within this of truth ...
C6_MIN = 0.90  # ... on at least this share of deliveries with a release seen or anchored
C6S_MIN = 0.90  # truth inside the row's own 2 SD speed interval on at least this share
C6S_K = 2.0
C7_PCT = 90.0  # C7: the 90th percentile release speed error, off minus on, positive and its 95% interval above 0
C7M_MAX_KPH = 0.5  # mismatch world: P90 speed error all on at most this worse than both off

# ---- the words every bar uses (BARS.md section 1) ---------------------------------------------------------------
PITCH_HALF_M = 1.525  # "on the pitch": |x| <= this ...
PITCH_LEN_M = 20.12  # ... and 0 <= y <= this
SEEN_MIN_FRAMES = 3  # "pitches in view": unoccluded in at least 3 tracker frames each side ...
SEEN_WINDOW_S = 0.10  # ... within 0.10 s of the touch-down
GOOD_FROM_M, GOOD_TO_M = 6.00, 8.00  # the good length zone (ASSUMED, bowltarget's preset)
ZONE_K = 2.0  # zone call at 2 SD
BOOT_N = 2000
BOOT_SEED = 20_261_216  # named in BARS.md section 4 in the bars commit
MATCH_S = 0.050  # a row and a true delivery pair when their pitch instants (video clock) differ by at most this
CONTACT_MATCH_S = 0.010  # REPORT: bat contact found when the truth's contact is within this
LENGTH_BANDS = (("yorker", -99.0, 2.0), ("full", 2.0, 6.0), ("good", 6.0, 8.0), ("short", 8.0, 99.0))

# ---- sizes (BARS.md section 4) ---------------------------------------------------------------------------------------
MIN_VALIDATE_DELIVERIES = 300
SEAM_SHARE = 0.70
G2_MIN_PITCHES = 60

# ---- seeds: three families that never meet (BARS.md section 4) ----------------------------------------------------
DEV_BASE = 51_515
TEST_BASE = 6_262
VALIDATE_BASE = 20_261_216
WORLD_IDS = {"verdict": 1, "mismatch": 2, "fps120": 3, "windows": 4, "calib": 5, "mock": 6}


def session_seed(base: int, set_k: int, world: str, i: int) -> np.random.SeedSequence:
    """The seed of session i of one world in one seed set. Its place, never what it shows, picks it."""
    if world not in WORLD_IDS:
        raise DeliveryError(f"unknown world {world!r}; use one of {', '.join(WORLD_IDS)}")
    return np.random.SeedSequence([int(base), int(set_k), WORLD_IDS[world], int(i)])


def family_base(family: str) -> int:
    bases = {"dev": DEV_BASE, "test": TEST_BASE, "validate": VALIDATE_BASE}
    if family not in bases:
        raise DeliveryError(f"unknown seed family {family!r}; use dev, test or validate")
    return bases[family]


# ---- MARGINAL (BARS.md: a pass whose 95% bootstrap interval, resampling deliveries, crosses the bar) ---------------

def crosses_min(lo: float, bar: float) -> bool:
    """An 'at least' bar passed whose interval's low end falls below the bar."""
    return lo < bar


def crosses_max(hi: float, bar: float) -> bool:
    """An 'at most' bar passed whose interval's high end rises above the bar."""
    return hi > bar


# ---- exit codes (rallytrack's, BARS.md 7 there) ---------------------------------------------------------------------
EXIT_PASS, EXIT_FAIL, EXIT_ERROR, EXIT_NOT_RUN = 0, 1, 2, 3

# Names a machine goes by: a click file whose source or clicked_by holds one of these is not a person's clicks.
MACHINE_WORDS = ("autocal", "agent", "claude", "suggest", "mock", "synthetic", "auto", "predicted", "script",
                 "machine")

__all__ = [n for n in dir() if n.isupper() or n in ("DeliveryError", "InputError", "session_seed", "family_base",
                                                    "crosses_min", "crosses_max")]
