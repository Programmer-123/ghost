"""Shared words, errors, the registered bars, seed families and the MARGINAL rule of rallytrack. Owner: aryan.

The bar numbers, readings and counts are docs/frontier/RALLYTRACK.md section "The registered bars" (a copy of the
design's BARS.md, registered on Tue 15 Dec 2026 before any rallytrack code, render or result existed). They were
committed here before the first run on validate seeds, and a test pins them to that text. A bar that fails is
printed as FAIL; no number here moves to rescue it.

Words: MOCK = anything a simulated run prints. ASSUMED = a planted or chosen size with no measurement behind it.
PREDICTED = arithmetic, or a real number placed by the model rather than seen. MEASURED = a real number the picture
showed, by the rule in table.py. TIMING = a time taken on this machine.
"""

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):  # one thread, set before numpy loads
    os.environ.setdefault(_var, "1")

import numpy as np  # noqa: E402

REPORT_ONLY = True
MOCK, PREDICTED, MEASURED, ASSUMED, TIMING = "MOCK", "PREDICTED", "MEASURED", "ASSUMED", "TIMING"
PASS, FAIL, REPORT, NOT_RUN = "PASS", "FAIL", "REPORT", "NOT RUN"


class RallyError(ValueError):
    """Something rallytrack can't use, with what went wrong and what to do about it (the command line exits 2)."""


class InputError(RallyError):
    """An input that cannot be read or must not be opened (exit 2)."""


# ---- the registered MOCK bars (BARS.md section 2), verdict world, validate seed set 0, all on -------------------
B1_MIN = 0.90  # found / in view
B1F_MAX = 0.05  # false bounces / reported first bounces
B2A_MAX_CM = 5.0  # median landing error
B2B_MAX_CM = 12.0  # 90th percentile of the landing error
B3_MIN = 0.90  # true point inside the row's own 2 SD ellipse (e' C^-1 e <= 4)
B3_CHI2 = 4.0
B4A_MAX = 0.03  # near-line: wrong / called
B4A_MIN_CALLED = 100  # fewer called near-line bounces: B4a is NOT RUN and the run is not a pass
B4B_MAX = 0.25  # near-line: unsure / near-line found
B5_MS = 4.0  # touch-down instant within this of truth on the video clock ...
B5_MIN = 0.90  # ... on at least this share
B6M_MAX_CM = 1.0  # mismatch world: mean(e all on - e both off) at most this
G1_MIN = 0.95  # hitter right / hits named wearer or other, in the watch's valid window
G1_UNKNOWN_MAX = 0.10  # hits named unknown there: at most this share
G2A_POINTS = 0.05  # list world's mean planted find chance at most the detector's find rate plus this
G2B_RATIO = 0.8  # list world's planted centroid SD at least this times the detector's (each axis, each group)
G2_PER_GROUP = 20  # seen bounces per distance group (near, middle, far): at least 60 in all

# ---- the words every bar uses (BARS.md section 1) ---------------------------------------------------------------
MATCH_S = 0.050  # reported and true first bounces pair when their video-clock instants differ by at most this
NEAR_LINE_M = 0.10  # near-line: true touch-down within this of the nearest painted edge of its true target area
MISS_CAP_M = 1.00  # miss-inclusive error: a landing error capped here, and this for a bounce not found
EDGE_BALLS = 2.0  # in view: the true touch-down projects at least this many ball widths inside every edge
SEEN_MIN_FRAMES = 3  # seen: the ball's own candidate on at least 3 tracker frames each side ...
SEEN_WINDOW_S = 0.10  # ... within this of the touch-down
BOOT_N = 2000
BOOT_SEED = 20261215

# ---- too few to read (BARS.md section 2) and sizes (section 3) ----------------------------------------------------
MIN_IN_VIEW = 600
MIN_NEAR_LINE_FOUND = 200
MIN_VERDICT_SESSIONS = 60
MIN_MISMATCH_SESSIONS = 20
MIN_PIXEL_BOUNCES = 60
RALLIES_PER_SESSION = 2

# ---- the real bars (BARS.md section 6): NOT RUN until hand clicks exist ------------------------------------------
REAL_NEEDS = {"R1": ("marked seen", 40), "R1f": ("marked seen", 40), "R2a": ("found", 40), "R2b": ("found", 40),
              "R3": ("found", 40), "R4a": ("called near-line", 100), "R4b": ("near-line found", 60),
              "R5": ("found", 40), "R6": ("marked seen", 40), "B7": ("near-line with marks", 100)}
REAL_MARKS_EACH_SIDE = 6  # clicked ball centres each side of a marked bounce ...
REAL_MARKS_WINDOW_S = 0.06  # ... within this of it, at 240 fps

# ---- seeds: three families that never meet (BARS.md section 3) ----------------------------------------------------
DEV_BASE = 31_337
TEST_BASE = 4_242
VALIDATE_BASE = 20_261_215
WORLD_IDS = {"verdict": 1, "mismatch": 2, "native60": 3, "uhd": 4, "all240": 5, "windows": 6, "calib": 7}


def session_seed(base: int, set_k: int, world: str, i: int) -> np.random.SeedSequence:
    """The seed of session i of one world in one seed set. Its place, never what it shows, picks it."""
    if world not in WORLD_IDS:
        raise RallyError(f"unknown world {world!r}; use one of {', '.join(WORLD_IDS)}")
    return np.random.SeedSequence([int(base), int(set_k), WORLD_IDS[world], int(i)])


def family_base(family: str) -> int:
    bases = {"dev": DEV_BASE, "test": TEST_BASE, "validate": VALIDATE_BASE}
    if family not in bases:
        raise RallyError(f"unknown seed family {family!r}; use dev, test or validate")
    return bases[family]


# ---- MARGINAL, by balltrack's rule (BARS.md section 2) -----------------------------------------------------------
MARGIN = 0.10
MARGIN_MIN_TEXT = "at or above the bar by less than the smaller of 10% of the bar and half the room left to 100%"
MARGIN_MAX_TEXT = "at or below the bar and within 10% of it"


def near_min(value: float, bar: float) -> bool:
    """An 'at least' bar passed by less than the smaller of 10% of the bar and half the room left to 1."""
    return bar <= value < bar + min(MARGIN * bar, 0.5 * (1.0 - bar))


def near_max(value: float, bar: float) -> bool:
    """An 'at most' bar passed within 10% of it."""
    return (1.0 - MARGIN) * bar <= value <= bar


# ---- exit codes (BARS.md section 7) -------------------------------------------------------------------------------
EXIT_PASS, EXIT_FAIL, EXIT_ERROR, EXIT_NOT_RUN = 0, 1, 2, 3

# Names a machine goes by: a click file whose source or clicked_by holds one of these is not a person's clicks.
MACHINE_WORDS = ("autocal", "agent", "claude", "suggest", "mock", "synthetic", "auto", "predicted", "script",
                 "machine")

__all__ = [n for n in dir() if n.isupper() or n in ("RallyError", "InputError", "session_seed", "family_base",
                                                    "near_min", "near_max")]
