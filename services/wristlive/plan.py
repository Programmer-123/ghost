"""The registered plan: seeds, worlds, targets, bars and the Series 4 budgets, fixed before any validate run. Owner: aryan.

Seed set 0 is the verdict. Seed set 1 runs the same checks on fresh seeds to show which results hold. The
development seeds (900000 to 900009), on which the finder's rule was settled, are never used by validate.
Nothing here may be changed after a validate result has been seen; a row added later says so in its own text.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

DEV_SEEDS = tuple(range(900000, 900010))  # the finder's rule was settled on these; validate never uses them

# The bars (docs/frontier/WRISTLIVE.md copies them from the spec, 20-wristlive.md).
L1_MEDIAN_REL = 1e-4  # float32 streaming against wristnet's float64 batch, median relative difference
L1_MAX_REL = 1e-3  # ... and the worst
L1_WINDOWS = 500
L2_WITHIN_MS = 10.0
L2_SHARE = 0.95  # of MOCK hits found within 10 ms
L2_FALSE_RATE = 0.01  # at most one fire per 100 planted non-hit movements
L3_MAX_DROP = 0.20  # relative fall of held-out R^2, finder timing against camera timing
L6_SECONDS = 25.0
MARGIN = 0.10  # a pass within 10% of its bar is MARGINAL (see marginal() for share bars)

# The Series 4 budgets. ASSUMED: nothing here has run on a watch. They rest on two assumptions, neither measured:
# (1) a watch app gets some tens of MB of memory (developer reports, not an Apple figure), and the model's
# constants should be a small fixed part of that: 256 KB; (2) plain scalar Swift on the Series 4's dual-core S4
# chip manages at least 100 million multiply-adds a second, far below the chip's peak, so 2 million is at most
# about 20 ms per hit, and the window still needs 200 ms after contact to fill.
BUDGET_WEIGHT_BYTES = 256 * 1024
BUDGET_MACS = 2_000_000

TOLERANCE_MS = 100.0  # a fire this close to a hit is that hit's fire; farther away it is a false fire


@dataclass(frozen=True)
class Plan:
    """How much simulation each check gets. PLAN is the registered one; tests use a small one (SMOKE only)."""

    streams: tuple[int, ...] = tuple(range(1000, 1010))  # 10 MOCK streams: 2000 hits, 600 planted non-hits
    pairs: int = 5  # L3: train on stream 2i (camera timing), test on stream 2i + 1 (camera and finder timing)
    l3_target: str = "wall_y_m"  # wristnet's default target: planted wall height, share 0.25 on roll timing
    l3_share: float = 0.25  # wristnet's W1 world
    l3_report_target: str = "hand_speed_mps"  # REPORT: the camera's hand speed (wristnet's W9, "in the motion")
    l1_windows: int = L1_WINDOWS  # from the test streams, the first hits of each in turn
    soft_pairs: int = 5  # the mismatch world: the same test streams with SOFT knocks, the same models
    golden_vectors: int = 6
    num_features: int = 10_000  # wristnet's default, 9,996 after rounding to a multiple of 84
    hits_per_block: int = 20
    run_tests: bool = True  # L6 runs the package's tests in a child process


PLAN = Plan()


def seed_set(k: int) -> Plan:
    """PLAN with fresh stream seeds: set 0 is the verdict, set 1 and up re-run every check."""
    if k < 0:
        raise ValueError("--seed-set must be 0 or more")
    n = len(PLAN.streams)
    return replace(PLAN, streams=tuple(range(1000 + n * k, 1000 + n * (k + 1))))


def smoke() -> Plan:
    """A tiny plan for tests: every row it gives prints SMOKE, never PASS or FAIL."""
    return replace(PLAN, streams=(5000, 5001), pairs=1, l1_windows=20, soft_pairs=1, golden_vectors=2,
                   num_features=840, hits_per_block=4, run_tests=False)


def at_least(value: float, bar: float) -> str:
    """PASS, MARGINAL or FAIL for a 'value >= bar' check. For a share bar such as 95%, MARGINAL means the share
    missed is at least 90% of the share allowed to miss (for 95%: a pass below 95.5%)."""
    if value < bar:
        return "FAIL"
    if bar < 1.0 and (1.0 - value) >= (1.0 - MARGIN) * (1.0 - bar):
        return "MARGINAL"
    return "PASS"


def at_most(value: float, bar: float) -> str:
    """PASS, MARGINAL (within 10% of the bar: value >= 0.9 bar) or FAIL for a 'value <= bar' check."""
    if value > bar:
        return "FAIL"
    return "MARGINAL" if value >= (1.0 - MARGIN) * bar else "PASS"


__all__ = ["BUDGET_MACS", "BUDGET_WEIGHT_BYTES", "DEV_SEEDS", "L1_MAX_REL", "L1_MEDIAN_REL", "L1_WINDOWS",
           "L2_FALSE_RATE", "L2_SHARE", "L2_WITHIN_MS", "L3_MAX_DROP", "L6_SECONDS", "MARGIN", "PLAN", "Plan",
           "TOLERANCE_MS", "at_least", "at_most", "seed_set", "smoke"]
