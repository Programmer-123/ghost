"""The shared records, labels and errors of the causal package. Owner: aryan.

Hits is one session's usable drives as arrays, with each block's name, what it was told to do and when it was
played. Everything in the package works on it, so the simulator (sim.py) and a real hit table (io.py) take the
same road. Every output carries REPORT_ONLY: nothing here may change the model, the rules or the trials.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

REPORT_ONLY = True
REPORT_ONLY_LINE = ("REPORT ONLY: nothing printed here may be used to change the model, the rules or the trials "
                    "(report_only: true).")
NORMAL = "normal"  # the kind of a block with no instruction
UNKNOWN = "unrecognised"  # a block whose name is in no plan: an intervention with no stated target
PRIMARY_OUTCOME = "wall_y_m"  # the pre-registered court test is on wall height
INTERVAL = 0.80  # every interval in the package is an 80% interval, as in the repo
LOW_PCT, HIGH_PCT = 10.0, 90.0


def fitted_label(label: str) -> str:
    """The label of a number fitted from hits: a slope, an instrument estimate, a calibration slope or a per-fix
    verdict. MOCK stays MOCK. From a real table it is FITTED from MEASURED hits, as the repo labels a slope fitted
    to measured hits (coach/physics_check.py); MEASURED itself is kept for block means and shifts."""
    return "MOCK" if label == "MOCK" else f"FITTED from {label} hits"


class CausalError(ValueError):
    """The causal report can't be computed from what it was given. The message says what to do about it."""


@dataclass(frozen=True)
class Hits:
    """One session's usable drives as arrays, in the order they were played."""

    session: str
    label: str  # MOCK for anything made up; a real table carries the repo's own label (model.data.Dataset.label)
    features: tuple[str, ...]
    outcomes: tuple[str, ...]
    X: np.ndarray  # (n, features)
    Y: np.ndarray  # (n, outcomes)
    block: np.ndarray  # (n,) each hit's block, an index into `names`
    names: tuple[str, ...]  # the blocks, in the order they were played
    kinds: tuple[str, ...]  # per block: NORMAL, an instruction's name (plan.INSTRUCTIONS) or UNKNOWN
    times: np.ndarray  # (blocks,) when each block was played: mean minutes since warm-up, else its position
    noise_sd: dict[str, float] = field(default_factory=dict)  # feature -> known measurement noise sd (may be empty)

    def __post_init__(self) -> None:
        n = len(self.block)
        if self.X.shape != (n, len(self.features)) or self.Y.shape != (n, len(self.outcomes)):
            raise CausalError("the feature and outcome arrays don't match the hits: build Hits with io.from_table "
                              "or sim.simulate")
        if len(self.names) != len(self.kinds) or len(self.names) != len(self.times):
            raise CausalError("every block needs a name, a kind and a time")
        if n and (self.block.min() < 0 or self.block.max() >= len(self.names)):
            raise CausalError("a hit points at a block that is not in the list of blocks")

    @property
    def n(self) -> int:
        return int(len(self.block))

    @property
    def n_blocks(self) -> int:
        return len(self.names)

    def counts(self) -> np.ndarray:
        return np.bincount(self.block, minlength=self.n_blocks)

    def normal_blocks(self) -> list[int]:
        return [b for b, k in enumerate(self.kinds) if k == NORMAL]

    def instructed_blocks(self) -> list[int]:
        return [b for b, k in enumerate(self.kinds) if k != NORMAL]

    def x(self, feature: str) -> np.ndarray:
        return self.X[:, self.features.index(feature)]

    def y(self, outcome: str) -> np.ndarray:
        return self.Y[:, self.outcomes.index(outcome)]

    def column(self, name: str) -> np.ndarray:
        return self.x(name) if name in self.features else self.y(name)


__all__ = ["CausalError", "HIGH_PCT", "Hits", "INTERVAL", "LOW_PCT", "NORMAL", "PRIMARY_OUTCOME", "REPORT_ONLY",
           "REPORT_ONLY_LINE", "UNKNOWN", "fitted_label"]
