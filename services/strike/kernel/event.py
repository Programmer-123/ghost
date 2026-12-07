"""One strike as the kernel sees it: who, when, what the body did, what came of it, and a label. Owner: aryan.

The kernel holds every number by name, so it never needs to know the sport. Values stay exactly as the source
wrote them: a number, or None or NaN when it was not measured. `extras` and `fields` keep everything else the
source record held, in its order, so a pack's adapter can rebuild the record without loss.

Labels (CLAUDE.md): MEASURED when measurement code produced the numbers from a real recording, PREDICTED for a
model's or a simulation's output for a real strike, MOCK for made-up or simulated data.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

from coach.hits import finite

MEASURED, PREDICTED, MOCK = "MEASURED", "PREDICTED", "MOCK"
LABELS: tuple[str, ...] = (MEASURED, PREDICTED, MOCK)


class StrikeError(ValueError):
    """Strikes, a pack or a request the kernel can't work with. The message says what to change."""


@dataclass
class StrikeEvent:
    """One strike. features and outcomes map a name to a number (None or NaN when not measured)."""

    id: Any  # as the source wrote it, usually text
    player: Any  # a short id, never a name
    session: Any
    block: Any  # the block of deliberate variation it was played in; evaluation holds out whole blocks
    time: Any  # seconds on the session's clock, or None
    features: dict[str, Any]
    outcomes: dict[str, Any]
    quality: dict[str, Any]  # quality flags as the source wrote them; a pack's gates read them
    label: str
    extras: dict[str, Any] = field(default_factory=dict)  # every other field of the source record
    fields: tuple[str, ...] = ()  # the source record's field names in order; empty for a strike made in code

    def __post_init__(self) -> None:
        if self.label not in LABELS:
            raise StrikeError(f"strike {self.id!r} is labelled {self.label!r}; a label must be one of "
                              f"{', '.join(LABELS)}")

    def value(self, name: str) -> float | None:
        """A feature or outcome as a finite float, or None when it is missing, NaN or not a number."""
        if name in self.features:
            return finite(self.features[name])
        return finite(self.outcomes.get(name))


def combined_label(labels: Iterable[str]) -> str:
    """The label of numbers computed from strikes with these labels: MOCK if any is MOCK, else MEASURED.

    A PREDICTED strike is refused: a prediction can't train or test a model."""
    seen = set(labels)
    if PREDICTED in seen:
        raise StrikeError("a PREDICTED strike can't train or test a model; pass only MEASURED or MOCK strikes")
    if not seen:
        raise StrikeError("no strikes were given")
    return MOCK if MOCK in seen else MEASURED


def prediction_label(data_label: str) -> str:
    """What a model trained on data with this label outputs: PREDICTED on MEASURED data, MOCK on MOCK data."""
    return PREDICTED if data_label == MEASURED else MOCK


__all__ = ["LABELS", "MEASURED", "MOCK", "PREDICTED", "StrikeError", "StrikeEvent", "combined_label",
           "prediction_label"]
