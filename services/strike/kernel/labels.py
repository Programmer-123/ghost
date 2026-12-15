"""Pack v2 labels: what every number and every coefficient says about where it came from. Owner: aryan.

    MEASURED    measurement code produced it from a real recording
    CALIBRATED  fitted on the player's own court or kit by a calibration step (a drop test, a scale)
    ASSUMED     typed in from a spec, a paper or a model choice; not checked on this player's kit
    PREDICTED   a model's or a simulation's output (every flight the solver makes)
    MOCK        made up, for tests and demos
    COUNT       a count of reps (the load ledger's numbers)

A coefficient also says its basis: why it has the value it has (a spec, a paper, a derivation, physics, a model
choice, the user's input, or still to calibrate). Report only: nothing outside the strike package reads this.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

MEASURED, CALIBRATED, ASSUMED, PREDICTED, MOCK, COUNT = (
    "MEASURED", "CALIBRATED", "ASSUMED", "PREDICTED", "MOCK", "COUNT")
NUMBER_LABELS: tuple[str, ...] = (MEASURED, CALIBRATED, ASSUMED, PREDICTED, MOCK, COUNT)
# a measure's own numbers: measured from a recording, or a count; MOCK in tests
MEASURE_LABELS: tuple[str, ...] = (MEASURED, COUNT, MOCK)
# a pack coefficient can never be PREDICTED or a COUNT
COEFFICIENT_LABELS: tuple[str, ...] = (MEASURED, CALIBRATED, ASSUMED, MOCK)

SPEC, PUBLISHED, DERIVED, PHYSICS, MODEL_CHOICE, USER_INPUT, TO_CALIBRATE, CALIBRATION, NONE = (
    "SPEC", "PUBLISHED", "DERIVED", "PHYSICS", "MODEL_CHOICE", "USER_INPUT", "TO_CALIBRATE", "CALIBRATION", "NONE")
BASES: tuple[str, ...] = (SPEC, PUBLISHED, DERIVED, PHYSICS, MODEL_CHOICE, USER_INPUT, TO_CALIBRATE, CALIBRATION,
                          NONE)
# bases that carry no number yet: the value stays empty until the user types it or a calibration fits it
EMPTY_BASES: tuple[str, ...] = (USER_INPUT, TO_CALIBRATE, NONE)

CANDIDATE_TAG = "FROM RESEARCH, TO BE TESTED ON COURT"
# research-only data sets: never a source for a number that ships (candidate rules may name them, words only)
RESEARCH_ONLY: tuple[str, ...] = ("THETIS", "OpenBiomechanics", "OBP")


@dataclass(frozen=True)
class Labelled:
    """One number with its unit, label and source, as the core hands it on."""

    value: float | None
    unit: str
    label: str
    source: str = ""

    def __post_init__(self) -> None:
        if self.label not in NUMBER_LABELS:
            raise ValueError(f"label {self.label!r} is not one of {', '.join(NUMBER_LABELS)}")

    def to_json(self) -> dict[str, Any]:
        return {"value": self.value, "unit": self.unit, "label": self.label, "source": self.source}


__all__ = ["ASSUMED", "BASES", "CALIBRATED", "CALIBRATION", "CANDIDATE_TAG", "COEFFICIENT_LABELS", "COUNT",
           "DERIVED", "EMPTY_BASES", "Labelled", "MEASURED", "MEASURE_LABELS", "MOCK", "MODEL_CHOICE", "NONE",
           "NUMBER_LABELS", "PHYSICS", "PREDICTED", "PUBLISHED", "RESEARCH_ONLY", "SPEC", "TO_CALIBRATE",
           "USER_INPUT"]
