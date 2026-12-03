"""The labels every mechanics number carries. Owner: aryan.

MOCK       made-up or simulated data (the chain simulator, model.synthetic's session).
PREDICTED  a model's output for a real swing or a real session: the pose model's skeleton put through the
           chain, the racket-head band, a variance law fitted to real hits.
ASSUMED    an input nobody measured (a noise level, a lever, a share). It is named beside every number it
           touches.

Nothing this package writes is a measurement, so none of it carries the hit table's own label for a
measured ball. Every report also says "report_only": true: nothing here feeds the coach, the trials or
the model.
"""

from __future__ import annotations

from typing import Any

MOCK = "MOCK"
PREDICTED = "PREDICTED"
ASSUMED = "ASSUMED"
REPORT_ONLY = "report_only"
LABELS = (MOCK, PREDICTED)


def label_for(mock: bool) -> str:
    """MOCK for simulated or made-up input, PREDICTED for anything worked out from a real recording."""
    return MOCK if mock else PREDICTED


def stamp(report: dict[str, Any], label: str) -> dict[str, Any]:
    """The report with its label and "report_only": true in front. The input is not changed."""
    if label not in LABELS:
        raise ValueError(f"a mechanics report is labelled {' or '.join(LABELS)}, not {label!r}")
    return {REPORT_ONLY: True, "label": label, **{k: v for k, v in report.items() if k not in (REPORT_ONLY, "label")}}
