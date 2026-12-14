"""The labels every autocal number carries. Owner: aryan.

MOCK       simulated: a rendered court view and every number worked out from it.
PREDICTED  autocal's output for a real recording (a phone position or wall pixels solved from real frames).
MEASURED   only the tape-measured reference numbers in a session's session.yaml and the hand-clicked wall
           points in pilot_eye.yaml, when --real compares against them. autocal itself measures nothing.
ASSUMED    a setting chosen by hand (a prior, a threshold, a colour of the simulated court). Printed beside
           the numbers it touches.

Every report also says "report_only": true: nothing here feeds the coach, the trials or the model.
"""

from __future__ import annotations

import textwrap
from typing import Any

MOCK = "MOCK"
PREDICTED = "PREDICTED"
MEASURED = "MEASURED"
ASSUMED = "ASSUMED"
REPORT_ONLY = "report_only"
LABELS = (MOCK, PREDICTED)
WIDTH = 120  # no printed line is longer than this


def fit_width(lines: list[str] | str, width: int = WIDTH, indent: int = 4) -> list[str]:
    """The lines with any line longer than `width` wrapped at spaces; lines that fit are kept as they are."""
    out: list[str] = []
    for line in lines.splitlines() if isinstance(lines, str) else lines:
        if len(line) <= width:
            out.append(line)
            continue
        lead = len(line) - len(line.lstrip(" "))
        out += textwrap.wrap(line.strip(), width=width, initial_indent=" " * lead,
                             subsequent_indent=" " * (lead + indent), break_long_words=True, break_on_hyphens=False)
    return out


def stamp(report: dict[str, Any], label: str) -> dict[str, Any]:
    """The report with its label and "report_only": true in front. The input is not changed."""
    if label not in LABELS:
        raise ValueError(f"an autocal report is labelled {' or '.join(LABELS)}, not {label!r}")
    return {REPORT_ONLY: True, "label": label, **{k: v for k, v in report.items() if k not in (REPORT_ONLY, "label")}}
