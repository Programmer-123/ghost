"""The shared labels, settings and errors of the cues package. Owner: aryan.

Labels every number in this package carries:

    MEASURED                  a mean of hit-table numbers the measuring code produced for real hits
    FITTED from MEASURED hits an estimate fitted from those measured means (a cue's posterior effect)
    PREDICTED                 the chooser's output for a real player (which cue it would pick, and how likely)
    MOCK                      anything simulated or made up, and every model output on simulated rows
    STATED                    a value a person typed in (a session.yaml field, a reviewer's name)
    ASSUMED                   a planted simulation size or a setting nobody measured; printed as a number
    LOGGED                    what the chooser itself wrote down when it delivered a cue (its probability)

Every output also carries "report_only": true: nothing here may change the coach, the trials or the model.
"""

from __future__ import annotations

import textwrap

MEASURED = "MEASURED"
MOCK = "MOCK"
PREDICTED = "PREDICTED"
STATED = "STATED"
ASSUMED = "ASSUMED"
LOGGED = "LOGGED"
ROW_LABELS = (MEASURED, MOCK)  # the only labels a cue row's before and after means may carry
REPORT_ONLY = True
REPORT_ONLY_LINE = ("REPORT ONLY: nothing printed here may be used to change the coach, the model or the trials "
                    "(report_only: true).")

K_HITS = 3  # hits in each window: the targeted metric before = mean of the last 3 hits, after = of the next 3
WIDTH = 120  # no printed line is longer than this


def fitted_label(row_label: str) -> str:
    """The label of an estimate fitted from cue rows: MOCK stays MOCK, real rows give FITTED from MEASURED hits."""
    if row_label not in ROW_LABELS:
        raise CuesError(f"cue rows are labelled {' or '.join(ROW_LABELS)}, not {row_label!r}")
    return MOCK if row_label == MOCK else f"FITTED from {row_label} hits"


def chooser_label(row_label: str) -> str:
    """The label of the chooser's output (its pick and its probabilities): MOCK on MOCK rows, else PREDICTED."""
    if row_label not in ROW_LABELS:
        raise CuesError(f"cue rows are labelled {' or '.join(ROW_LABELS)}, not {row_label!r}")
    return MOCK if row_label == MOCK else PREDICTED


def fit_width(lines: list[str] | str, width: int = WIDTH, indent: int = 4) -> list[str]:
    """The lines with any line longer than `width` wrapped at spaces. Lines that fit are kept as they are."""
    out: list[str] = []
    for line in lines.splitlines() if isinstance(lines, str) else lines:
        if len(line) <= width:
            out.append(line)
            continue
        lead = len(line) - len(line.lstrip(" "))
        out += textwrap.wrap(line.strip(), width=width, initial_indent=" " * lead,
                             subsequent_indent=" " * (lead + indent), break_long_words=True,
                             break_on_hyphens=False)
    return out


class CuesError(ValueError):
    """The cues package can't do what it was asked with what it was given. The message says what to do."""


__all__ = ["ASSUMED", "CuesError", "K_HITS", "LOGGED", "MEASURED", "MOCK", "PREDICTED", "REPORT_ONLY",
           "REPORT_ONLY_LINE", "ROW_LABELS", "STATED", "WIDTH", "chooser_label", "fit_width", "fitted_label"]
