"""The labels every serve number carries, and the words the outputs share. Owner: aryan.

MEASURED   code worked it out from a real recording: a clicked bounce through a calibration solved from real
           clicks, a pose on real frames, a real watch export.
PREDICTED  a model's or a simulation's output for a real setup, e.g. the landing error one pixel makes.
MOCK       made up or simulated: the synthetic session, its clicks, pose and watch traces.
ASSUMED    a setting chosen by hand (a click error, the ball speed at the bounce, a target spot). Printed beside the
           numbers it touches.

Every output also says "report_only": true: nothing here feeds the coach, the trials or the model.
"""

from __future__ import annotations

from typing import Any

MEASURED = "MEASURED"
PREDICTED = "PREDICTED"
MOCK = "MOCK"
ASSUMED = "ASSUMED"
REPORT = "REPORT"
PASS = "PASS"
FAIL = "FAIL"
WIDTH = 120

SHOCK_NOTE = ("shock_g is the watch's peak |acceleration| at contact. An Apple Watch Series 4 logs about 100 samples "
              "a second, so a knock that lasts a few milliseconds falls between samples: the number is coarse, a "
              "lower bound, and flat at the sensor's range when it saturates.")
SPIN_NOTE = "One camera and a watch give no spin rate: spin is never an rpm figure here."


def data_label(mock: bool) -> str:
    """MOCK for made-up input, else MEASURED."""
    return MOCK if mock else MEASURED


def stamp(report: dict[str, Any], label: str) -> dict[str, Any]:
    """The report with its label and "report_only": true set (a new dict; the input is not changed)."""
    out = dict(report)
    out["label"] = label
    out["report_only"] = True
    return out
