"""Shared constants, labels and errors of the soundprint package. Owner: aryan.

Labels follow the repo's product rules: MEASURED (a raw recording or a code measurement of it), PREDICTED (a
model's output for a real hit), MOCK (simulated data, and anything a model says about it), STATED (a value a
person typed into session.yaml), ASSUMED (a planted simulation size or a physical constant taken from elsewhere).
"""

from __future__ import annotations

REPORT_ONLY = True
MOCK = "MOCK"
MEASURED = "MEASURED"
PREDICTED = "PREDICTED"
STATED = "STATED"
ASSUMED = "ASSUMED"

# The window around the racket onset (spec, step 1): 2 ms before to 40 ms after.
WINDOW_BEFORE_S = 0.002
WINDOW_AFTER_S = 0.040
# Court noise is read from this stretch before the window (two window lengths), never from after the onset.
NOISE_BEFORE_S = (0.130, 0.006)
# A requested window time this close to the paired wall sound is the wall sound, and is refused.
WALL_MATCH_S = 0.001

# The clean / off-centre line (spec, S2): more than 4 cm from the sweet spot is off-centre.
OFF_CENTRE_M = 0.04
REFERENCE_DISTANCE_M = 5.0  # the phone distance loudness is referred to (about spot A to the hitting spot)


class SoundprintError(ValueError):
    """Something soundprint cannot do; the message says what went wrong and what to do about it."""


class WallSoundError(SoundprintError):
    """A window was asked for at the wall sound. soundprint reads the racket sound only."""


__all__ = ["ASSUMED", "MEASURED", "MOCK", "NOISE_BEFORE_S", "OFF_CENTRE_M", "PREDICTED", "REFERENCE_DISTANCE_M",
           "REPORT_ONLY", "STATED", "SoundprintError", "WALL_MATCH_S", "WINDOW_AFTER_S", "WINDOW_BEFORE_S",
           "WallSoundError"]
