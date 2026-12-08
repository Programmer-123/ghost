"""The errors twoview raises, each a ValueError with a plain message. Owner: aryan."""

from __future__ import annotations


class TwoViewError(ValueError):
    """Something in the two-camera path could not be done. The message says what to do about it."""


class CalibrationError(TwoViewError):
    """The camera could not be calibrated from the clicked court points."""


class ClockTieError(TwoViewError):
    """The two clocks could not be tied."""


class FitError(TwoViewError):
    """A 3D fit (a joint path, the racket or the ball) could not be solved."""


class InputError(TwoViewError):
    """A file or a command-line value was missing or malformed."""
