"""The errors the mechanics package raises, each one a ValueError that says what to do. Owner: aryan."""

from __future__ import annotations


class MechanicsError(ValueError):
    """Something the mechanics package can't work with. The message says what went wrong and what to do."""


class SwingFileError(MechanicsError):
    """A swing file that can't be read as a Swing: missing frames, times out of order, no contact."""


class ChainError(MechanicsError):
    """The kinetic chain can't be worked out: a joint is missing near contact, or the frames are too few."""


class ScatterError(MechanicsError):
    """The scatter law can't be fitted: too few hits, no roll rate, or a session with no usable rows."""
