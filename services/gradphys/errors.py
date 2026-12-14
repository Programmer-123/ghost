"""The errors the gradphys package raises, each a ValueError that says what to do. Owner: aryan."""

from __future__ import annotations


class GradPhysError(ValueError):
    """Something gradphys can't work with. The message says what went wrong and what to do."""


class InputFileError(GradPhysError):
    """A file or folder that can't be read: missing, damaged, or not the shape this package needs."""


class SwingStateError(GradPhysError):
    """A swing that can't be turned into joint angles, or a launch that never reaches the front wall."""


class WriteRefused(GradPhysError):
    """A report path this package must not write to."""
