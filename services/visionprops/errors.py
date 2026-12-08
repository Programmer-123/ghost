"""The errors the visionprops package raises, each a ValueError with a plain-word message. Owner: aryan."""

from __future__ import annotations


class VisionPropsError(ValueError):
    """Something in the visionprops loop went wrong. The message says what, and what to do."""


class InputError(VisionPropsError):
    """An input file or folder cannot be used (missing, malformed, not a swing). Commands exit 2 on it."""


class GuardError(VisionPropsError):
    """A path this package must never read or write (data/raw, the blind trials, an existing file)."""


class ParseError(VisionPropsError):
    """Claude's reply could not be read as proposals at all."""


class LiveError(VisionPropsError):
    """The live mode could not start or finish. The message says what to do."""
