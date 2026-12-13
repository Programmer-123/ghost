"""The errors serve raises, each a ValueError whose message says what went wrong and what to do. Owner: aryan."""

from __future__ import annotations


class ServeError(ValueError):
    """Anything serve refuses to do."""


class BadInputError(ServeError):
    """An input file or argument is missing, malformed or unsafe (command-line exit code 2)."""


class UnsafePathError(BadInputError):
    """A path serve must never read or write (data/raw for writing, data/processed/trials always)."""


class NotEnoughDataError(ServeError):
    """The input is well formed but too small for the step asked for (command-line exit code 3)."""
