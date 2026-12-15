"""The errors courtunit raises: each says in plain words what went wrong and what to do. Owner: aryan."""

from __future__ import annotations


class CourtUnitError(ValueError):
    """Any courtunit problem a person can fix (a bad file, a bad frame, a wrong column)."""


class BadFrameError(CourtUnitError):
    """The frame cannot be judged: too dark, too blurred, flat, or no court lines in it."""


class InputError(CourtUnitError):
    """A file or an argument is missing, unreadable or in the wrong shape."""


class UnsafePathError(CourtUnitError):
    """A path courtunit must not read or write (trials, raw data, an existing file)."""
