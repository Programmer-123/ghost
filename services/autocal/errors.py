"""The errors the autocal package raises, each one a ValueError that says what to do. Owner: aryan."""

from __future__ import annotations


class AutocalError(ValueError):
    """Something autocal can't work with. The message says what went wrong and what to do."""


class InputError(AutocalError):
    """A file, folder, frame or argument that can't be used as given."""


class UnsafePathError(AutocalError):
    """A path autocal must never read or write (data/raw for writing, data/processed/trials for anything)."""


class BadInputError(InputError):
    """An input that cannot be used at all: a missing folder, a file given as a folder, YAML that will not parse.
    The command line exits 2 on it (not 3, which means "read fine, but too little to compare")."""
