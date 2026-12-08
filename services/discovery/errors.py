"""The errors the discovery package raises, each a ValueError with a plain-word message. Owner: aryan."""

from __future__ import annotations


class DiscoveryError(ValueError):
    """Something in the discovery loop went wrong. The message says what, and what to do."""


class InstrumentRefused(DiscoveryError):
    """The instrument's code breaks a sandbox rule before it is ever run."""


class SandboxError(DiscoveryError):
    """The instrument could not be run to the end (crash, time limit, memory limit)."""


class RegistryError(DiscoveryError):
    """The registry was used in an order it does not allow (for example a proposal after the freeze)."""


class TamperError(RegistryError):
    """The registry file is not the file that was written: an edit, a deletion or a reordering."""


class NotLoggedError(RegistryError):
    """Someone asked the gate to evaluate an instrument that is not in the registry yet."""


class DataError(DiscoveryError):
    """A session's data cannot be used (missing files, too few hits, a locked day)."""


class ToolInputError(DiscoveryError):
    """A tool was called with input it cannot use. The message tells Claude how to fix the call."""
