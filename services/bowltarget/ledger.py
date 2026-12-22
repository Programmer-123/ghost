"""Every number the bowling report shows, with its value, unit, label and source. Owner: aryan.

The idea and the shape are services/report/ledger.py's, copied with credit (not imported, so this report-only
package does not depend on the session report, which other work is changing). The page never formats a number
itself: it asks the ledger and prints the ledger's `shown` text with its label beside it, and the report's json is
the ledger written out, so every numeral on the page can be traced to one entry (tests/test_report.py checks it).
"""

from __future__ import annotations

import math
from typing import Any

# COUNT is a count of deliveries (never a measurement). ASSUMED is a setting: the player's target, or a rule's
# threshold written down before any session.
LABELS = ("MEASURED", "PREDICTED", "MOCK", "PREDICTED (MOCK)", "ASSUMED", "ASSUMED (MOCK)", "COUNT")
DECIMALS = {"m": 2, "cm": 0, "m/s": 1, "km/h": 0, "deg": 1, "deg/s": 0, "px": 1, "sd": 1, "p": 3, "n": 0}
SHOWN_UNIT = {"deg": "°", "deg/s": "°/s"}


class LedgerError(ValueError):
    """A number with no unit or label, or a key used twice."""


def finite(x: Any) -> float | None:
    if isinstance(x, bool) or x is None:
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def shown_text(value: float, unit: str) -> str:
    nd = DECIMALS.get(unit, 2)
    v = round(value, nd)
    if v == 0:
        v = 0.0  # no "-0"
    txt = f"{v:.{nd}f}"
    if unit in ("n", "p"):
        return txt
    u = SHOWN_UNIT.get(unit, unit)
    return f"{txt}{u}" if u.startswith("°") else f"{txt} {u}"


class Ledger:
    """The report's numbers, in the order they were added."""

    def __init__(self, mock: bool) -> None:
        self.mock = mock
        self.items: dict[str, dict[str, Any]] = {}

    def data_label(self) -> str:
        return "MOCK" if self.mock else "MEASURED"

    def pred_label(self) -> str:
        return "PREDICTED (MOCK)" if self.mock else "PREDICTED"

    def set_label(self) -> str:
        return "ASSUMED (MOCK)" if self.mock else "ASSUMED"

    def add(self, key: str, value: Any, unit: str, label: str, source: str, **extra: Any) -> dict[str, Any] | None:
        """Add one number; None (nothing added) when the value is not a finite number."""
        v = finite(value)
        if v is None:
            return None
        if not unit or label not in LABELS:
            raise LedgerError(f"{key}: a number needs a unit and one of {LABELS} (got {unit!r}, {label!r})")
        if key in self.items:
            raise LedgerError(f"{key}: added twice")
        nd = DECIMALS.get(unit, 2)
        r = round(v, nd)
        entry = {"value": int(r) if nd == 0 else r, "unit": unit, "label": label, "source": source,
                 "shown": shown_text(v, unit), **extra}
        self.items[key] = entry
        return entry

    def count(self, key: str, n: int, what: str, **extra: Any) -> dict[str, Any]:
        entry = self.add(key, int(n), "n", "COUNT", what, **extra)
        assert entry is not None
        return entry

    def as_json(self) -> dict[str, dict[str, Any]]:
        return dict(self.items)


__all__ = ["LABELS", "Ledger", "LedgerError", "finite", "shown_text"]
