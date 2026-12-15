"""Every number the report shows, with its value, unit, label and source. Owner: aryan.

The page never formats a number itself: it asks the ledger, and prints the ledger's `shown` text. report.json
is the ledger written out, so every numeral on the page can be traced to one entry (tests/test_honesty.py).
"""

from __future__ import annotations

import math
from typing import Any

# Unit "n" is a bare count ("4" in "4 of your 24 drives"): shown without a unit word, always a COUNT.
# Labels a number may carry. COUNT is a count of shots or balls (never a measurement).
LABELS = ("MEASURED", "PREDICTED", "MOCK", "PREDICTED (MOCK)", "ASSUMED", "ASSUMED (MOCK)", "COUNT")
# Decimals by unit (the coach tools' choice, coach/tools.py DECIMALS, plus the report's own units).
DECIMALS = {"m": 2, "cm": 0, "m/s": 1, "deg": 1, "deg/s": 0, "s": 3, "ms": 1, "sd": 1,
            "shots": 0, "balls": 0, "drives": 0, "n": 0}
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
    if unit == "n":
        return txt
    if unit in ("shots", "balls", "drives"):
        word = unit if int(v) != 1 else unit[:-1]
        return f"{txt} {word}"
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

    def count(self, key: str, n: int, what: str, unit: str = "shots") -> dict[str, Any]:
        entry = self.add(key, int(n), unit, "COUNT", what)
        assert entry is not None
        return entry

    def get(self, key: str) -> dict[str, Any] | None:
        return self.items.get(key)

    def shown(self, key: str) -> str:
        return self.items[key]["shown"]

    def as_json(self) -> dict[str, dict[str, Any]]:
        return dict(self.items)
