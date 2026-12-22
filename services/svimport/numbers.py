"""Every number svimport shows goes through one ledger, with its unit, label and source. Owner: aryan.

Built on report.ledger (the session report's) in equiplab's style: shown() gives the text for a value, the ledger
holds it, and report.check's number check runs on the page, so every numeral on the page is a ledger entry's
shown text. This package adds the labels an import needs, alongside the report's own:

    IMPORTED           a number from the player's SwingVision export, converted in unit or frame only
    IMPORTED (MOCK)    the same from svimport's made-up export

and a few units:

    %                    a share, whole percent ("48%")
    percentage points    a difference of two shares ("12 percentage points")
    d                    a standardised difference (Cohen's d or h), signed, two decimals ("+0.52")
    rpm                  a spin rate, whole
    k                    a bare constant, one decimal (the gate's 15.7)
"""

from __future__ import annotations

from typing import Any

from report.ledger import DECIMALS
from report.ledger import LABELS as REPORT_LABELS
from report.ledger import LedgerError, finite, shown_text

IMPORTED_LABELS = ("IMPORTED", "IMPORTED (MOCK)")
LABELS = tuple(REPORT_LABELS) + IMPORTED_LABELS
EXTRA = {"%": 0, "percentage points": 0, "d": 2, "rpm": 0, "k": 1}


def shown(value: float, unit: str) -> str:
    """The text a number is shown with (report.ledger.shown_text, plus EXTRA)."""
    if unit not in EXTRA:
        return shown_text(value, unit)
    nd = EXTRA[unit]
    v = round(float(value), nd)
    if v == 0:
        v = 0.0
    if unit == "%":
        return f"{v:.{nd}f}%"
    if unit == "d":
        return f"{v:+.{nd}f}"
    if unit == "k":
        return f"{v:.{nd}f}"
    return f"{v:.{nd}f} {unit}"


class Ledger:
    """The page's numbers, in the order they were added (report.ledger.Ledger's contract, with LABELS above)."""

    def __init__(self, mock: bool) -> None:
        self.mock = mock
        self.items: dict[str, dict[str, Any]] = {}

    def data_label(self) -> str:
        return "IMPORTED (MOCK)" if self.mock else "IMPORTED"

    def assumed_label(self) -> str:
        return "ASSUMED (MOCK)" if self.mock else "ASSUMED"

    def add(self, key: str, value: Any, unit: str, label: str, source: str) -> dict[str, Any] | None:
        """Add one number; None (nothing added) when the value is not a finite number."""
        v = finite(value)
        if v is None:
            return None
        if not unit or label not in LABELS:
            raise LedgerError(f"{key}: a number needs a unit and one of {LABELS} (got {unit!r}, {label!r})")
        if label == "MEASURED":
            raise LedgerError(f"{key}: an imported number is never MEASURED (that label is Ghost's own measurement)")
        if key in self.items:
            raise LedgerError(f"{key}: added twice")
        txt = shown(v, unit)
        nd = EXTRA.get(unit, DECIMALS.get(unit, 2))
        r = round(v, nd)
        self.items[key] = {"value": int(r) if nd == 0 else r, "unit": unit, "label": label, "source": source,
                           "shown": txt}
        return self.items[key]

    def count(self, key: str, n: int, what: str, unit: str = "shots") -> dict[str, Any]:
        entry = self.add(key, int(n), unit, "COUNT", what)
        assert entry is not None
        return entry

    def has(self, key: str) -> bool:
        return key in self.items

    def shown(self, key: str) -> str:
        return self.items[key]["shown"]

    def as_json(self) -> dict[str, dict[str, Any]]:
        return dict(self.items)


__all__ = ["EXTRA", "IMPORTED_LABELS", "LABELS", "Ledger", "LedgerError", "shown"]
