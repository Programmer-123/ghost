"""Every number the tactics report shows goes through one ledger, with its unit, label and source. Owner: aryan.

Built on report.ledger (the session report's), as svimport and cricketpack do: shown() gives the text for a value,
the ledger holds it, and report.check's number check runs on the page, so every numeral on the page is a ledger
entry's shown text. Labels: the report's own (MEASURED, PREDICTED, MOCK, PREDICTED (MOCK), ASSUMED, COUNT), plus
IMPORTED and IMPORTED (MOCK) for a SwingVision import's numbers. A point count or a share of points that comes only
from the hand-typed points sheet is COUNT (typed by hand). Units added here:

    %        a share, whole percent ("48%")
    points   whole points ("12 points", "1 point")
    h        Cohen's h, signed, two decimals ("+0.52")
    k        a bare constant, one decimal (the gate's 15.7)
    p        a p or q value, three decimals ("0.004"; below 0.001 as "below 0.001")
"""

from __future__ import annotations

from typing import Any

from report.ledger import DECIMALS
from report.ledger import LABELS as REPORT_LABELS
from report.ledger import LedgerError, finite, shown_text

LABELS = tuple(REPORT_LABELS) + ("IMPORTED", "IMPORTED (MOCK)")
EXTRA = {"%": 0, "points": 0, "h": 2, "k": 1, "p": 3}


def shown(value: float, unit: str) -> str:
    """The text a number is shown with (report.ledger.shown_text, plus EXTRA)."""
    if unit not in EXTRA:
        return shown_text(value, unit)
    nd = EXTRA[unit]
    v = round(float(value), nd)
    if v == 0:
        v = 0.0
    if unit == "%":
        return f"{v:.0f}%"
    if unit == "h":
        return f"{v:+.{nd}f}"
    if unit == "k":
        return f"{v:.{nd}f}"
    if unit == "p":
        return "below 0.001" if float(value) < 0.001 else f"{v:.{nd}f}"
    return f"{v:.0f} {'point' if int(v) == 1 else 'points'}"


class Ledger:
    """The page's numbers, in the order they were added (report.ledger.Ledger's contract, with LABELS above)."""

    def __init__(self, mock: bool) -> None:
        self.mock = mock
        self.items: dict[str, dict[str, Any]] = {}

    def assumed(self) -> str:
        return "ASSUMED (MOCK)" if self.mock else "ASSUMED"

    def add(self, key: str, value: Any, unit: str, label: str, source: str) -> dict[str, Any] | None:
        """Add one number; None (nothing added) when the value is not a finite number."""
        v = finite(value)
        if v is None:
            return None
        if not unit or label not in LABELS:
            raise LedgerError(f"{key}: a number needs a unit and one of {LABELS} (got {unit!r}, {label!r})")
        if key in self.items:
            raise LedgerError(f"{key}: added twice")
        nd = EXTRA.get(unit, DECIMALS.get(unit, 2))
        r = round(v, nd)
        self.items[key] = {"value": int(r) if nd == 0 else r, "unit": unit, "label": label, "source": source,
                           "shown": shown(v, unit)}
        return self.items[key]

    def count(self, key: str, n: int, what: str, unit: str = "points") -> dict[str, Any]:
        entry = self.add(key, int(n), unit, "COUNT", what)
        assert entry is not None
        return entry

    def set(self, key: str, value: Any, unit: str, source: str) -> dict[str, Any]:
        """A setting written down before any session (an edge, the gate, the interval level): ASSUMED."""
        entry = self.add(key, value, unit, "ASSUMED", source)
        assert entry is not None
        return entry

    def get(self, key: str) -> dict[str, Any] | None:
        return self.items.get(key)

    def shown(self, key: str) -> str:
        return self.items[key]["shown"]

    def as_json(self) -> dict[str, dict[str, Any]]:
        return dict(self.items)


__all__ = ["EXTRA", "LABELS", "Ledger", "LedgerError", "shown"]
