"""Every number the lab shows goes through one ledger, with its unit, label and source. Owner: aryan.

The ledger is report.ledger.Ledger (the session report's), so a number reads the same here as on the report, and
report.check's number check runs on the page. This package adds a few units the report has no use for:

    %                    a share, whole percent ("48%")
    percentage points    a difference of two shares ("12 percentage points")
    d                    a standardised difference, signed, two decimals ("+0.52")
    p                    a p value, three decimals ("0.029")
    blocks, min          a position in the session in blocks (one decimal), minutes (one decimal)
    stated               a number in your own kit description, shown exactly as you typed it (always ASSUMED)

shown() gives the text for any unit, so the verdict sentences in the JSON and on the page are the ledger's.
"""

from __future__ import annotations

from typing import Any

from report.ledger import Ledger as ReportLedger
from report.ledger import finite, shown_text

EXTRA = {"%": 0, "percentage points": 0, "d": 2, "p": 3, "blocks": 1, "min": 1, "stated": 2}


def shown(value: float, unit: str, text: str | None = None) -> str:
    """The text a number is shown with (report.ledger.shown_text, plus EXTRA)."""
    if unit not in EXTRA:
        return shown_text(value, unit)
    if unit == "stated" and text:
        return text
    nd = EXTRA[unit]
    v = round(float(value), nd)
    if v == 0:
        v = 0.0
    txt = f"{v:.{nd}f}"
    if unit == "%":
        return f"{txt}%"
    if unit == "d":
        return f"{v:+.{nd}f}"
    if unit == "p":
        return txt
    return f"{txt} {unit}"


class Ledger(ReportLedger):
    """report.ledger.Ledger with this package's units (module doc)."""

    def add(self, key: str, value: Any, unit: str, label: str, source: str, **extra: Any) -> dict[str, Any] | None:
        entry = super().add(key, value, unit, label, source, **extra)
        if entry is not None and unit in EXTRA:
            v = finite(value)
            assert v is not None
            nd = EXTRA[unit]
            r = round(v, nd)
            entry["value"] = int(r) if nd == 0 else r
            entry["shown"] = shown(v, unit, extra.get("text"))
        return entry


__all__ = ["EXTRA", "Ledger", "shown"]
