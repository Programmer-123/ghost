"""Every number the cricket reports show goes through one ledger, with its unit, label and source. Owner: aryan.

The ledger is report.ledger.Ledger (the session report's, as equiplab uses it), so report.check's number check
runs on the page. This package adds the units cricket needs:

    %           a share, whole percent ("48%")
    d           a standardised difference, signed, two decimals ("+0.52")
    k           the shot gate's constant, one decimal ("15.7")
    overs       whole overs ("5 overs", "1 over"); a part over is given in balls
    deliveries  whole deliveries ("30 deliveries")
    days        whole days ("4 days")
    years       an age as the player typed it ("15 years")
    runs        whole runs ("3 runs")
    runs/ball   runs per delivery, two decimals ("1.25 runs a ball")
    g           a shock peak, one decimal ("9.4 g")
    km/h        a typed machine speed, whole ("110 km/h")
"""

from __future__ import annotations

from typing import Any

from report.ledger import Ledger as ReportLedger
from report.ledger import finite, shown_text

EXTRA = {"%": 0, "d": 2, "k": 1, "overs": 0, "deliveries": 0, "days": 0, "years": 0, "runs": 0, "runs/ball": 2,
         "g": 1, "km/h": 0}
WORDS = {"overs": "over", "deliveries": "delivery", "days": "day", "years": "year", "runs": "run"}


def shown(value: float, unit: str) -> str:
    """The text a number is shown with (report.ledger.shown_text, plus EXTRA)."""
    if unit not in EXTRA:
        return shown_text(value, unit)
    nd = EXTRA[unit]
    v = round(float(value), nd)
    if v == 0:
        v = 0.0
    txt = f"{v:.{nd}f}"
    if unit == "%":
        return f"{txt}%"
    if unit == "d":
        return f"{v:+.{nd}f}"
    if unit == "k":
        return txt
    if unit == "runs/ball":
        return f"{txt} runs a ball"
    if unit in WORDS:
        return f"{txt} {WORDS[unit] if int(v) == 1 else unit}"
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
            entry["shown"] = shown(v, unit)
        return entry

    def set(self, key: str, value: Any, unit: str, source: str) -> dict[str, Any] | None:
        """A setting written down before any session (a gate, a zone edge, a threshold): ASSUMED."""
        return self.add(key, value, unit, "ASSUMED", source)


__all__ = ["EXTRA", "Ledger", "shown"]
