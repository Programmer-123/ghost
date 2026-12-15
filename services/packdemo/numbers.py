"""Every number the pack reports show goes through one ledger, with its unit, label and source. Owner: aryan.

The ledger is report.ledger.Ledger (the session report's, as cricketpack and equiplab use it), so report.check's
number check runs on the page. This package adds the units its two packs need:

    %          a share, whole percent ("48%")
    d          a standardised difference, signed, two decimals ("+0.52")
    k          the shot gate's constant, one decimal ("15.7")
    of reach   a fraction of standing reach, two decimals ("1.12 of reach")
    m/s^2      an acceleration, two decimals ("9.81 m/s^2")
    Hz         a sample rate, whole ("100 Hz")
    coef       a pure number such as a drag coefficient, two decimals ("0.42")
    strikes, forehands, overheads, swings, punches, jabs, crosses, rounds, years
               whole counts with the word ("1 forehand", "60 forehands")
    mm         a length on a face or a mark, whole ("8 mm"); spec mm two decimals ("42.67 mm")
    g          a mass, two decimals ("45.93 g")
    rpm, N     whole ("6000 rpm", "1500 N")
    in order   golf's peak order, one decimal ("3.5 in order", of 4)
    ratio      a tempo ratio, one decimal against 1 ("3.0:1")

A pack's long unit words map to a short ledger unit (UNIT): "ms before impact" is shown in ms.
"""

from __future__ import annotations

from typing import Any

from report.ledger import Ledger as ReportLedger
from report.ledger import finite, shown_text

EXTRA = {"%": 0, "d": 2, "k": 1, "coef": 2, "of reach": 2, "m/s^2": 2, "Hz": 0, "strikes": 0, "forehands": 0,
         "overheads": 0, "years": 0, "swings": 0, "punches": 0, "jabs": 0, "crosses": 0, "rounds": 0, "mm": 0,
         "spec mm": 2, "g": 2, "rpm": 0, "N": 0, "in order": 1, "ratio": 1}
WORDS = {"strikes": "strike", "forehands": "forehand", "overheads": "overhead", "years": "year", "swings": "swing",
         "punches": "punch", "jabs": "jab", "crosses": "cross", "rounds": "round"}
UNIT = {"ms before impact": "ms", "ms before the bounce": "ms", "fraction of standing reach": "of reach",
        "order": "in order"}
SHOWN = {"spec mm": "mm"}


def unit_of(pack_unit: str) -> str:
    """The ledger unit for a pack measure's unit."""
    return UNIT.get(pack_unit, pack_unit)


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
    if unit in ("k", "coef"):
        return txt
    if unit in WORDS:
        return f"{txt} {WORDS[unit] if int(v) == 1 else unit}"
    if unit == "ratio":
        return f"{txt}:1"
    return f"{txt} {SHOWN.get(unit, unit)}"


class Ledger(ReportLedger):
    """report.ledger.Ledger with this package's units (module doc)."""

    def add(self, key: str, value: Any, unit: str, label: str, source: str, **extra: Any) -> dict[str, Any] | None:
        entry = super().add(key, value, unit_of(unit), label, source, **extra)
        u = unit_of(unit)
        if entry is not None and u in EXTRA:
            v = finite(value)
            assert v is not None
            nd = EXTRA[u]
            r = round(v, nd)
            entry["value"] = int(r) if nd == 0 else r
            entry["shown"] = shown(v, u)
        return entry

    def set(self, key: str, value: Any, unit: str, source: str) -> dict[str, Any] | None:
        """A setting written down before any session (a gate, a zone edge, a coefficient): ASSUMED."""
        return self.add(key, value, unit, "ASSUMED", source)


__all__ = ["EXTRA", "Ledger", "SHOWN", "UNIT", "shown", "unit_of"]
