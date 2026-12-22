"""The number ledger guard: imported numbers are never MEASURED, and every numeral in a finding or on the page
is a ledger entry's shown text. Owner: aryan."""

from __future__ import annotations

import pytest

from report import check

from svimport import insights, page
from svimport.numbers import Ledger, LedgerError, shown


def test_imported_labels_and_never_measured():
    L = Ledger(mock=False)
    assert L.data_label() == "IMPORTED"
    L.add("a", 44.704, "m/s", "IMPORTED", "a speed")
    assert L.shown("a") == "44.7 m/s"
    with pytest.raises(LedgerError, match="never MEASURED"):
        L.add("b", 1.0, "m/s", "MEASURED", "no")
    with pytest.raises(LedgerError):
        L.add("c", 1.0, "m/s", "GUESSED", "no")
    with pytest.raises(LedgerError, match="twice"):
        L.add("a", 1.0, "m/s", "IMPORTED", "again")
    assert L.add("nan", float("nan"), "m/s", "IMPORTED", "skipped") is None
    assert Ledger(mock=True).data_label() == "IMPORTED (MOCK)"


def test_units():
    assert shown(48.4, "%") == "48%" and shown(12.4, "percentage points") == "12 percentage points"
    assert shown(-0.123, "d") == "-0.12" and shown(15.7, "k") == "15.7" and shown(0.004, "d") == "+0.00"


def test_findings_and_page_hold_only_ledger_numbers(imported):
    res = insights.analyse(imported.shots, imported.points, imported.meta)
    text, N = page.page(res, imported.meta, imported.shots)
    assert check.unsourced(text, N) == []
    for f in res["findings"]:
        assert check.unsourced(f["text"], N, is_html=False) == []
    assert all(e["label"] != "MEASURED" for e in N.values())
    assert {e["label"] for e in N.values()} <= {"IMPORTED (MOCK)", "ASSUMED", "COUNT"}
    assert 'class="mock"' in text and "Report only" in text
    assert check.external_urls(text) == []


def test_a_numeral_with_no_entry_stops_the_page(imported, monkeypatch):
    res = insights.analyse(imported.shots, imported.points, imported.meta)
    res["findings"].append({"kind": "called", "text": "You hit 999 winners."})
    with pytest.raises(page.PageError, match="999"):
        page.page(res, imported.meta, imported.shots)


def test_a_finding_with_no_entry_is_refused(imported, monkeypatch):
    real = insights._fh_bh

    def bad(L, mine, res, F, dl):
        real(L, mine, res, F, dl)
        F.append({"kind": "called", "text": "Your forehand is 12.3 m/s faster."})

    monkeypatch.setattr(insights, "_fh_bh", bad)
    with pytest.raises(insights.FindingError, match="12.3"):
        insights.analyse(imported.shots, imported.points, imported.meta)
