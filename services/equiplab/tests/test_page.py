"""The HTML report: every numeral is in the ledger, the colours and labels, what was not measured, no external
request. Owner: aryan."""

from __future__ import annotations

import copy
import re

import pytest

from report import check

from equiplab import page as pg


def test_every_numeral_on_every_page_is_in_the_ledger(written):
    for case in written.values():
        assert check.unsourced(case["html"], case["json"]["numbers"]) == []
        assert check.external_urls(case["html"]) == []
        assert "<script" not in case["html"]


def test_labels_and_colours(written):
    faster = written[("squash", "faster")]["html"]
    same = written[("squash", "same")]["html"]
    for page in (faster, same):
        assert "#FF8A3D" in page and "[ MOCK ]" in page and "[ ASSUMED (MOCK) ]" in page
        assert "[ PREDICTED (MOCK) ]" in page and "[ Ghost&#x27;s coaching text ]" in page
        assert 'class="mock"' in page and "Made-up sessions" in page
    # the cyan marker goes on the called kit only
    assert faster.count('stroke="#5BE7F0" stroke-width="0.8"') == 2 and "&#183; better</text>" in faster
    assert 'stroke="#5BE7F0" stroke-width="0.8"' not in same and "&#183; better</text>" not in same
    assert '<p class="eqv k-B">B is better.</p>' in faster
    assert re.search(r'<p class="eqv k-none">No difference bigger than \d+\.\d m/s\.</p>', same)


def test_says_what_was_not_measured_and_never_measures_the_kit(written):
    for (sport, _), case in written.items():
        text = check.visible_text(case["html"])
        assert "Spin" in text and "Feel and comfort" in text and "string tension" in text
        assert "Ghost never measured any of them" in text and "Noise floor" in text
        assert not re.search(r"(tension|frame|balance|stiffness)[^.]*\[ MEASURED \]", text)
        if sport == "tennis":
            assert "Speed off the racket" in text and "not the speed off the racket" in text
    sq = check.visible_text(written[("squash", "same")]["html"])
    assert "MOCK frame, strung at 25 lb (made up)" in sq
    assert written[("squash", "same")]["json"]["numbers"]["kit.A.0"]["label"] == "ASSUMED (MOCK)"


def test_a_numeral_with_no_ledger_entry_is_refused(written):
    case = written[("squash", "same")]
    sc = copy.deepcopy(case["score"])
    sc["overall"]["verdict"] = "not enough shots yet (need about 999)"
    with pytest.raises(pg.PageError, match="999"):
        pg.page(sc, case["plan"])


def test_the_ledger_labels(written):
    N = written[("tennis", "faster")]["json"]["numbers"]
    assert N["s1.pace.floor"]["label"] == "PREDICTED (MOCK)"
    assert N["s1.pace.A.value"]["label"] == "MOCK" and N["s1.pace.p"]["label"] == "MOCK"
    assert N["plan.min_d"]["label"] == "ASSUMED" and N["plan.per_kit"]["label"] == "COUNT"
    assert N["s1.pace.d"]["shown"].startswith("+")
