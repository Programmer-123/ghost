"""The command line and the page: mock then report writes a MOCK page and json, every numeral on the page is in
its ledger, the page refuses an unsourced number or a forbidden sentence, and nothing is overwritten.
Owner: aryan."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from report import check

from cricketpack import cli, page, packs
from cricketpack.io import REPO, CricketError, check_out, write_new

from cricketpack.tests.conftest import write


def run(tmp_path: Path, sport: str, *extra: str) -> tuple[str, dict]:
    out = tmp_path / sport
    assert cli.main(["mock", "--sport", sport, "--out", str(out)]) == 0
    assert cli.main(["report", str(out / "session.json"), "--out", str(out), *extra]) == 0
    return (out / "cricket_report.html").read_text(encoding="utf-8"), json.loads(
        (out / "cricket_report.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("sport", ["bowling", "batting"])
def test_mock_then_report(tmp_path: Path, sport: str, tp_file: Path) -> None:
    html, js = run(tmp_path, sport, *(["--bowltarget", str(tp_file)] if sport == "bowling" else []))
    assert js["report_only"] is True and js["mock"] is True and js["label"] == "MOCK"
    assert "[ MOCK ]" in html and "Report only" in html
    assert check.unsourced(html, js["numbers"]) == []
    assert check.external_urls(html) == []
    assert "#FF8A3D" in html and "#5BE7F0" in html and "background:#000" in html
    for ent in js["numbers"].values():
        assert ent["label"] in ("MOCK", "ASSUMED", "COUNT")


def test_the_bowling_page_says_hard_stop_and_no_verdict(tmp_path: Path, tp_file: Path) -> None:
    html, js = run(tmp_path, "bowling", "--bowltarget", str(tp_file))
    text = check.visible_text(html)
    assert "Hard stop." in text and "NO VERDICT" in text and "NOT MEASURED" in text
    assert "17 of 33" in re.sub(r"\s+", " ", text)
    bowl = packs.pack("bowling")
    from strike.kernel.guards import screen
    assert not screen(text, bowl).blocked  # the whole visible page passes the forbidden-advice check


def test_the_batting_page_has_the_helmet_reminder_and_the_called_gap(tmp_path: Path) -> None:
    html, js = run(tmp_path, "batting")
    text = re.sub(r"\s+", " ", check.visible_text(html))
    assert "Helmet with a faceguard" in text and "passes the shot gate" in text
    assert "Feed matching" in text and "Throw-downs" in text
    from strike.kernel.guards import screen
    assert not screen(text, packs.pack("batting")).blocked


def test_the_page_refuses_an_unsourced_number_or_a_forbidden_sentence(bowl, monkeypatch) -> None:
    from cricketpack import bowling
    p = packs.pack("bowling")
    rep = bowling.analyse(json.loads(json.dumps(bowl)), p)
    real = page.consistency_section
    monkeypatch.setattr(page, "consistency_section", lambda r, N: real(r, N) + "<p>99 overs</p>")
    with pytest.raises(page.PageError):
        page.bowling_page(rep, p)
    monkeypatch.setattr(page, "consistency_section", real)
    page.bowling_page(rep, p)
    monkeypatch.setitem(rep["legality"], "statement", "That action is illegal.")
    with pytest.raises(packs.AdviceBlocked):
        page.bowling_page(rep, p)


def test_nothing_is_overwritten_and_protected_folders_are_refused(tmp_path: Path, bowl) -> None:
    f = write_new(tmp_path / "a.txt", "one")
    with pytest.raises(CricketError):
        write_new(f, "two")
    for bad in ("data/raw/x", "data/processed/trials/x", "docs/showcase/x", "data/processed/sessions/x"):
        with pytest.raises(CricketError):
            check_out(REPO / bad)
    s = write(tmp_path, bowl)
    assert cli.main(["report", str(s), "--out", str(tmp_path / "o")]) == 0
    assert cli.main(["report", str(s), "--out", str(tmp_path / "o")]) == 0
    assert (tmp_path / "o" / "cricket_report_2.html").is_file()
    assert cli.main(["report", str(tmp_path / "missing.json"), "--out", str(tmp_path / "o")]) == 2
