"""The report end to end on the MOCK match: the files, the ledger check, the findings and the refusals.
Owner: aryan."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from report import check

from tactics import page
from tactics.cli import main, report

from .test_features import sv_folder


@pytest.fixture(scope="module")
def made(mock_files):
    return report(str(mock_files["rt"]), str(mock_files["points"]))


def test_mock_command_writes_both_files_and_never_overwrites(tmp_path, capsys):
    assert main(["mock", "--out", str(tmp_path)]) == 0
    assert (tmp_path / "rallytrack_mock.json").is_file() and (tmp_path / "points.yaml").is_file()
    assert main(["mock", "--out", str(tmp_path)]) == 0
    assert (tmp_path / "rallytrack_mock_2.json").is_file() and (tmp_path / "points_2.yaml").is_file()
    data = json.loads((tmp_path / "rallytrack_mock.json").read_text(encoding="utf-8"))
    assert data["report_only"] is True and {r["label"] for r in data["rows"]} == {"MOCK"}
    assert "MOCK" in (tmp_path / "points.yaml").read_text(encoding="utf-8")


def test_report_command(tmp_path, capsys, mock_files):
    code = main(["report", "--rallytrack", str(mock_files["rt"]), "--points", str(mock_files["points"]), "--out",
                 str(tmp_path)])
    assert code == 0
    out = capsys.readouterr().out
    assert "MOCK" in out and "called" in out
    html = (tmp_path / "tactics_report.html").read_text(encoding="utf-8")
    js = json.loads((tmp_path / "tactics_report.json").read_text(encoding="utf-8"))
    assert js["report_only"] is True and js["mock"] is True
    assert check.unsourced(html, js["numbers"]) == []


def test_every_numeral_is_in_the_ledger_and_the_page_is_self_contained(made):
    rep, html = made
    assert check.unsourced(html, rep["numbers"]) == []
    assert check.external_urls(html) == []
    assert "[ MOCK ]" in html and "#FF8A3D" in html and "#5BE7F0" in html
    assert "page 2" in html and 'class="sheet p2"' in html
    assert all(e["label"] in ("COUNT", "MOCK", "PREDICTED (MOCK)", "ASSUMED") for e in rep["numbers"].values())


def test_the_planted_pattern_is_the_best_and_findings_are_said_of_this_set(made):
    rep, html = made
    b = rep["best"][0]
    assert (b["family"], b["cat"], b["cls"]) == ("last_combo", "cross deep", "MOCK") and b["called"]
    assert b["cmp"]["passes_gate"] and b["q"] <= 0.05
    fs = page.findings(rep, rep["numbers"])
    assert 2 <= len(fs) <= 3
    for f in fs:
        t = check.visible_text(f)
        assert t.startswith(page.OPENERS) and re.search(r"\d+\s+of\s+\d+", t)
    assert "Benjamini-Hochberg" in html


def test_nothing_below_the_gate_is_ever_called(made):
    rep, _ = made
    for s in rep["sources"]:
        for g in s["groups"] + s["pp"] + [s["pressure"]]:
            if g["called"]:
                assert g["cmp"]["passes_gate"] and g["q"] <= 0.05
            if not g["cmp"]["passes_gate"]:
                assert not g["called"]


def test_the_screen_blocks_technique_and_promises():
    for bad in ("In this set, keep your wrist firm: 3 of 4 points.", "In this set you will win 3 of 4 points.",
                "In this set, change your grip on 3 of 4 points.", "Cross-court won 3 of 4 points."):
        with pytest.raises(page.PageError):
            page.screen(bad)
    assert page.screen("In this set, cross-court won 3 of 4 points.")


def test_a_numeral_without_a_ledger_entry_refuses_the_page(made, monkeypatch):
    rep, _ = made
    monkeypatch.setattr(page, "_foot", lambda r: ["<footer><p>Seen 1234 times.</p></footer>"])
    with pytest.raises(page.PageError, match="1234"):
        page.page({k: v for k, v in rep.items() if k != "numbers"})


def test_with_a_svimport_folder_it_is_a_section_of_its_own(tmp_path, mock_files):
    rep, html = report(str(mock_files["rt"]), str(mock_files["points"]), str(sv_folder(tmp_path)))
    names = [s["name"] for s in rep["sources"]]
    assert names == ["rallytrack", "svimport"]
    sv = rep["sources"][1]
    assert {g["cls"] for g in sv["groups"]} == {"IMPORTED (MOCK)"}
    assert "SwingVision import" in html and check.unsourced(html, rep["numbers"]) == []


def test_refusals(tmp_path, capsys, mock_files):
    rt, pts = str(mock_files["rt"]), str(mock_files["points"])
    showcase = Path(__file__).resolve().parents[3] / "docs" / "showcase" / "x"
    assert main(["report", "--rallytrack", rt, "--points", pts, "--out", str(showcase)]) == 2
    assert "never writes under docs/showcase" in capsys.readouterr().err
    real = tmp_path / "real.yaml"
    real.write_text(Path(pts).read_text(encoding="utf-8").replace("mock: true", "mock: false"), encoding="utf-8")
    assert main(["report", "--rallytrack", rt, "--points", str(real), "--out", str(tmp_path)]) == 2
    assert "both be MOCK" in capsys.readouterr().err
    assert main(["report", "--rallytrack", str(tmp_path / "none.json"), "--points", pts, "--out",
                 str(tmp_path)]) == 2
