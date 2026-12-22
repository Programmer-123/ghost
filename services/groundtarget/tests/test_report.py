"""The report on the MOCK session: every numeral from the ledger, pools kept apart, the planted lead found, MOCK said.
Owner: aryan."""

from __future__ import annotations

import json

import pytest
from report import check

from groundtarget import cli, io, mock
from groundtarget import report as rp


def test_every_numeral_on_the_page_is_a_ledger_entry(mock_run):
    N = mock_run["rep"]["numbers"]
    assert check.unsourced(mock_run["html"], N) == []
    for k, v in N.items():
        assert v["label"] in ("MOCK", "PREDICTED (MOCK)", "ASSUMED (MOCK)", "COUNT"), k


def test_the_page_refuses_a_numeral_with_no_entry(mock_run, monkeypatch):
    real = rp._foot

    def sneaky(rep, N):
        out = real(rep, N)
        out.insert(0, "<p>You hit 97 winners.</p>")
        return out
    monkeypatch.setattr(rp, "_foot", sneaky)
    with pytest.raises(rp.PageError, match="97"):
        cli.build(mock_run["paths"]["session"], out=mock_run["tmp"] / "out-refused")
    assert not (mock_run["tmp"] / "out-refused").exists() or not any((mock_run["tmp"] / "out-refused").rglob("*.html"))


def test_mock_banner_colours_and_no_external_request(mock_run):
    h = mock_run["html"]
    assert "[ MOCK ]" in h and "Made-up demo data" in h
    assert "#FF8A3D" in h and "#5BE7F0" in h and "background:#000" in h
    assert check.external_urls(h) == []
    assert mock_run["rep"]["report_only"] is True and mock_run["rep"]["label"] == "MOCK"


def test_measured_and_predicted_are_counted_apart(mock_run):
    rep = mock_run["rep"]
    N = rep["numbers"]
    for b in rep["blocks"]:
        k = b["key"]
        pools = {s["pool"] for s in b["shots"]}
        assert pools == {"measured", "predicted"}
        n_m = sum(1 for s in b["shots"] if s["pool"] == "measured")
        assert N[k + ".m.n"]["value"] == n_m and N[k + ".p.n"]["value"] == len(b["shots"]) - n_m
        ins = sum(1 for s in b["shots"] if s["pool"] == "measured" and s["zone"] == "in")
        assert N[k + ".m.in"]["value"] == ins == b["measured"]["in"]
        assert N[k + ".m.rate"]["label"] == "MOCK" and N[k + ".p.n"]["label"] == "COUNT"
        if k + ".p.rate" in N:
            assert N[k + ".p.rate"]["label"] == "PREDICTED (MOCK)"
        lo, hi = b["measured"]["lo"], b["measured"]["hi"]
        assert lo < b["measured"]["rate"] < hi
    assert "Counted apart, never in the share above" in mock_run["html"]


def test_only_the_wearers_shots_are_judged(mock_run):
    rows = mock.rows()
    rep = mock_run["rep"]
    wearer = sum(1 for r in rows if r["hitter"] == "wearer")
    assert rep["numbers"]["n.wearer"]["value"] == wearer == sum(len(b["shots"]) for b in rep["blocks"])
    assert rep["numbers"]["n.other"]["value"] == sum(1 for r in rows if r["hitter"] == "other")


def test_the_planted_lead_is_found_and_nothing_else_is_called(mock_run):
    blocks = {b["block"]: b for b in mock_run["rep"]["blocks"]}
    called = {b: [r["measure"] for r in blocks[b]["contrast"] if r["called"]] for b in blocks}
    assert called == {"fh-cross": ["ball_time_s"], "bh-line": [], "fh-short": []}
    text = check.visible_text(mock_run["html"])
    assert "Your in-zone shots had more time from the incoming ball's bounce to your hit" in text
    assert "A lead to try, not a proven cause" in text


def test_verdicts_follow_the_interval(mock_run):
    h = mock_run["html"]
    assert "You hit this target more often than not." in h
    assert "You missed this target more often than you hit it." in h
    assert "Too few shots yet to say whether you hit it more often than not" in h
    assert h.count("Ghost&#x27;s coaching text") + h.count("Ghost's coaching text") >= 6


def test_outputs_are_new_files_and_never_in_raw(mock_run, tmp_path):
    again = cli.build(mock_run["paths"]["session"], out=mock_run["tmp"] / "out")
    assert again["html"].name == "target_practice_2.html"
    with pytest.raises(io.UnsafePathError):
        io.out_folder(io.REPO / "data" / "raw" / "x")
    with pytest.raises(io.UnsafePathError):
        io.out_folder(io.REPO / "data" / "processed" / "sessions")
    with pytest.raises(io.GroundError, match="report_only"):
        io.write_json(tmp_path / "x.json", {"label": "MOCK"})


def test_the_command_line(tmp_path, capsys):
    assert cli.main(["report", "--mock", "--out", str(tmp_path / "o")]) == 0
    out = capsys.readouterr().out
    assert "fh-cross:" in out and "measured in the zone" in out and "predicted, counted apart" in out
    assert cli.main(["mock", "--out", str(tmp_path / "m")]) == 0
    assert cli.main(["mock", "--out", str(tmp_path / "m")]) == 2
    assert cli.main(["check", str(tmp_path / "m")]) == 0
    assert "of your shots in rallytrack's file" in capsys.readouterr().out
    assert cli.main(["report"]) == 2
    data = json.loads((tmp_path / "m" / "rallytrack_mock.json").read_text())
    data["report_only"] = False
    (tmp_path / "m" / "rallytrack_mock.json").write_text(json.dumps(data))
    assert cli.main(["report", "--config", str(tmp_path / "m"), "--out", str(tmp_path / "o2")]) == 2
