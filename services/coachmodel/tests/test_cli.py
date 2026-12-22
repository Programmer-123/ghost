"""The command line in tmp_path: simulate, a tiny bake-off, the results file, validate's results rows, guards.
Owner: aryan."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from coachmodel import bakeoff, io
from coachmodel import params as P
from coachmodel import validate as V
from coachmodel.__main__ import main


def test_simulate_writes_a_mock_report(tmp_path: Path, capsys) -> None:
    out = tmp_path / "sim.json"
    assert main(["simulate", "--pack", "net_serve", "--players", "2", "--seed", "3", "--json", str(out)]) == 0
    rep = json.loads(out.read_text())
    assert rep["label"] == "MOCK" and rep["report_only"] is True and len(rep["players"]) == 2
    assert "MOCK" in capsys.readouterr().out


def test_tiny_bakeoff_writes_labelled_results(tmp_path: Path) -> None:
    res = bakeoff.run("tiny", 7, out=tmp_path, json_path=str(tmp_path / "copy.json"), procs=1, log=lambda s: None,
                      use_net=False)
    path = next(tmp_path.glob("bakeoff-tiny-seed7-*/results.json"))
    on_disk = json.loads(path.read_text())
    assert on_disk["label"] == "MOCK" and on_disk["report_only"] is True and res["seed"] == 7
    assert {b["status"] for b in on_disk["bars"]} == {"SKIPPED"}
    assert {r["method"] for r in on_disk["loop"]} >= {"ORACLE", "M0_textbook_tested", "B6_trees", "B1N_norm_untested"}
    assert {r["regime"] for r in on_disk["prediction"]} == {"none", "specialist", "generalist"}
    rows = V.check_results(str(path))
    assert rows and all(r["status"] == "REPORT" for r in rows)
    assert json.loads((tmp_path / "copy.json").read_text())["report_only"] is True


def test_cli_refuses_bad_requests(tmp_path: Path, capsys) -> None:
    assert main(["bakeoff"]) == 2
    assert main(["card", "--pack", "wall_drive", "--player-seed", "1", "--weights", str(tmp_path)]) == 2
    assert main(["tabpfn-check"]) == 0
    assert "NOT RUN" in capsys.readouterr().out
    assert V.main([]) == 2


def test_reports_never_go_into_raw_data_or_the_trials() -> None:
    for where in (io.RAW_DIR / "x.json", io.PROCESSED_DIR / ("tri" + "als") / "x.json"):
        with pytest.raises(P.CoachModelError):
            io.out_path(where)
