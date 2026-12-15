"""The commands: read writes the tables, insights the page, and both refuse what they should. Owner: aryan."""

from __future__ import annotations

import json

from coach.hits import REPO_ROOT

from svimport.__main__ import main
from svimport.tests.conftest import write_csv_export

HEAD = ["Point", "Shot", "Player", "Type", "Stroke", "Result", "Video Time", "Hit Side", "Hit Zone", "Spin",
        "Speed (KM/H)", "Bounce (x)", "Bounce (y)"]


def _rows():
    out = []
    for i in range(30):
        out.append([i + 1, 1, "Me", "first_serve", "Serve", "In" if i % 4 else "Out", 10.0 + 5 * i, "near",
                    "deuce" if i % 2 == 0 else "ad", "Flat", 160 + i, -2.0 if i % 2 == 0 else 2.0, 16.5])
        out.append([i + 1, 2, "Them", "first_return", "Forehand", "In", 11.0 + 5 * i, "far", "deuce", "Topspin",
                    100, 1.0, 4.0])
    return out


def test_read_then_insights_on_a_csv_export_without_points(tmp_path, capsys):
    p = write_csv_export(tmp_path / "shots-export.csv", HEAD, _rows())
    out = tmp_path / "out"
    assert main(["read", str(p), "--player", "P07", "--sv-player", "Me", "--out", str(out)]) == 0
    assert {f.name for f in out.iterdir()} == {"shots.csv", "bounces.csv", "svimport_meta.json"}
    meta = json.loads((out / "svimport_meta.json").read_text())
    assert meta["label"] == "IMPORTED" and not meta["mock"] and meta["counts"]["points"] == 0
    assert main(["insights", str(out / "shots.csv")]) == 0
    doc = json.loads((out / "insights.json").read_text())
    assert doc["label"] == "IMPORTED" and any(f["kind"] == "absent" for f in doc["findings"])
    html = (out / "svimport_report.html").read_text()
    assert 'class="mock"' not in html and "Not in this export" in html


def test_never_writes_under_raw_or_showcase(tmp_path, capsys):
    p = write_csv_export(tmp_path / "e.csv", HEAD, _rows())
    for bad in (REPO_ROOT / "data" / "raw" / "x", REPO_ROOT / "docs" / "showcase"):
        assert main(["read", str(p), "--player", "P00", "--sv-player", "Me", "--out", str(bad)]) == 2
    assert "never writes under" in capsys.readouterr().err


def test_refusals_exit_2(tmp_path, capsys):
    assert main(["read", str(tmp_path / "missing.csv"), "--player", "P00", "--out", str(tmp_path / "o")]) == 2
    (tmp_path / "e.txt").write_text("x")
    assert main(["read", str(tmp_path / "e.txt"), "--player", "P00", "--out", str(tmp_path / "o")]) == 2
    assert main(["insights", str(tmp_path / "nothing" / "shots.csv")]) == 2
    err = capsys.readouterr().err
    assert "no such file" in err and ".csv or .xlsx" in err and "svimport_meta.json" in err
