"""The command line end to end on a small MOCK session, and its exit codes. Owner: aryan."""

from __future__ import annotations

import json

from serve import io
from serve.cli import main

SMALL = ["--first", "8", "--second", "3", "--flat", "3", "--damp", "4", "--gap-s", "4", "--seed", "2"]


def test_mock_then_every_command(tmp_path, capsys):
    assert main(["mock", "--out", str(tmp_path), *SMALL, "--run"]) == 0
    folder = tmp_path / "mock_seed2"
    out = folder / "out"
    names = sorted(p.name for p in out.iterdir())
    for stem in ("calibration", "table", "reports", "landing_check"):
        assert f"{stem}.json" in names and f"{stem}.md" in names
    assert "table.csv" in names
    for p in out.glob("*.json"):
        data = json.loads(p.read_text(encoding="utf-8"))
        assert data["report_only"] is True and data["label"] == "MOCK"
    table = json.loads((out / "table.json").read_text(encoding="utf-8"))
    assert len(table["rows"]) == 14 and table["watch"]["mock"] is True
    # running again never overwrites: new names
    assert main(["table", "--labels", str(folder / "labels.jsonl"), "--pose", str(folder / "pose.json"),
                 "--out", str(out)]) == 0
    assert (out / "table_2.json").exists()
    assert main(["report", "--table", str(out / "table.json"), "--table", str(out / "table_2.json"), "--out",
                 str(out), "--n-boot", "100"]) == 0
    rep = json.loads((out / "reports_2.json").read_text(encoding="utf-8"))
    assert {m["verdict"] for m in rep["miss_finder"]["measures"]} <= {"PASS", "FAIL"}
    assert "PREDICTED" in capsys.readouterr().out


def test_exit_codes(tmp_path):
    assert main(["table", "--labels", str(tmp_path / "missing.jsonl"), "--out", str(tmp_path)]) == 2
    pts = tmp_path / "pts.json"
    pts.write_text(json.dumps({"size": [3840, 2160], "points": {"far_service_T": [1, 2], "far_service_L": [3, 4],
                                                                "far_service_R": [5, 6]}}), encoding="utf-8")
    assert main(["calibrate", "--points", str(pts), "--out", str(tmp_path)]) == 3
    assert main(["calibrate", "--points", str(pts), "--out", str(io.REPO / "data" / "raw" / "x")]) == 2
    assert main(["nonsense"]) == 2
    empty = tmp_path / "empty.jsonl"
    empty.write_text(json.dumps({"kind": "meta", "fps": 60, "size": [3840, 2160]}) + "\n", encoding="utf-8")
    assert main(["table", "--labels", str(empty), "--out", str(tmp_path)]) == 3
