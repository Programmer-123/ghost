"""The command line: exit codes, refusals and one MOCK run end to end. Owner: aryan."""

from __future__ import annotations

import json

import yaml

from deliverytrack import __main__ as cli
from deliverytrack import camera as cm
from deliverytrack import core
from deliverytrack import io as dio


def test_validate_real_is_not_run_and_exits_3(capsys):
    assert cli.main(["validate", "--real"]) == core.EXIT_NOT_RUN == 3
    out = capsys.readouterr().out
    assert "NOT RUN" in out and "C7m" in out and "G2" in out


def test_refusals_exit_2(tmp_path, capsys):
    assert cli.main(["validate", "--synthetic", "--seed-set", "-1"]) == core.EXIT_ERROR
    assert cli.main(["validate", "--synthetic", "--json", str(dio.REPO / "docs" / "showcase" / "x.json")]) == 2
    assert cli.main(["run", "--mock", "--json", str(dio.REPO / "data" / "raw" / "x.json")]) == 2
    assert cli.main(["run", "--mock", "somewhere"]) == 2
    assert cli.main(["run"]) == 2
    assert cli.main(["run", str(tmp_path / "missing")]) == 2
    (tmp_path / "s1").mkdir()
    assert cli.main(["run", str(tmp_path / "s1")]) == 2  # no pitch_clicks.yaml
    ex = cm.exact_clicks(cm.mock_camera())
    (tmp_path / "s1" / "pitch_clicks.yaml").write_text(yaml.safe_dump(
        {"source": "hand", "clicked_by": "aryan", "size": [1920, 1080],
         "points": {k: [float(v[0]), float(v[1])] for k, v in ex.points.items()}}), encoding="utf-8")
    assert cli.main(["run", str(tmp_path / "s1")]) == 2  # no clips
    err = capsys.readouterr().err
    assert "no pitch_clicks.yaml" in err and "no clips" in err


def test_run_mock_writes_report_only_mock_rows(tmp_path, capsys):
    out = tmp_path / "mock.json"
    assert cli.main(["run", "--mock", "--seed", "0", "--json", str(out)]) == core.EXIT_PASS
    body = json.loads(out.read_text())
    assert body["report_only"] is True and body["label"] == core.MOCK and body["package"] == "deliverytrack"
    assert body["rows"] and all(r["label"] == core.MOCK for r in body["rows"])
    assert any(r["pitch_x_m"] is not None for r in body["rows"])
    assert "report only" in capsys.readouterr().out
    assert cli.main(["run", "--mock", "--seed", "0", "--json", str(out)]) == 2  # never overwrites
