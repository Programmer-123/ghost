"""Tests for the validate command: smoke prints SMOKE only, --real's exit codes and its counts. Owner: aryan."""

from __future__ import annotations

import json
import re

from bodymesh import validate
from bodymesh.tests.helpers import fake_session


def _results(text: str) -> list[str]:
    return re.findall(r"  (PASS \(MARGINAL\)|PASS|FAIL|REPORT|NOT RUN|SMOKE) \[", text)


def test_smoke_never_says_pass_or_fail(capsys):
    assert validate.main(["--smoke"]) == 0
    out = capsys.readouterr().out
    res = _results(out)
    assert "SMOKE" in res and not any(r.startswith(("PASS", "FAIL")) for r in res)
    assert out.strip().splitlines()[-1].endswith("exit 0")


def test_real_with_no_session_is_not_run(tmp_path, capsys):
    (tmp_path / "sessions").mkdir()
    code = validate.main(["--real", "--sessions-dir", str(tmp_path / "sessions"), "--outputs-dir", str(tmp_path)])
    out = capsys.readouterr().out
    assert code == 3
    assert "0 of 0 clips have model outputs" in out and "exit 3" in out.splitlines()[-1]


def test_real_counts_clips_without_outputs(tmp_path, clips, capsys):
    sessions, outputs = fake_session(tmp_path, clips[0], with_output=False)
    assert validate.main(["--real", "--sessions-dir", str(sessions), "--outputs-dir", str(outputs)]) == 3
    assert "0 of 1 clips have model outputs" in capsys.readouterr().out


def test_real_with_an_output_compares_but_r1_needs_watch_hits(tmp_path, clips, capsys):
    sessions, outputs = fake_session(tmp_path, clips[0])
    target = tmp_path / "report.json"
    code = validate.main(["--real", "--sessions-dir", str(sessions), "--outputs-dir", str(outputs), "--json",
                          str(target)])
    out = capsys.readouterr().out
    assert code == 3
    assert "1 of 1 clips have model outputs; 1 entered" in out
    rows = {c["id"]: c for c in json.loads(target.read_text())["checks"]}
    assert rows["R1"]["result"] == "NOT RUN" and "not_a_result" in rows["R1"]["details"]
    assert re.search(r"R1 .* 0 hits with a watch", out)


def test_damaged_output_exits_2(tmp_path, clips, capsys):
    sessions, outputs = fake_session(tmp_path, clips[0])
    path = outputs / "2026-12-05-data1" / "h001.json"
    d = json.loads(path.read_text())
    d["frames"][0]["joints"][2] = None
    path.write_text(json.dumps(d))
    assert validate.main(["--real", "--sessions-dir", str(sessions), "--outputs-dir", str(outputs)]) == 2
    path.write_text("{not json")
    assert validate.main(["--real", "--sessions-dir", str(sessions), "--outputs-dir", str(outputs)]) == 2
    assert "exit 2" in capsys.readouterr().out


def test_json_path_is_checked_before_any_work(capsys):
    assert validate.main(["--synthetic", "--json", str(validate.bio.REPO_ROOT / "data" / "raw" / "x.json")]) == 2
    assert "data/raw" in capsys.readouterr().err
