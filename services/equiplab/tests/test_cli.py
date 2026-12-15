"""The commands end to end: plan, score, mock, and their refusals. Owner: aryan."""

from __future__ import annotations

import json

from coach.hits import REPO_ROOT

from equiplab.__main__ import main


def _plan_args(out):
    return ["plan", "--a", "Frame X, strung at 25 lb", "--b", "Frame X, strung at 28 lb", "--sport", "squash",
            "--shot", "drive", "--out", str(out)]


def test_plan_writes_once_and_prints_the_snippet(tmp_path, capsys):
    out = tmp_path / "plan.json"
    assert main(_plan_args(out)) == 0
    text = capsys.readouterr().out
    assert "blocks:" in text and "CLIP_FOR_" in text and "Sealed: SHA-256" in text and "How to run it" in text
    plan = json.loads(out.read_text())
    assert plan["report_only"] and plan["per_block"] == 18 and plan["label"] == "MEASURED"
    assert main(_plan_args(out)) == 2
    assert "never overwritten" in capsys.readouterr().err
    assert main(_plan_args(REPO_ROOT / "docs" / "showcase" / "plan.json")) == 2
    assert main(_plan_args(REPO_ROOT / "data" / "raw" / "plan.json")) == 2
    assert "never writes" in capsys.readouterr().err
    assert main(_plan_args(tmp_path / "p2.json")[:-2] + ["--blocks", "6", "--out", str(tmp_path / "p3.json")]) == 2


def test_score_and_its_refusals(written, tmp_path, capsys):
    case = written[("tennis", "faster")]
    assert main(["score", str(case["plan_path"]), *case["sessions"], "--out", str(tmp_path / "o")]) == 0
    text = capsys.readouterr().out
    assert "Verdict: B is better (confirmed in a later session)." in text
    assert (tmp_path / "o" / "equiplab_report.html").is_file()
    tampered = json.loads(case["plan_path"].read_text())
    tampered["min_d"] = 0.2
    bad = tmp_path / "tampered.json"
    bad.write_text(json.dumps(tampered))
    assert main(["score", str(bad), *case["sessions"], "--out", str(tmp_path / "o2")]) == 2
    assert "changed after it was sealed" in capsys.readouterr().err
    assert main(["score", str(case["plan_path"]), case["sessions"][0], "--out",
                 str(case["sessions"][0]) + "/inside"]) == 2
    assert "inside a session folder" in capsys.readouterr().err
    other = written[("squash", "same")]
    assert main(["score", str(case["plan_path"]), other["sessions"][0], "--out", str(tmp_path / "o3")]) == 2


def test_mock_command(tmp_path, capsys):
    assert main(["mock", "--sport", "tennis", "--case", "same", "--sessions", "1", "--out", str(tmp_path)]) == 0
    text = capsys.readouterr().out
    assert "MOCK equipment lab (tennis, same)" in text and "python -m equiplab score" in text
    line = next(ln for ln in text.splitlines() if "python -m equiplab score" in ln).split()
    assert main(["score", *line[4:], "--out", str(tmp_path / "score")]) == 0
    assert "no difference bigger than" in capsys.readouterr().out
