"""The command line: demo, check, from-hits, board, card and template, with their exit codes. Owner: aryan."""

from __future__ import annotations

import json
from pathlib import Path

from combine import cli
from combine.tests.conftest import make_run

FIXTURE = Path(__file__).resolve().parents[2] / "coach" / "tests" / "fixtures" / "mock_hits.json"


def test_drills_and_template(capsys, drills):
    assert cli.main(["drills", "--sport", "cricket"]) == 0
    out = capsys.readouterr().out
    assert "cricket.bowling_spell" in out and "squash" not in out
    assert cli.main(["template", "tennis.serve_box", "--player", "P07"]) == 0
    t = json.loads(capsys.readouterr().out)
    assert t["player"] == "P07" and t["drill"] == "tennis.serve_box" and t["label"] == "MOCK"
    assert cli.main(["template", "tennis.serve_box", "--label", "MEASURED"]) == 0
    assert json.loads(capsys.readouterr().out)["label"] == "MEASURED"
    assert cli.main(["template", "nope.drill"]) == 2


def test_check_exit_codes(tmp_path, capsys, drills):
    d = drills["squash.drive_box"]
    good, short = tmp_path / "good.json", tmp_path / "short.json"
    good.write_text(json.dumps(make_run(d)), encoding="utf-8")
    short.write_text(json.dumps(make_run(d, run=2, n=3)), encoding="utf-8")
    assert cli.main(["check", str(good)]) == 0
    assert cli.main(["check", str(good), str(short)]) == 1
    assert "does NOT count" in capsys.readouterr().out
    assert cli.main(["check", str(tmp_path / "missing.json")]) == 2


def test_from_hits_writes_a_run_and_never_overwrites(tmp_path, capsys):
    out = tmp_path / "run.json"
    args = ["from-hits", str(FIXTURE), "--player", "P00", "--run", "1", "--date", "2026-12-20",
            "--adult-checked-by", "aryan", "--out", str(out)]
    assert cli.main(args) == 0
    assert cli.main(args) == 0
    assert json.loads(out.read_text())["label"] == "MOCK" and (tmp_path / "run-2.json").exists()
    assert cli.main(args[:-2] + ["--box", "1,2,3"]) == 2
    assert "--box is" in capsys.readouterr().err


def test_demo_board_and_card(tmp_path, capsys):
    demo = tmp_path / "demo"
    assert cli.main(["demo", "--players", "24", "--out", str(demo)]) == 0
    b = json.loads((demo / "board.json").read_text())
    assert b["label"] == "MOCK" and len(b["drills"]) == 14 and b["left_out"] and b["not_shown"]
    assert "MOCK: every player" in (demo / "board.html").read_text()
    cards = sorted(demo.glob("card-*.json"))
    assert len(cards) == 3  # squash, tennis and cricket have a ready drill
    runs, consent = demo / "runs", demo / "consent"
    again = tmp_path / "again"
    assert cli.main(["board", str(runs), "--consent", str(consent), "--drill", "tennis.serve_box",
                     "--out", str(again)]) == 0
    one = json.loads((again / "board.json").read_text())
    assert [d["id"] for d in one["drills"]] == ["tennis.serve_box"]
    player = json.loads(cards[0].read_text())["player"]
    assert cli.main(["card", str(runs), "--consent", str(consent), "--player", player, "--out", str(again)]) == 0
    assert (again / f"card-{player}.html").exists()
    assert cli.main(["card", str(runs), "--player", player, "--out", str(again)]) == 2  # no consent folder given
    assert "no card for" in capsys.readouterr().err


def test_from_bowling_reads_the_real_bowling_report(tmp_path, capsys):
    """End to end on the bowling target's own MOCK session (run as a program: the combine never imports it)."""
    import subprocess
    import sys
    services = Path(__file__).resolve().parents[2]
    done = subprocess.run([sys.executable, "-m", "bowltarget", "report", "--mock", "--out", str(tmp_path / "b")],
                          cwd=services, capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr
    folder = next((tmp_path / "b").iterdir())
    out = tmp_path / "spell.json"
    args = ["from-bowling", str(folder / "target_practice.json"), str(folder / "deliveries.json"), "--block",
            "good-length", "--ball", "hard", "--player", "P00", "--run", "1", "--date", "2026-12-20",
            "--adult-checked-by", "aryan", "--out", str(out)]
    assert cli.main(args) == 0, capsys.readouterr()
    run = json.loads(out.read_text())
    hits = [r["values"]["on_target_rate"] for r in run["reps"]]
    assert len(hits) == 24 and hits.count(1) == 11 and run["label"] == "MOCK"  # the report said 11 of 23
    assert cli.main(args[:4] + ["yorkers"] + args[5:]) == 2
    assert "not the combine's zone" in capsys.readouterr().err
