"""The three commands end to end on MOCK hit tables, and their refusals. Owner: aryan."""

from __future__ import annotations

import json

import pytest

from fixpolicy import experiment
from fixpolicy.__main__ import main
from fixpolicy.tests.helpers import ab_rows, pace_rows, write_table


def test_pick_on_the_coach_mock_table(tmp_path, capsys):
    assert main(["pick", "mock", "--out", str(tmp_path)]) == 0
    text = capsys.readouterr().out
    assert "Data: MOCK" in text and "Nothing is advised yet" in text and "not enough shots yet" in text
    out = json.loads((tmp_path / "fixpolicy.json").read_text())
    assert out["schema"] == "ghost-fixpolicy-v1" and out["report_only"] and out["mock"]
    assert out["decision"]["kind"] == "none" and out["plain"] in text
    assert {r["kind"] for r in out["rules_table"]} == {"shared rule", "style"}


def test_pick_refuses_the_same_session_twice_and_writing_into_docs(tmp_path, capsys):
    assert main(["pick", "mock", "--also", "mock", "--out", str(tmp_path)]) == 2
    from coach.hits import REPO_ROOT
    assert main(["pick", "mock", "--out", str(REPO_ROOT / "docs" / "showcase" / "x")]) == 2
    assert "never writes" in capsys.readouterr().err


def test_pick_pools_sessions(tmp_path, capsys):
    a = write_table(tmp_path / "a.json", "mock-2026-12-01-a", pace_rows(40, 1))
    b = write_table(tmp_path / "b.json", "mock-2026-12-02-b", pace_rows(40, 2))
    assert main(["pick", str(a), "--also", str(b), "--level", "advanced", "--out", str(tmp_path / "o")]) == 0
    out = json.loads((tmp_path / "o" / "fixpolicy.json").read_text())
    assert out["sessions"] == ["mock-2026-12-01-a", "mock-2026-12-02-b"] and out["n_drives"] == 80


def _plan(tmp_path, capsys) -> tuple[dict, str]:
    src = write_table(tmp_path / "src.json", "mock-2026-12-01-sim", pace_rows(200, 3))
    assert main(["experiment", "--goal", "pace", str(src), "--out", str(tmp_path / "p")]) == 0
    text = capsys.readouterr().out
    plan = json.loads((tmp_path / "p" / "experiment_plan.json").read_text())
    return plan, text


def test_experiment_proposes_from_own_range_and_writes_a_sealed_plan(tmp_path, capsys):
    plan, text = _plan(tmp_path, capsys)
    t = plan["tweak"]
    assert t["column"] == "heading_change_deg" and t["up"] and "bigger backswing" in t["words"]
    assert t["own_p10"] <= t["target"] <= t["own_p90"] and t["change"] > 0
    arms = [b["arm"] for b in plan["blocks"]]
    assert arms.count("A") == arms.count("B") == 4 and all(arms[i] != arms[i + 1] for i in range(7))
    assert all(b["drives"] == 15 for b in plan["blocks"]) and plan["rule"]["alpha"] == 0.05
    assert not plan["feasible"]["asked"] and "A/B plan" in text and "Data: MOCK" in text
    experiment.check_plan(plan)


def test_experiment_score_beats_chance_then_confirms_and_refuses_bad_inputs(tmp_path, capsys):
    plan, _ = _plan(tmp_path, capsys)
    pp = tmp_path / "p" / "experiment_plan.json"
    ab1 = write_table(tmp_path / "ab1.json", "mock-2026-12-08-ab", ab_rows(plan, 4, 3.0))
    assert main(["experiment-score", "--plan", str(pp), str(ab1), "--out", str(tmp_path / "s1")]) == 0
    s1 = json.loads((tmp_path / "s1" / "experiment_score.json").read_text())
    assert s1["passed"] and s1["verdict"].startswith("beat chance") and s1["permutations"] == 70
    assert s1["change_made_right_way"] and s1["coach_beats"]
    ab2 = write_table(tmp_path / "ab2.json", "mock-2026-12-15-ab", ab_rows(plan, 5, 3.0))
    assert main(["experiment-score", "--plan", str(pp), str(ab2), "--earlier",
                 str(tmp_path / "s1" / "experiment_score.json"), "--out", str(tmp_path / "s2")]) == 0
    s2 = json.loads((tmp_path / "s2" / "experiment_score.json").read_text())
    assert s2["verdict"].startswith("confirmed")
    # no effect: does not beat chance
    ab3 = write_table(tmp_path / "ab3.json", "mock-2026-12-09-ab", ab_rows(plan, 6, 0.0))
    assert main(["experiment-score", "--plan", str(pp), str(ab3), "--out", str(tmp_path / "s3")]) == 0
    s3 = json.loads((tmp_path / "s3" / "experiment_score.json").read_text())
    assert s3["passed"] is False or s3["p"] > 0.01
    # the earlier score must be from an earlier session
    assert main(["experiment-score", "--plan", str(pp), str(ab1), "--earlier",
                 str(tmp_path / "s2" / "experiment_score.json"), "--out", str(tmp_path / "s4")]) == 2
    # scoring the session the plan came from, or a changed plan, is refused
    assert main(["experiment-score", "--plan", str(pp), str(tmp_path / "src.json"), "--out", str(tmp_path / "x")]) == 2
    bad = dict(plan, goal="margin")
    (tmp_path / "bad.json").write_text(json.dumps(bad))
    assert main(["experiment-score", "--plan", str(tmp_path / "bad.json"), str(ab1), "--out", str(tmp_path / "y")]) == 2
    assert "changed after it was sealed" in capsys.readouterr().err


def test_experiment_score_with_too_few_blocks_cannot_score_yet(tmp_path, capsys):
    plan, _ = _plan(tmp_path, capsys)
    rows = [r for r in ab_rows(plan, 7, 3.0) if r["block"] not in ("A4", "B4")]
    ab = write_table(tmp_path / "ab.json", "mock-2026-12-08-ab", rows)
    assert main(["experiment-score", "--plan", str(tmp_path / "p" / "experiment_plan.json"), str(ab),
                 "--out", str(tmp_path / "s")]) == 0
    assert "cannot score yet" in capsys.readouterr().out


def test_depth_without_bounces_is_refused(capsys):
    assert main(["experiment", "--goal", "depth", "mock"]) == 2
    assert "no first bounce is measured" in capsys.readouterr().err


@pytest.mark.parametrize("goal", ["pace", "margin", "timing"])
def test_experiment_runs_for_each_goal_on_the_mock_table(tmp_path, goal):
    assert main(["experiment", "--goal", goal, "mock", "--out", str(tmp_path)]) == 0
    assert (tmp_path / "experiment_tweaks.json").is_file()
