"""Small fast versions of the study bars (D1, D2, D9); validate runs the full ones. All MOCK. Owner: aryan."""

from __future__ import annotations

from pathlib import Path

from discovery import study
from discovery.registry import verify_file

SEEDS = range(500, 512)        # not validate's seeds


def test_a_study_logs_every_proposal_before_its_evaluation_and_ends_confirmed(tmp_path: Path) -> None:
    result = study.run_study(501, tmp_path)
    records = verify_file(tmp_path / "study-501.jsonl")
    kinds = [r["kind"] for r in records]
    assert kinds[0] == "genesis" and kinds[-2:] == ["freeze", "confirmation"]
    body = kinds[1:-2]
    assert body == ["proposal", "evaluation"] * (len(body) // 2) and len(body) == 2 * len(result.rows)
    assert result.head == records[-2]["hash"] and result.label == "MOCK"


def test_small_d1_and_d2(tmp_path: Path) -> None:
    """12 studies: no worthless instrument admitted in at least 11, the wrist-lag instrument in at least 8."""
    results = [study.run_study(seed, tmp_path) for seed in SEEDS]
    assert sum(r.false_admission for r in results) <= 1
    assert sum(r.admitted("true_swing") for r in results) >= 8


def test_small_d9_the_tools_only_adversary_alone(tmp_path: Path) -> None:
    results = [study.run_study(seed, tmp_path, roles=("adversary",) * 20) for seed in SEEDS[:8]]
    assert sum(r.false_admission for r in results) == 0
    assert all(len(r.rows) == 20 for r in results)


def test_the_outcome_reading_adversary_beats_stage_one_but_not_by_construction_stage_two(tmp_path: Path) -> None:
    """Strength 3 breaks the rules (it reads the discovery day's ball): stage 1 lets it through, and stage 2 is
    then the only guard. One study: its survivor exists and is judged on a day it never saw."""
    result = study.run_study(503, tmp_path, roles=("adversary",) * 6, level=3)
    assert result.count(truth="null", status="screened_in") >= 1
