"""Fast versions of the self-test's checks (the full study is `python -m plantfault selftest`). Owner: aryan."""

from __future__ import annotations

from plantfault import power


def test_a_big_skill_gap_is_found_and_one_coach_is_not_split(full) -> None:
    prim, gains = full.arrays()
    big = power.pair(prim, gains, 60, 0.3, reps=60, seed=1)
    assert big["power"] >= 0.8 and big["strict_power"] >= 0.6
    null = power.pair(prim, gains, 60, 0.0, reps=60, seed=1)
    assert null["strict_pass"] <= 0.1
    assert power.one_run_same_coach(prim, gains, 60, reps=40, seed=2, boot=60) <= 0.15


def test_trials_needed_reads_the_table() -> None:
    assert power.needed({0.2: {20: 0.5, 60: 0.85, 100: 0.9}}) == {0.2: 60}
    assert power.needed({0.1: {20: 0.1, 200: 0.5}}) == {0.1: None}
