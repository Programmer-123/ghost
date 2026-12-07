"""The gate: nothing is evaluated unless logged (D7), duplicates cost nothing, stage 2 only after the freeze.

All data MOCK. Owner: aryan.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from discovery import simulate
from discovery.errors import DataError, NotLoggedError, RegistryError
from discovery.gate import COURT_MIN_HITS, Gate, close_without_survivors, confirm, court_verdict, usable_hits
from discovery.registry import Ticket
from discovery.tests.conftest import Setup


def test_the_evaluator_refuses_anything_that_is_not_a_logged_ticket(setup: Setup) -> None:
    made = setup.scripted("true_swing")
    ins = made.instrument
    for bad in (ins, ins.code, ins.as_record(), Ticket(1, 1, "0" * 64, ins.code_hash), None):
        with pytest.raises(NotLoggedError):
            setup.gate.evaluate(bad)  # type: ignore[arg-type]
    assert len(setup.registry.records) == 1 and not setup.registry.evaluations()


def test_a_proposal_is_written_before_its_evaluation_and_the_code_comes_from_the_file(setup: Setup) -> None:
    made = setup.scripted("true_swing")
    seen: list[int] = []
    real_run = setup.runner.run

    def spy(code: str, day):  # the moment the gate runs code, the proposal must already be on disk
        on_disk = setup.registry.path.read_text(encoding="utf-8").count('"kind":"proposal"')
        seen.append(on_disk)
        assert code == made.instrument.code
        return real_run(code, day)

    setup.runner.run = spy  # type: ignore[method-assign]
    ticket = setup.registry.propose(made.instrument, "test")
    verdict = setup.gate.evaluate(ticket)
    assert seen == [1]
    kinds = [r["kind"] for r in setup.registry.records]
    assert kinds == ["genesis", "proposal", "evaluation"]
    assert set(verdict.public()) == {"proposal", "status", "reason"}
    with pytest.raises(RegistryError, match="already"):
        setup.gate.evaluate(ticket)


def test_the_true_instrument_is_screened_in_and_the_record_keeps_its_numbers(setup: Setup) -> None:
    assert setup.propose("true_swing")["status"] == "screened_in"
    ev = setup.registry.evaluations()[1]
    assert ev["tested"] and ev["test_index"] == 1 and ev["p_value"] <= ev["level"] and ev["direction"] == 1
    assert ev["label"] == "MOCK" and ev["report_only"] is True and len(ev["values"]) == setup.day.n


def test_duplicates_and_failures_are_refused_before_any_test_is_spent(setup: Setup) -> None:
    first = setup.propose("noise_skeleton")
    level_after_one = setup.gate.next_level()
    assert setup.propose("exact_duplicate")["status"] == "refused_duplicate"
    assert setup.propose("near_feature")["status"] == "refused_duplicate"           # the elbow angle again
    assert setup.propose("near_watch")["status"] == "refused_duplicate"             # the roll rate again
    assert setup.propose("block_proxy_constant")["status"] == "failed"             # only tells blocks apart
    tested = [ev for ev in setup.registry.evaluations().values() if ev.get("tested")]
    assert first["status"] in ("screened_in", "screened_out") and len(tested) == 1
    assert setup.gate.next_level() == level_after_one


def test_a_noisy_block_proxy_and_noise_are_screened_out(setup: Setup) -> None:
    assert setup.propose("block_proxy_noisy")["status"] == "screened_out"
    assert setup.propose("noise_sound")["status"] == "screened_out"
    assert setup.propose("noise_watch")["status"] == "screened_out"


def test_the_gate_replays_its_stream_from_the_registry(setup: Setup) -> None:
    setup.propose("true_swing")
    setup.propose("noise_skeleton")
    again = Gate(setup.registry, setup.day, setup.outcomes, setup.runner)
    assert again.next_level() == setup.gate.next_level()
    assert again.next_level() > setup.gate.rule.level(3, [])       # a rejection earned wealth back


def test_stage_one_uses_one_day_only(setup: Setup) -> None:
    other, outcomes = simulate.simulate_day(99, 1, simulate.SimConfig(per_block=4))
    with pytest.raises(DataError, match="one day only"):
        Gate(setup.registry, other, outcomes, setup.runner)


def test_stage_two_only_after_the_freeze_on_another_day_and_once(setup: Setup) -> None:
    setup.propose("true_swing")
    setup.propose("noise_sound")
    day2, out2 = simulate.simulate_day(7, 2)
    with pytest.raises(RegistryError, match="freeze"):
        confirm(setup.registry, day2, out2, setup.runner)
    setup.registry.freeze()
    with pytest.raises(DataError, match="discovery day"):
        confirm(setup.registry, setup.day, setup.outcomes, setup.runner)
    payload = confirm(setup.registry, day2, out2, setup.runner)
    assert payload["admitted"] == [1] and payload["label"] == "MOCK" and payload["report_only"] is True
    assert payload["verdict"] == "admitted" and payload["results"][0]["verdict"] == "admitted"
    assert payload["usable_hits"]["minimum"] == COURT_MIN_HITS
    row = payload["results"][0]
    assert row["direction"] == 1 and row["p_value"] <= row["holm_bar"] == pytest.approx(0.05)
    with pytest.raises(RegistryError, match="once"):
        confirm(setup.registry, day2, out2, setup.runner)


def test_without_survivors_the_confirmation_day_is_never_read(tmp_path: Path) -> None:
    s = Setup(tmp_path)
    s.propose("noise_sound")
    with pytest.raises(RegistryError, match="freeze"):
        close_without_survivors(s.registry, "day2")
    s.registry.freeze()
    payload = close_without_survivors(s.registry, "day2")
    assert payload["admitted"] == [] and "not read" in payload["note"]
    assert payload["verdict"] == "not admitted" and payload["usable_hits"]["confirmation"] is None


def test_one_rule_counts_usable_hits_and_a_survivor_with_no_count_is_zero() -> None:
    evals = [{"kind": "evaluation", "tested": True, "status": "screened_in", "n_rows": 150},
             {"kind": "evaluation", "tested": True, "status": "screened_in", "n_rows": 140},
             {"kind": "evaluation", "tested": True, "status": "screened_out", "n_rows": 20},
             {"kind": "evaluation", "tested": False, "status": "failed"}]
    assert usable_hits(evals, None) == (140, None)
    assert usable_hits(evals, [{"n_rows": 130}, {"n_rows": 120}]) == (140, 120)
    assert usable_hits(evals, [{"n_rows": 130}, {"reason": "it failed on day 2"}]) == (140, 0)
    assert usable_hits([e for e in evals if e["status"] != "screened_in"], None) == (20, None)
    assert usable_hits([], None) == (0, None)
    assert court_verdict(140, 0, True) == "NOT RUN" and court_verdict(99, None, False) == "NOT RUN"
    assert court_verdict(140, 120, True) == "admitted" and court_verdict(140, 120, False) == "not admitted"


def test_a_confirmation_on_too_few_hits_is_recorded_as_not_run(tmp_path: Path) -> None:
    s = Setup(tmp_path)
    s.propose("true_swing")
    s.registry.freeze()
    day2, out2 = simulate.simulate_day(7, 2, simulate.SimConfig(per_block=6))
    payload = confirm(s.registry, day2, out2, s.runner)
    assert payload["verdict"] == "NOT RUN" and all(r["verdict"] == "NOT RUN" for r in payload["results"])
    assert payload["usable_hits"]["confirmation"] < COURT_MIN_HITS
    assert s.registry.confirmation["verdict"] == "NOT RUN"


def test_a_survivor_that_reverses_direction_on_day_two_is_not_admitted(tmp_path: Path) -> None:
    s = Setup(tmp_path)
    s.propose("true_swing")
    s.registry.freeze()
    day2, out2 = simulate.simulate_day(7, 2)
    from discovery.day import Outcomes
    flipped = Outcomes(out2.names, -out2.values)          # the ball now goes the other way
    payload = confirm(s.registry, day2, flipped, s.runner)
    assert payload["admitted"] == [] and payload["results"][0]["p_value"] > 0.5
