"""The hash-chained registry: order rules, tickets, and tampering of every kind detected (D3, D7). Owner: aryan."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from discovery import simulate
from discovery.errors import NotLoggedError, RegistryError, TamperError
from discovery.instrument import make_instrument
from discovery.registry import GENESIS, Registry, Ticket, canonical, head_path, record_hash, verify_file
from discovery.tools import EXAMPLE
from discovery.validate import tamper


def _ins(k: int):
    return make_instrument(f"instrument {k}", "d", "h", simulate.OUTCOME, EXAMPLE + f"\n# variant {k}\n")


def _finished(path: Path, durable: bool = False) -> Registry:
    """A registry with five proposals, each evaluated, frozen and confirmed (no gate: plain records)."""
    reg = Registry.create(path, {"discovery_session": "mock-day1", "label": "MOCK"}, durable=durable)
    for k in range(1, 6):
        ticket = reg.propose(_ins(k), "test")
        status = "screened_in" if k == 2 else "screened_out"
        reg.record_evaluation(ticket, {"status": status, "reason": "", "tested": True, "test_index": k,
                                       "p_value": 0.5, "statistic": 0.1, "direction": 1, "values": [1.0, 2.0]})
    reg.freeze()
    reg.record_confirmation({"stage": 2, "session": "mock-day2", "results": [], "admitted": []})
    reg.sync()
    return reg


def test_a_whole_study_verifies_and_reopens(tmp_path: Path) -> None:
    reg = _finished(tmp_path / "r.jsonl", durable=True)
    records = verify_file(reg.path)
    assert [r["kind"] for r in records] == ["genesis"] + ["proposal", "evaluation"] * 5 + ["freeze", "confirmation"]
    assert records[0]["prev_hash"] == GENESIS and all(r["hash"] == record_hash(r) for r in records)
    again = Registry.open(reg.path, expected_head=reg.head)
    assert again.head == reg.head and again.frozen and [s["proposal"] for s in again.survivors()] == [2]


def test_a_registry_is_never_overwritten(tmp_path: Path) -> None:
    _finished(tmp_path / "r.jsonl")
    with pytest.raises(RegistryError, match="never overwritten"):
        Registry.create(tmp_path / "r.jsonl", {})


def test_the_order_rules(tmp_path: Path) -> None:
    reg = Registry.create(tmp_path / "r.jsonl", {"discovery_session": "d"}, durable=False)
    with pytest.raises(RegistryError):
        reg.record_confirmation({})                    # a confirmation before the freeze
    t1 = reg.propose(_ins(1))
    with pytest.raises(RegistryError, match="never evaluated"):
        reg.propose(_ins(2))                           # the next proposal before the last one's evaluation
    with pytest.raises(RegistryError, match="never evaluated"):
        reg.freeze()
    reg.record_evaluation(t1, {"status": "failed", "reason": "x"})
    with pytest.raises(RegistryError, match="once"):
        reg.record_evaluation(t1, {"status": "failed", "reason": "x"})
    head = reg.freeze()
    assert reg.freeze() == head                        # freezing twice returns the same hash, writes nothing
    with pytest.raises(RegistryError, match="frozen"):
        reg.propose(_ins(3))
    reg.record_confirmation({"admitted": []})
    with pytest.raises(RegistryError, match="once"):
        reg.record_confirmation({"admitted": []})
    with pytest.raises(RegistryError):
        reg.propose("not an instrument")  # type: ignore[arg-type]


def test_only_a_ticket_for_a_logged_proposal_is_accepted(tmp_path: Path) -> None:
    reg = Registry.create(tmp_path / "r.jsonl", {"discovery_session": "d"}, durable=False)
    other = Registry.create(tmp_path / "other.jsonl", {"discovery_session": "another day"}, durable=False)
    ins = _ins(1)
    real = reg.propose(ins)
    theirs = other.propose(_ins(1))
    for bad in (ins, ins.code, Ticket(1, 1, "0" * 64, ins.code_hash), Ticket(2, 3, real.record_hash, ins.code_hash),
                Ticket(1, 1, real.record_hash, "f" * 64), None):
        with pytest.raises(NotLoggedError):
            reg.logged(bad)
    assert theirs.record_hash != real.record_hash      # same instrument, other chain: other hash
    with pytest.raises(NotLoggedError):
        reg.logged(Ticket(1, 1, theirs.record_hash, theirs.code_hash))
    assert reg.logged(real)["code_hash"] == ins.code_hash


@pytest.mark.parametrize("seed", range(4))
def test_any_single_act_of_tampering_is_detected(tmp_path: Path, seed: int) -> None:
    reg = _finished(tmp_path / "r.jsonl")
    lines = reg.path.read_text(encoding="utf-8").split("\n")[:-1]
    head = head_path(reg.path).read_text(encoding="utf-8")
    rng = np.random.default_rng(seed)
    copy = tmp_path / "t.jsonl"
    kinds = set()
    for _ in range(40):
        kind, new = tamper(lines, rng)
        assert new != lines
        copy.write_text("\n".join(new) + ("" if kind.startswith("cut") else "\n"), encoding="utf-8")
        head_path(copy).write_text(head, encoding="utf-8")
        with pytest.raises(TamperError):
            verify_file(copy)
        kinds.add(kind)
    assert len(kinds) >= 5


def test_a_lost_tail_is_caught_by_the_head_file_or_by_a_hash_written_down(tmp_path: Path) -> None:
    reg = _finished(tmp_path / "r.jsonl")
    frozen_at = [r for r in reg.records if r["kind"] == "freeze"][0]["hash"]
    lines = reg.path.read_text(encoding="utf-8").split("\n")[:-1]
    reg.path.write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")       # drop the confirmation
    with pytest.raises(TamperError, match="head file"):
        verify_file(reg.path)
    head_path(reg.path).write_text(json.dumps({"records": len(lines) - 1, "last_hash": frozen_at}) + "\n")
    assert verify_file(reg.path)[-1]["hash"] == frozen_at   # head file rewritten too: the chain alone cannot tell
    reg.path.write_text("\n".join(lines[:-2]) + "\n", encoding="utf-8")       # now drop the freeze as well
    head_path(reg.path).unlink()
    with pytest.raises(TamperError, match="missing"):
        verify_file(reg.path)
    with pytest.raises(TamperError, match="hash you gave"):
        verify_file(reg.path, expected_head=frozen_at)       # the hash written down at the freeze catches it


def test_a_rewritten_record_with_a_fresh_hash_breaks_the_next_link(tmp_path: Path) -> None:
    reg = _finished(tmp_path / "r.jsonl")
    lines = reg.path.read_text(encoding="utf-8").split("\n")[:-1]
    rec = json.loads(lines[4])
    assert rec["kind"] == "evaluation"
    rec["status"] = "screened_in" if rec["status"] != "screened_in" else "screened_out"
    rec["hash"] = record_hash(rec)
    lines[4] = canonical(rec)
    reg.path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pytest.raises(TamperError, match="record 5 does not follow"):
        verify_file(reg.path)


def test_an_edit_behind_the_writers_back_stops_the_next_write(tmp_path: Path) -> None:
    reg = Registry.create(tmp_path / "r.jsonl", {"discovery_session": "d"}, durable=False)
    with open(reg.path, "a", encoding="utf-8") as fh:
        fh.write("{}\n")
    with pytest.raises(TamperError, match="changed on disk"):
        reg.propose(_ins(1))
