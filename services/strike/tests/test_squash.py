"""The squash pack against today's code: K1 (the same evaluation to 1e-9) and K2 (rows round trip). Owner: aryan.

Every table here is MOCK: model/synthetic.py's session, the fixture and odd rows planted in a copy.
"""

from __future__ import annotations

from dataclasses import replace

from coach.hits import HitTable
from strike import checks
from strike.checks import k1, k2, k3_planted, odd_rows, odd_table
from strike.packs import squash


def test_k1_the_kernel_is_model_evaluate_on_the_synthetic_session(table: HitTable) -> None:
    c = k1(table, shuffles=20)
    assert c.status == "PASS", c.line()
    assert c.data["largest_difference"] <= 1e-9 and c.data["numbers"] > 5000
    assert c.data["strikes"] == 184 and len(c.data["evaluation"]["folds"]) == 10
    assert c.data["predicted"] == "MOCK"
    assert "data path" in c.value and "evaluation (the same model/evaluate.py code on both sides)" in c.value
    assert c.data["data_path"]["numbers"] > 0 and c.data["evaluation_numbers"]["numbers"] > 0
    planted = k3_planted("squash", c.data["evaluation"]["shuffle"]["gp"], c.data["strikes"], "K3a")
    assert all(p == 1 / 21 for p in planted.data["p"].values())


def test_k1_on_the_fixture_and_on_odd_rows(table: HitTable, fixture_table: HitTable) -> None:
    for t in (fixture_table, odd_table(table)):
        c = k1(t, shuffles=5)
        assert c.status == "PASS", c.line()


def test_k1_notices_a_pack_that_drops_a_gate(table: HitTable, monkeypatch) -> None:
    monkeypatch.setattr(checks.squash, "PACK", replace(squash.PACK, gates=squash.GATES[:1]))
    assert k1(odd_table(table), shuffles=0).status == "FAIL"


def test_k1_is_not_run_when_both_sides_refuse(fixture_table: HitTable) -> None:
    one_clean = replace(fixture_table, rows=[dict(r, clean=(i == 0)) for i, r in enumerate(fixture_table.rows)])
    c = k1(one_clean, shuffles=0)
    assert c.status == "NOT RUN" and set(c.data["errors"]) == {"model.evaluate", "kernel"}, c.line()


def test_the_default_target_is_labelled_mock() -> None:
    assert "MOCK" in squash.PACK.target.name and "MOCK" in squash.PACK.target.description


def test_k2_rows_round_trip(table: HitTable, fixture_table: HitTable) -> None:
    c = k2([table, fixture_table, odd_table(table)], odd_rows(table))
    assert c.status == "PASS", c.line()
    row = odd_rows(table)[2]
    back = squash.to_row(squash.to_event(row, "MOCK"))
    assert back["elbow_deg"] is row["elbow_deg"] and list(back) == list(row)


def test_k2_notices_a_lossy_adapter(table: HitTable, monkeypatch) -> None:
    keep = squash.to_row
    monkeypatch.setattr(squash, "to_row", lambda event: {k: v for k, v in keep(event).items() if k != "clean"})
    assert k2([table]).status == "FAIL"
