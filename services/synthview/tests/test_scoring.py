"""A fast version of V2, V3 and V4's scoring path on ten small MOCK clips (added after the review). Owner: aryan.

The groups overlap and are tiny, so the values mean nothing; the tests check the plumbing: every row is built,
tagged MOCK and STAND-IN, of the right kind, and the exit code follows the FAIL rows.
"""

from __future__ import annotations

import math

import pytest

from synthview import validate
from synthview.tests.conftest import SMALL

VERDICT_ROWS = {"V1", "V2", "V3a", "V3b", "V4"}
REPORT_ROWS = {"V2r", "V2e", "V3r", "V3c", "V4w", "V4f", "M1"}


@pytest.fixture(scope="module")
def scored(small_clips):
    items = [validate.make_item(c) for c in small_clips]
    train = items[:6]
    t1, t2 = validate.fit_heads(train)
    rows = validate.score_rows(items[6:9], items[7:10], items[8:10], items[6:8], t1, t2, t1, t2, SMALL)
    return items, train, t1, t2, rows


def test_every_scoring_row_is_built_tagged_and_of_its_kind(scored):
    _, _, _, _, rows = scored
    assert [c.id for c in rows] == ["V1", "V2", "V2r", "V2e", "V3a", "V3b", "V3r", "V3c", "V4", "V4w", "V4f", "M1"]
    for c in rows:
        assert c.what.startswith("[MOCK, STAND-IN]"), c.id
        assert c.result in (("PASS", "FAIL") if c.id in VERDICT_ROWS else ("REPORT",)), c.id
        assert (c.bar == "none") == (c.id in REPORT_ROWS), c.id
    v2 = next(c for c in rows if c.id == "V2")
    assert v2.details["n"] == 3 and 0.0 <= v2.details["rate"] <= 1.0
    assert next(c for c in rows if c.id == "V1").result == "PASS"  # the projection check holds on any clip


def test_k1_and_the_oracle_row_are_reports(scored):
    items, train, t1, t2, _ = scored
    k1 = validate.k1_row(items[6:8], items[6:9], t1, t2)
    assert (k1.id, k1.result) == ("K1", "REPORT") and k1.what.startswith("[MOCK, STAND-IN]")
    p5 = validate.oracle_row(train, items[6:9])
    assert (p5.id, p5.result) == ("P5", "REPORT") and "added after the review" in p5.what
    assert all(0.0 <= p5.details[k] <= 1.0 for k in ("joints_rate", "joints_ball_rate"))
    assert not math.isnan(p5.details["joints_ball_rate"])


def test_the_exit_code_follows_the_fail_rows(scored):
    rows = scored[4]
    assert validate.exit_code(rows, smoke=False) == (1 if any(c.result == "FAIL" for c in rows) else 0)
    passing = [validate.Check(c.id, c.what, c.value, c.bar, "PASS" if c.result == "FAIL" else c.result)
               for c in rows]
    assert validate.exit_code(passing, smoke=False) == 0
    passing[1].result = "FAIL"
    assert validate.exit_code(passing, smoke=False) == 1 and validate.exit_code(passing, smoke=True) == 0
