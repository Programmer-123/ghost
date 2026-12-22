"""validate on a small seeded batch: the bars hold and every row is printed. Owner: aryan."""

from __future__ import annotations

from equiplab import validate


def test_validate_small_batch(capsys):
    assert validate.main(["--reps", "40"]) == 0
    text = capsys.readouterr().out
    assert "ALL PASS" in text and text.count("[PASS] MOCK") == 11
    assert all(len(line) <= 120 for line in text.splitlines())  # the doc quotes it unedited
    for tag in ("V1", "V2", "V3", "V4", "V5", "V6", "V7", "V8", "V9", "V10"):
        assert f"\n{tag} " in "\n" + text


def test_a_no_difference_batch_rarely_calls_a_kit():
    r = validate.batch("squash", "pace", 0.0, 100, seed=7)
    assert r["kinds"]["A"] + r["kinds"]["B"] <= 5 and r["kinds"]["none"] >= 80
    r = validate.batch("squash", "pace", 2.0, 60, seed=8)
    assert r["kinds"]["A"] == 0 and r["kinds"]["B"] >= 40
