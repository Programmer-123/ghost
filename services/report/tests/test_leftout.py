"""Tests for what the report says about columns left out on purpose and drives left out. Owner: aryan.

A session filmed at 60 fps leaves hand speed out with coach.hit_table.LEFT_OUT's reason; the report says that
reason, shows the watch's turn rate as the swing speed, and takes "Shots left out" from measure.build's clean
rule (summary.json not_clean_because) rather than from flags that never stop a drive being clean.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from coach.hit_table import LEFT_OUT
from coach.hits import MOCK_FIXTURE
from report.__main__ import make_report
from report.build import _reason_for, _unclean_reasons

HAND = LEFT_OUT["hand_speed_mps"]


def test_reason_for_a_left_out_column_is_the_left_out_reason():
    rows = [{"flags": "MOCK;speed uses the taped hitting spot;" + HAND}, {"flags": "speed uses the taped hitting spot"}]
    assert _reason_for("hand_speed_mps", rows) == HAND


def test_unclean_reasons_come_from_the_clean_rule_when_summary_has_it():
    sess = SimpleNamespace(summary={"not_clean_because": [["wall_x_m empty", 5], ["side wall first", 2],
                                                          ["possible feed", 1]]})
    assert _unclean_reasons(sess, [{"flags": "speed uses the taped hitting spot"}]) == [
        "wall_x_m empty", "side wall first"]


def test_unclean_reasons_fallback_skips_left_out_reasons():
    sess = SimpleNamespace(summary=None)
    rows = [{"flags": HAND + ";possible feed"}, {"flags": HAND}, {"flags": HAND + ";possible feed"}]
    assert _unclean_reasons(sess, rows) == ["possible feed"]


def test_sixty_fps_session_shows_swing_speed_and_the_left_out_reason(tmp_path: Path):
    data = json.loads(MOCK_FIXTURE.read_text(encoding="utf-8"))
    for r in data["rows"]:
        r["hand_speed_mps"] = None
        r["flags"] = ";".join(f for f in (r.get("flags") or "", HAND) if f)
    folder = tmp_path / "sixty"
    folder.mkdir()
    (folder / "hits.json").write_text(json.dumps(data), encoding="utf-8")
    text, rep = make_report(str(folder), "P01")
    cols = [m["column"] for m in rep["measured"]]
    assert "roll_rate_dps" in cols and "hand_speed_mps" not in cols
    gone = [n for n in rep["not_measured"] if n.get("column") == "hand_speed_mps"]
    assert gone and gone[0]["why"] == HAND
    assert "turn rate" in text


def test_swing_speed_row_stays_off_when_hand_speed_is_measured():
    _, rep = make_report("mock", "P01")
    assert "roll_rate_dps" not in [m["column"] for m in rep["measured"]]


def test_miss_distance_reason_comes_from_the_wall_point_not_an_unrelated_flag():
    rows = [{"flags": "speed uses the taped hitting spot;wall point: court corners not in view"},
            {"flags": "speed uses the taped hitting spot"}]
    assert _reason_for("miss_m", rows) == "wall point: court corners not in view"
    only = [{"flags": "speed uses the taped hitting spot"}]
    assert "taped" not in _reason_for("miss_m", only) and "no reason naming" in _reason_for("miss_m", only)
