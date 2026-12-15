"""The coach when a session left the hand speed out on purpose (coach/hit_table.py LEFT_OUT: a 4K60 session), on the
MOCK hit table (no API, no real data).

The rule: rows fitted or summed up together use the features every one of them has (coach/hits.py
features_left_out), one swing is compared with another on the columns both have, nothing is filled in, and the
tool results say what was left out. On 120 and 240 fps rows nothing changes: the tests compare with the code as
main 990379d had it (the rule switched off)."""

from __future__ import annotations

import copy
import dataclasses
import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from coach import baseline as B
from coach import own_swing as osw
from coach import tools as coach_tools
from coach.hit_table import FEATURE_COLUMNS, LEFT_OUT
from coach.hits import HitTable, features_left_out, left_out, load_mock, row_flags
from coach.tools import CoachTools, ToolContext

WHY = LEFT_OUT["hand_speed_mps"]
LATE = [f"mock-2026-12-05-{i:03d}" for i in range(9, 17)]


def fixed_clock() -> datetime:
    return datetime(2026, 12, 5, 10, 30, tzinfo=timezone.utc)


def at_60(table: HitTable, ids: set[str] | None = None) -> HitTable:
    """The table with these hits (default all) as a 4K60 session has them: no hand speed, its reason in the flags."""
    rows = copy.deepcopy(table.rows)
    for r in rows:
        if ids is None or r["hit_id"] in ids:
            r["hand_speed_mps"] = None
            r["flags"] = "; ".join(f for f in (r.get("flags"), WHY) if f)
    return dataclasses.replace(table, rows=rows)


def tools_for(tmp_path: Path, table: HitTable) -> CoachTools:
    return CoachTools(ToolContext(table=table, trials_dir=tmp_path / "trials", players_dir=tmp_path / "players",
                                  clock=fixed_clock))


def _without_rule(monkeypatch) -> None:
    """The coach as main 990379d had it: nothing is ever left out."""
    for mod in (B, osw, coach_tools):
        monkeypatch.setattr(mod, "features_left_out", lambda rows, features: {})


# ---- the rule ---------------------------------------------------------------------------------------------

def test_left_out_reads_the_reason_and_the_empty_column_together() -> None:
    row = {"hand_speed_mps": None, "flags": f"speed uses the taped hitting spot; {WHY}"}
    assert row_flags(row) == ["speed uses the taped hitting spot", WHY]
    assert left_out(row) == ("hand_speed_mps",) and left_out({"hand_speed_mps": None}, [WHY]) == ("hand_speed_mps",)
    assert left_out({"hand_speed_mps": 9.5, "flags": WHY}) == ()  # a number that is there is read as always
    assert left_out({"hand_speed_mps": None, "flags": "hand speed not measured"}) == ()  # a failure, not a choice
    assert left_out({"hand_speed_mps": float("nan"), "flags": WHY}) == ("hand_speed_mps",)
    rows = [{"hand_speed_mps": 9.0, "flags": None}, row]
    assert features_left_out(rows, FEATURE_COLUMNS) == {"hand_speed_mps": WHY}
    assert features_left_out(rows[:1], FEATURE_COLUMNS) == {} and features_left_out(rows, ("elbow_deg",)) == {}


# ---- 240 fps: exactly as before ----------------------------------------------------------------------------

def test_the_coachs_results_on_240_fps_hits_are_what_they_were(tmp_path: Path, monkeypatch) -> None:
    mock = load_mock()
    tools = tools_for(tmp_path, mock)
    new_fix = tools.find_smallest_fix(LATE)
    new_swing = tools.get_swing(LATE[0])
    new_base = B.build(mock.rows, player="player1", sessions=[mock.session], mock=True, clock=fixed_clock)
    new_median = B.median_swing([r for r in mock.rows if r["hit_id"] in LATE], FEATURE_COLUMNS)
    with monkeypatch.context() as m:
        _without_rule(m)
        old_tools = tools_for(tmp_path / "old", mock)
        was_fix = old_tools.find_smallest_fix(LATE)
        was_swing = old_tools.get_swing(LATE[0])
        was_base = B.build(mock.rows, player="player1", sessions=[mock.session], mock=True, clock=fixed_clock)
        was_median = B.median_swing([r for r in mock.rows if r["hit_id"] in LATE], FEATURE_COLUMNS)
    assert json.dumps(new_fix, sort_keys=True, default=str) == json.dumps(was_fix, sort_keys=True, default=str)
    assert new_swing == was_swing and "left_out" not in new_swing and "left_out_features" not in new_fix
    assert new_base == was_base and "hand_speed_mps" in new_base.near_columns
    assert new_median == was_median


def test_own_swing_neighbours_on_240_fps_hits_are_what_they_were(monkeypatch) -> None:
    mock = load_mock()
    current = [r for r in mock.rows if r["hit_id"] in LATE]
    new = osw.neighbours("shoulder_turn_deg", 5.0, current, mock.rows)
    with monkeypatch.context() as m:
        _without_rule(m)
        was = osw.neighbours("shoulder_turn_deg", 5.0, current, mock.rows)
    assert new == was and new.target["hand_speed_mps"] is not None


# ---- 60 fps -------------------------------------------------------------------------------------------------

def test_get_swing_says_the_hand_speed_was_left_out_and_why(tmp_path: Path) -> None:
    s = tools_for(tmp_path, at_60(load_mock())).get_swing(LATE[0])
    assert s["left_out"] == {"hand_speed_mps": WHY}
    assert "hand_speed_mps" in s["not_measured"]  # still empty: nothing is filled in
    shown = [v for k, v in s.items() if k != "left_out" and isinstance(v, dict) and "hand_speed_mps" in v]
    assert shown and all(v["hand_speed_mps"] is None for v in shown)  # no number anywhere


def test_the_fix_finder_on_60_fps_hits_says_what_it_left_out_and_still_finds_the_fix(tmp_path: Path) -> None:
    mock = load_mock()
    f240 = tools_for(tmp_path / "a", mock).find_smallest_fix(LATE)
    f60 = tools_for(tmp_path / "b", at_60(mock)).find_smallest_fix(LATE)
    assert f60["left_out_features"] == {"hand_speed_mps": WHY}
    assert "learned_model_not_used" not in f60  # MOCK: there was never a learned model to use
    assert f60["basis"] == f240["basis"] == "RULES, not learned"
    # The fix itself doesn't read the hand speed: the same candidates and sizes, and the same recommendation.
    assert [(c["fix"], c["size"]["value"]) for c in f60["candidates"]] == \
        [(c["fix"], c["size"]["value"]) for c in f240["candidates"]]
    assert f60["recommended"] == f240["recommended"]
    # The near-swings check is on the eight features every training drive has.
    assert all(c["near_swings"] is None or c["near_swings"]["training_drives_near"] >= 0 for c in f60["candidates"])
    base60 = B.build(at_60(mock).rows, player="player1", sessions=[mock.session], mock=True, clock=fixed_clock)
    assert "hand_speed_mps" not in base60.near_columns and len(base60.near_columns) == len(FEATURE_COLUMNS) - 1


def test_a_mix_of_240_and_60_fps_hits_is_never_given_the_240_fps_hand_speed(tmp_path: Path) -> None:
    mock = load_mock()
    mixed = at_60(mock, set(LATE[:3]))
    rows = [r for r in mixed.rows if r["hit_id"] in LATE]
    median = B.median_swing(rows, FEATURE_COLUMNS)
    assert median["hand_speed_mps"] is None and median["elbow_deg"] is not None
    f = tools_for(tmp_path, mixed).find_smallest_fix(LATE)
    assert f["left_out_features"] == {"hand_speed_mps": WHY} and f["hit_ids"] == LATE  # no hit dropped
    nb = osw.neighbours("shoulder_turn_deg", 5.0, rows, mock.rows)
    assert nb.target["hand_speed_mps"] is None and len(nb.rows) > 0
    # One swing against another: the columns both have. A 60 fps swing against a 240 fps drive skips hand speed.
    a = next(r for r in rows if left_out(r))
    b = next(r for r in mock.rows if r["hit_id"] == LATE[5])
    scale = osw.scales(mock.rows)
    assert osw.distance(a, b, scale) == pytest.approx(osw.distance({**a}, {**b, "hand_speed_mps": None}, scale))


def test_a_stored_model_that_reads_hand_speed_is_said_not_to_be_used(tmp_path: Path, monkeypatch) -> None:
    table = at_60(load_mock())
    monkeypatch.setattr(coach_tools, "model_left_out", lambda t, blind=False: {"hand_speed_mps": WHY})
    f = tools_for(tmp_path, table).find_smallest_fix(LATE)
    assert f["basis"] == "RULES, not learned"
    assert f["learned_model_not_used"] == ("the stored learned model reads hand_speed_mps, which this session left "
                                           "out, so the fix finder is RULES, not learned")
