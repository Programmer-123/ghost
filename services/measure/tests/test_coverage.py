"""measure/coverage.py: which numbers a hit row needs for a complete clip (claim C6), and hits played.

Every row here is made up in the test (MOCK), and every session.yaml is a dict or a temp file.
"""

from __future__ import annotations

import inspect

import pytest

from coach import hit_table
from measure import body, coverage
from measure.coverage import (BODY_AT_CONTACT, GROUPS, LEGIT_EMPTY, WALL_POINTS_OFF, clip_coverage, first_gap,
                              hits_played, missing_columns, parse_played, played_entry, row_gaps, session_raw,
                              small_coverage, wall_points_mode)

FULL = {
    "hit_no": 1, "t_contact_s": 1.0, "contact_frame": 240, "src_contact": "auto",
    "t_wall_s": 1.1, "wall_x_m": 4.0, "wall_y_m": 1.0, "src_wall_time": "auto", "src_wall_point": "auto",
    "elbow_deg": 150.0, "shoulder_turn_deg": 70.0, "stance_deg": 30.0, "hand_vs_front_foot_m": 0.1,
    "hand_speed_mps": 15.0, "contact_height_m": 0.9,
    "forearm_roll_deg": 5.0, "roll_rate_dps": 300.0, "heading_change_deg": 60.0, "peak_rot_dps": 1500.0,
    "sync_unc_ms": 2.0, "contact_x_m": None, "contact_z_m": None, "flags": None,
}


def row(**changes):
    return {**FULL, **changes}


# ---- the groups ------------------------------------------------------------------------------------------

def test_the_groups_come_from_what_the_coach_and_the_model_read():
    assert list(GROUPS) == ["contact", "wall", "watch", "body"]  # the order a clip meets them
    assert GROUPS["contact"] == ("t_contact_s", "contact_frame")
    assert GROUPS["wall"] == ("t_wall_s", "wall_x_m", "wall_y_m")
    assert GROUPS["watch"] == hit_table.WATCH
    # Every body feature the model reads is required; the contact spot, which nothing measures yet, is not.
    assert set(BODY_AT_CONTACT) == {c for c in hit_table.FEATURE_COLUMNS if c in hit_table.BODY}
    assert set(BODY_AT_CONTACT) == {"elbow_deg", "shoulder_turn_deg", "stance_deg", "hand_vs_front_foot_m",
                                    "hand_speed_mps", "contact_height_m"}
    assert "contact_x_m" not in BODY_AT_CONTACT and "contact_z_m" not in BODY_AT_CONTACT
    required = {c for cols in GROUPS.values() for c in cols}
    assert set(hit_table.FEATURE_COLUMNS) <= required
    assert {"wall_x_m", "wall_y_m"} <= required  # the outcomes miss_m is worked out from
    assert set(body.BODY_COLUMNS) == set(BODY_AT_CONTACT)  # body.py fills exactly these
    assert all(c in hit_table.HIT_TABLE_COLUMNS for cols in GROUPS.values() for c in cols)


def test_a_full_row_misses_nothing_and_the_watch_counts_only_when_required():
    assert row_gaps(row(), watch_required=True) == []
    no_watch = row(forearm_roll_deg=None, roll_rate_dps=None, heading_change_deg=None, peak_rot_dps=None,
                   sync_unc_ms=None, flags="no watch file")
    assert row_gaps(no_watch, watch_required=False) == []
    assert row_gaps(no_watch, watch_required=True) == ["watch"]
    assert missing_columns(row(heading_change_deg=None), "watch") == ["heading_change_deg"]


@pytest.mark.parametrize("changes, group", [
    ({"contact_frame": None}, "contact"),
    ({"t_contact_s": None}, "contact"),
    ({"src_contact": "failed"}, "contact"),
    ({"t_wall_s": None, "src_wall_time": "failed"}, "wall"),
    ({"wall_x_m": None}, "wall"),
    ({"wall_y_m": float("nan")}, "wall"),
    ({"src_wall_point": "failed"}, "wall"),
    ({"elbow_deg": None}, "body"),
    ({"hand_speed_mps": None}, "body"),
    ({"contact_height_m": float("inf")}, "body"),
    ({"forearm_roll_deg": None}, "watch"),
    ({"sync_unc_ms": None}, "watch"),
])
def test_each_missing_number_or_failed_source_is_its_groups_gap(changes, group):
    assert row_gaps(row(**changes), watch_required=True) == [group]


def test_an_empty_shoulder_turn_counts_only_when_body_py_left_it_empty_on_purpose():
    held = row(shoulder_turn_deg=None, flags="speed uses the taped hitting spot; backswing top not in the posed second")
    assert row_gaps(held, watch_required=False) == []
    unseen = row(shoulder_turn_deg=None, flags="shoulder turn not measured")
    assert row_gaps(unseen, watch_required=False) == ["body"]
    assert missing_columns(unseen, "body") == ["shoulder_turn_deg"]
    assert row_gaps(row(shoulder_turn_deg=None), watch_required=False) == ["body"]
    # the exception is only the shoulder turn's own flag, never another column's
    other = row(elbow_deg=None, flags="backswing top not in the posed second")
    assert row_gaps(other, watch_required=False) == ["body"]
    # body.py writes exactly these words
    assert f'"{LEGIT_EMPTY["shoulder_turn_deg"]}"' in inspect.getsource(body)


def test_an_empty_hand_speed_counts_only_when_left_out_below_81_fps():
    from coach.hit_table import LEFT_OUT
    from measure.body import HAND_SPEED_LEFT_OUT

    left = row(hand_speed_mps=None, flags=f"speed uses the taped hitting spot; {HAND_SPEED_LEFT_OUT}")
    assert row_gaps(left, watch_required=False) == [] and missing_columns(left, "body") == []
    failed = row(hand_speed_mps=None, flags="hand speed not measured")  # a 240 fps fit that failed: a gap
    assert row_gaps(failed, watch_required=False) == ["body"]
    assert missing_columns(failed, "body") == ["hand_speed_mps"]
    other = row(elbow_deg=None, hand_speed_mps=None, flags=HAND_SPEED_LEFT_OUT)  # only the hand speed's own flag
    assert row_gaps(other, watch_required=False) == ["body"] and missing_columns(other, "body") == ["elbow_deg"]
    assert LEGIT_EMPTY["hand_speed_mps"] == LEFT_OUT["hand_speed_mps"] == HAND_SPEED_LEFT_OUT


# ---- a clip ------------------------------------------------------------------------------------------------

def test_clip_coverage_counts_each_group_and_names_the_hits():
    rows = [row(hit_no=1), row(hit_no=2, wall_x_m=None, src_wall_point="failed", flags="no wall sound"),
            row(hit_no=3, elbow_deg=None, wall_x_m=None, flags="wall point not found: no ball track at the wall; "
                "elbow not seen at contact")]
    cover = clip_coverage(rows, watch_required=False, wall_points="auto")
    assert cover["rows"] == 3 and cover["rows_complete"] == 1 and cover["watch_required"] is False
    assert cover["missing"] == {"contact": 0, "wall": 2, "body": 1}  # no watch entry: no watch group
    assert cover["missing_hits"] == {"wall": [2, 3], "body": [3]}
    assert cover["per_hit"][1] == {"hit_no": 2, "missing": ["wall"], "columns": ["wall_x_m", "src_wall_point"]}
    assert cover["per_hit"][2]["missing"] == ["wall", "body"]
    assert set(cover["why"]["wall"]) == {"no wall sound", "wall point not found"}
    assert cover["why"]["body"] == ["elbow not seen at contact"]
    small = small_coverage(cover)
    assert "per_hit" not in small and "why" not in small and small["missing_hits"] == {"wall": [2, 3], "body": [3]}
    assert small_coverage(None) is None
    assert clip_coverage([row(hit_no=None), row(hit_no=None, elbow_deg=None)],
                         watch_required=False)["missing_hits"] == {"body": [2]}  # no hit_no: its place from 1


def test_first_gap_is_the_first_group_a_clip_meets_and_its_words_can_be_counted():
    assert first_gap(clip_coverage([row()], watch_required=True)) is None
    rows = [row(hit_no=1, elbow_deg=None), row(hit_no=2, forearm_roll_deg=None), row(hit_no=3, contact_frame=None)]
    cover = clip_coverage(rows, watch_required=True, wall_points="auto")
    stage, reason = first_gap(cover)
    assert (stage, reason) == ("frames", "contact numbers missing: 1 of 3 hits (hit 3)")
    rows[2]["contact_frame"] = 1
    assert first_gap(clip_coverage(rows, watch_required=True))[0] == "watch"
    assert first_gap(clip_coverage(rows, watch_required=False)) == ("pose", "body numbers missing: 1 of 3 hits (hit 1)")
    many = [row(hit_no=i, elbow_deg=None) for i in range(1, 15)]
    assert first_gap(clip_coverage(many, watch_required=False))[1] == (
        "body numbers missing: 14 of 14 hits (hits 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, ...)")


def test_a_wall_point_missing_while_the_stage_is_off_says_so_plainly():
    rows = [row(hit_no=1, wall_x_m=None, wall_y_m=None, src_wall_point="failed", flags="wall point not measured yet"),
            row(hit_no=2, src_wall_point="hand")]  # a hand click still counts with the stage off
    stage, reason = first_gap(clip_coverage(rows, watch_required=False, wall_points="off"))
    assert stage == "wall" and reason == f"{WALL_POINTS_OFF}; 1 of 2 hits have no wall point"
    assert reason.split(":", 1)[0] == "wall point off for this session"
    stage, reason = first_gap(clip_coverage(rows, watch_required=False, wall_points="auto"))
    assert reason == "wall numbers missing: 1 of 2 hits (hit 1) (wall point not measured yet)"
    # with the stage off, a hit that has its wall point but no wall sound is a plain wall gap
    no_sound = [row(t_wall_s=None, src_wall_time="failed", src_wall_point="hand", flags="no wall sound")]
    assert first_gap(clip_coverage(no_sound, watch_required=False, wall_points="off"))[1].startswith(
        "wall numbers missing: 1 of 1 hits (hit 1) (no wall sound)")


# ---- session.yaml ----------------------------------------------------------------------------------------

def test_wall_points_are_off_unless_session_yaml_says_auto():
    assert wall_points_mode({}) == "off"
    assert wall_points_mode({"wall_points": "auto"}) == "auto"
    assert wall_points_mode({"wall_points": "Auto "}) == "auto"
    assert wall_points_mode({"wall_points": "off"}) == "off"
    assert wall_points_mode({"wall_points": "maybe"}) == "off"
    assert wall_points_mode({"wall_points": False}) == "off"


@pytest.mark.parametrize("value, n", [(1, 1), (500, 500), ("12", 12), (" 7 ", 7), (0, None), (501, None),
                                      (-3, None), ("2.5", None), (2.0, None), (True, None), ("", None),
                                      (None, None), ("lots", None)])
def test_hits_played_is_a_whole_number_from_1_to_500(value, n):
    assert parse_played(value) == n


def test_played_is_matched_like_feeds_and_hands():
    raw = {"played": {"B01": 12, "gc_20261205T101500Z_B02.mov": 7, "REF-1": 5}}
    assert played_entry(raw, "B01", "GC_20261205T101500Z_B01.mov") == (12, None)
    assert played_entry(raw, "b01", "anything.mov") == (12, None)  # the block, any case
    assert played_entry(raw, None, "GC_20261205T101500Z_B02.mov") == (7, None)  # the clip, with its extension
    assert played_entry(raw, None, "GC_20261205T111500Z_REF-1.mov") == (5, None)  # the block at a GC name's end
    assert played_entry(raw, "B09", "GC_20261205T101500Z_B09.mov") == (None, None)
    assert played_entry({}, "B01", "x.mov") == (None, None)
    n, why = played_entry({"played": 12}, "B01", "x.mov")
    assert n is None and why.startswith("session.yaml: played must map a block or clip name")
    n, why = played_entry({"played": {"B01": 0}}, "B01", "x.mov")
    assert n is None and "must be a whole number of hits from 1 to 500, not 0" in why


def test_the_uploads_count_wins_and_no_count_is_a_warning():
    raw = {"played": {"B01": 12}}
    assert hits_played(raw, "B01", "GC_x_B01.mov", 11) == {"played": 11, "source": "upload", "warnings": []}
    assert hits_played(raw, "B01", "GC_x_B01.mov", None) == {"played": 12, "source": "session.yaml", "warnings": []}
    none = hits_played({}, "B02", "GC_x_B02.mov", None)
    assert none["played"] is None and none["source"] is None
    assert none["warnings"] == ["hits played not given: C6 counts this clip only once session.yaml has played: for "
                                "it (block B02)"]


def test_session_raw_reads_session_yaml_and_never_raises(tmp_path):
    assert session_raw(tmp_path) == {}
    (tmp_path / "session.yaml").write_text("hand: right\nplayed:\n  B01: 3\n")
    assert session_raw(tmp_path)["played"] == {"B01": 3}
    (tmp_path / "session.yaml").write_text("a: [unclosed\n")
    assert session_raw(tmp_path) == {}
    (tmp_path / "session.yaml").write_text("- a list\n")
    assert session_raw(tmp_path) == {}


def test_the_stage_names_are_the_logs():
    from pipeline.reliability import STAGES

    assert set(coverage.STAGE.values()) <= set(STAGES)
