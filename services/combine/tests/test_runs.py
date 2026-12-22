"""The run check: what counts, what doesn't, and why. Owner: aryan."""

from __future__ import annotations

import pytest

from combine import runs
from combine.tests.conftest import make_run


def check(run, drills):
    return runs.check_run(run, drills)


def test_a_filled_run_counts_and_the_template_does_not(drills):
    d = drills["tennis.serve_box"]
    c = check(make_run(d), drills)
    assert c.ok, c.problems
    assert len(c.counted) == d.reps
    t = runs.template(d)
    assert not check(t, drills).ok


@pytest.mark.parametrize("change,expect", [
    (lambda r: r.update(adult_checked_by=""), "adults only"),
    (lambda r: r.update(label="PREDICTED"), "PREDICTED number can't be scored"),
    (lambda r: r["capture"].update(fps=30), "needs at least"),
    (lambda r: r["capture"].update(single_take=False), "edited or joined clip"),
    (lambda r: r["capture"].update(placement="MOVE"), "move the phone"),
    (lambda r: r.update(player="Aryan"), "never a name"),
    (lambda r: r.update(date="2026-02-30"), "real day"),
    (lambda r: r.update(email="x@y.z"), "unknown field"),
    (lambda r: r["reps"][0]["values"].update(spin_rpm=2000), "has no measure"),
    (lambda r: r["reps"][0]["values"].update(in_rate=2), "is a rate"),
    (lambda r: r["reps"][0]["values"].update(dist_to_target_m="far"), "finite number"),
    (lambda r: r.update(reps=r["reps"][:12]), "needs 20 reps"),
])
def test_each_reason_a_run_does_not_count(drills, change, expect):
    r = make_run(drills["tennis.serve_box"])
    change(r)
    c = check(r, drills)
    assert not c.ok and any(expect in p for p in c.problems), c.problems


def test_a_cricket_elbow_number_is_refused_outright(drills):
    r = make_run(drills["cricket.bowling_spell"])
    r["reps"][3]["values"]["elbow_ext_deg"] = 12.0
    c = check(r, drills)
    assert not c.ok and any("may never carry" in p for p in c.problems)


def test_comparison_fields_are_required(drills):
    r = make_run(drills["cricket.batting_feed"])
    r["capture"]["conditions"] = {"ball": "hard"}
    c = check(r, drills)
    assert any("conditions.feed is needed" in p for p in c.problems)


def test_only_the_first_reps_count_in_time_order(drills):
    d = drills["squash.drive_box"]
    r = make_run(d, n=d.reps + 5)
    for i, rep in enumerate(r["reps"]):
        rep["values"]["speed_top3_mps"] = 60.0 if i >= d.reps else 30.0  # the fastest come last
    r["reps"].reverse()  # file order must not matter when times are given
    c = check(r, drills)
    assert c.ok and len(c.counted) == d.reps
    assert max(c.values("speed_top3_mps")) == 30.0
    assert any("were not counted" in n for n in c.notes)


def test_missing_kit_or_frame_rate_is_not_measured_and_values_are_dropped(drills):
    d = drills["tennis.serve_box"]
    r = make_run(d, kit=["phone"])
    c = check(r, drills)
    assert c.ok and c.not_measured["radar_top3_mps"] == "needs radar"
    assert c.values("radar_top3_mps") == [] and any("were dropped" in n for n in c.notes)
    s = make_run(drills["squash.drive_box"], fps=60)
    cs = check(s, drills)
    assert cs.ok and "240 fps" in cs.not_measured["speed_top3_mps"]


def test_device_numbers_are_marked_as_typed_in(drills):
    c = check(make_run(drills["tennis.serve_box"]), drills)
    assert any("typed in from the radar" in n for n in c.notes)
    assert runs.entered(drills["tennis.serve_box"].measure("radar_top3_mps"))
    assert not runs.entered(drills["tennis.serve_box"].measure("in_rate"))


def test_after_reps_need_a_cue_a_coachability_drill_and_enough_reps(drills):
    d = drills["tennis.serve_box"]
    r = make_run(d)
    for rep in r["reps"]:
        rep["block"] = "before"
    r["reps"] += [{"rep": 100 + i, "t_s": 100.0 + i, "block": "after", "values": {"in_rate": 1}} for i in range(10)]
    assert any("need the cue" in p for p in check(r, drills).problems)
    r["cue"] = {"text": "toss into the court"}
    c = check(r, drills)
    assert c.ok, c.problems
    assert len(c.after) == 10 and len(c.counted) == d.reps
    r["reps"] = r["reps"][: d.reps + 4]
    assert any("at least 10 after reps" in p for p in check(r, drills).problems)
    g = make_run(drills["golf.seven_iron_start"])
    g["cue"] = {"text": "aim the face"}
    g["reps"] += [{"rep": 99, "t_s": 99.0, "block": "after", "values": {"start_line_deg": 1.0}}] * 8
    assert any("no coachability score" in p for p in check(g, drills).problems)


def test_a_banned_cue_is_refused(drills):
    r = make_run(drills["squash.drive_box"])
    r["cue"] = {"text": "Just swing harder"}
    assert any("may never be shown" in p for p in check(r, drills).problems)


def test_one_run_over_the_days_cap_is_refused(drills):
    d = drills["baseball.pitch_zone"]
    r = make_run(d, n=d.max_reps_per_day + 1)
    assert any("over the combine's day cap" in p for p in check(r, drills).problems)


def test_read_folder_takes_only_runs(tmp_path, drills):
    import json
    (tmp_path / "a.json").write_text(json.dumps(make_run(drills["golf.seven_iron_start"])))
    (tmp_path / "notes.json").write_text(json.dumps({"schema": "something-else"}))
    assert len(runs.read_folder(tmp_path)) == 1
    with pytest.raises(runs.RunError):
        runs.read_folder(tmp_path / "missing")
