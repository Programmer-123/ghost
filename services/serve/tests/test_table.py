"""The serve table: the join of clicks, calibration, pose and watch, and every empty cell's reason. Owner: aryan."""

from __future__ import annotations

import numpy as np
import pytest

from serve import labels as lb
from serve import marks, mock
from serve import swing as sw
from serve import table as tb
from serve import watchjoin as wj
from serve.errors import BadInputError, NotEnoughDataError


def test_one_row_per_serve_labelled_and_report_only(small):
    t = small["table"]
    assert len(t["rows"]) == len(small["s"].serves) == 16
    assert t["report_only"] is True and t["label"] == lb.MOCK and t["measures"] == list(sw.MEASURES)
    for r in t["rows"]:
        for c in t["columns"]:
            assert r[c] is not None or c in r["missing"] or c in ("call_agrees", "close_call", "in_out",
                                                                  "landing_side_m", "landing_depth_m",
                                                                  "landing_sd_x_m", "landing_sd_y_m", "contact_frame",
                                                                  "bounce_frame", "target"), (r["serve_id"], c)


def test_landings_match_the_mock_truth_within_their_uncertainty(small):
    truth = {x["serve_id"]: x for x in small["s"].truth}
    n = 0
    for r in small["table"]["rows"]:
        if r["landing_x_m"] is None:
            assert truth[r["serve_id"]]["net"] and r["in_out"] == "net"
            continue
        e = np.array([r["landing_x_m"], r["landing_y_m"]]) - truth[r["serve_id"]]["landing_xy_m"]
        assert np.linalg.norm(e) < 4 * r["landing_unc_m"]
        assert r["call_agrees"] in (True, False) and r["in_out"] in ("in", "out")
        n += 1
    assert n >= 13


def test_swing_measures_match_the_mock_truth(small):
    truth = {x["serve_id"]: x for x in small["s"].truth}
    tol = {"toss_side_m": 0.06, "toss_height_m": 0.06, "contact_height_m": 0.06, "toss_to_impact_s": 0.03,
           "peak_arm_speed_dps": 60.0}
    for r in small["table"]["rows"]:
        for k, t in tol.items():
            if r[k] is not None:
                assert abs(r[k] - truth[r["serve_id"]][k]) < t, (r["serve_id"], k)
    # shock at about 100 Hz is coarse: a short knock falls between samples, so it mostly reads low
    rel = np.array([r["shock_g"] / truth[r["serve_id"]]["shock_g"] - 1 for r in small["table"]["rows"]])
    assert rel.size == 16 and -0.6 < float(np.median(rel)) < 0.1


def test_missing_clicks_leave_cells_empty_with_a_reason(small):
    lab = {**small["lab"], "serves": [dict(s) for s in small["lab"]["serves"]]}
    lab["serves"][0]["apex"] = None
    lab["serves"][1]["contact_frame"] = None
    t = tb.build(lab, small["cal"], small["s"].pose, None, mock=True, watch_why="no watch export given (--watch)")
    r0, r1 = t["rows"][0], t["rows"][1]
    assert r0["toss_side_m"] is None and "apex" in r0["missing"]["toss_side_m"]
    assert r1["contact_height_m"] is None and "contact" in r1["missing"]["contact_height_m"]
    assert all(r["shock_g"] is None and r["missing"]["shock_g"].startswith("no watch") for r in t["rows"])
    t2 = tb.build(lab, small["cal"], None, None, mock=True, pose_why="no pose")
    assert all(r["missing"]["toss_height_m"] == "no pose" for r in t2["rows"])


def test_watch_contact_comes_from_the_knock_when_no_contact_is_clicked(small):
    lab = {**small["lab"], "serves": [dict(s, contact_frame=None) for s in small["lab"]["serves"]]}
    t = tb.build(lab, small["cal"], small["s"].pose, small["join"], mock=True)
    with_contact = [r for r in t["rows"] if r["contact_height_m"] is not None]
    assert len(with_contact) >= 12  # the knock (on the video clock) stands in for the contact frame


def test_watch_join_from_a_sync_file_and_from_too_few_contacts(small):
    fit = small["join"].fit
    sync = {"pairs": [{"phone_s": float(p), "watch_s": float(w)} for p, w in zip(fit.phone_s, fit.watch_s)],
            "drift_fitted": fit.drift_fitted, "drift_ppm": fit.drift_ppm}
    j = wj.join_from_sync(small["s"].watch, sync)
    assert j.fit.to_watch(100.0) == pytest.approx(fit.to_watch(100.0), abs=1e-3)
    with pytest.raises(NotEnoughDataError):
        wj.join_from_contacts(small["s"].watch, [10.0, 20.0])
    with pytest.raises(BadInputError):
        wj.join_from_sync(small["s"].watch, {"nothing": 1})
    assert abs(small["join"].fit.offset_s - mock.WATCH_OFFSET_S) < 0.02


def test_labels_replay_handles_replace_delete_and_undo():
    meta = {"fps": 60.0, "size": [3840, 2160], "n_frames": 1000, "side": "deuce", "hand": "right"}
    serve = {"kind": "serve", "id": "s001", "bounce": {"frame": 50, "xy": [100, 200]}, "contact_frame": 20,
             "apex": None, "target": "T", "type": "first", "call": "in"}
    recs = [dict(meta, kind="meta"), {"kind": "court", "name": "far_service_T", "xy": [1, 2]},
            {"kind": "court", "name": "far_service_L", "xy": [3, 4]}, {"kind": "court_undo"}, serve,
            dict(serve, call="out"), dict(serve, id="s002"), {"kind": "delete", "id": "s002"},
            dict(serve, id="s003", type="huge")]
    lab = marks.replay(recs)
    assert lab["court_points"] == {"far_service_T": [1.0, 2.0]}
    assert [(s["id"], s["call"]) for s in lab["serves"]] == [("s001", "out")]


@pytest.mark.parametrize("bad", [{"type": "lob"}, {"call": "maybe"}, {"target": "middle"}, {"bounce": None},
                                 {"contact_frame": 60}, {"bounce": {"frame": 50, "xy": [5000, 10]}},
                                 {"contact_frame": 2.5}, {"id": "a/b"}])
def test_bad_serve_records_are_refused(bad):
    meta = {"fps": 60.0, "size": [3840, 2160], "n_frames": 1000}
    good = {"id": "s001", "bounce": {"frame": 50, "xy": [100, 200]}, "contact_frame": 20, "apex": None,
            "target": "T", "type": "first", "call": "in"}
    assert marks.check_serve(good, meta)["id"] == "s001"
    with pytest.raises(BadInputError):
        marks.check_serve({**good, **bad}, meta)


def test_meta_needs_fps_and_size():
    with pytest.raises(BadInputError):
        marks.check_meta({"side": "deuce"})
    assert marks.check_meta({"fps": 59.94, "size": [3840, 2160]})["side"] == "deuce"


def test_pose_runs_on_each_serve_window_through_a_pose_function(small):
    lab = small["lab"]
    windows = sw.pose_windows(lab["serves"], 60.0, tb.FLIGHT_GUESS_S)
    assert len(windows) == len(lab["serves"])  # every MOCK serve has a contact or a bounce
    calls = []

    def fake(clip, start_s, end_s):
        calls.append((clip, start_s, end_s))
        t = np.arange(start_s, end_s, 1 / 60)
        return {"t": t, "img": np.zeros((len(t), 33, 3)), "vis": np.ones((len(t), 33))}

    pose = sw.run_pose("clip.mov", dict(list(windows.items())[:2]), fake)
    assert len(calls) == 2 and set(pose) == set(list(windows)[:2])
    first = pose[list(windows)[0]]
    assert np.asarray(first["img"]).shape[1:] == (33, 2) and calls[0][2] - calls[0][1] == pytest.approx(2.65)
