"""Regression tests for the independent review's findings (serve_review.md, items 1 to 14). Owner: aryan."""

from __future__ import annotations

import json
import os

import numpy as np
import pytest

from serve import io, marks, mock
from serve import labelpage as lp
from serve import labels as lb
from serve import reports as rp
from serve import table as tb
from serve.cli import main
from serve.errors import BadInputError, UnsafePathError

SMALL = ["--first", "8", "--second", "3", "--flat", "3", "--damp", "4", "--gap-s", "4", "--seed", "2"]


@pytest.fixture(scope="module")
def written(tmp_path_factory):
    """A small MOCK session written to disk, a copy of its labels marked as real, and a MOCK calibration."""
    root = tmp_path_factory.mktemp("rev")
    assert main(["mock", "--out", str(root), *SMALL]) == 0
    folder = root / "mock_seed2"
    lines = (folder / "labels.jsonl").read_text(encoding="utf-8").splitlines()
    meta = json.loads(lines[0])
    meta.update(label=lb.MEASURED, clip="real.mov")
    real = root / "real.jsonl"
    real.write_text("\n".join([json.dumps(meta)] + lines[1:]) + "\n", encoding="utf-8")
    cal_out = root / "cal"
    assert main(["calibrate", "--labels", str(folder / "labels.jsonl"), "--out", str(cal_out)]) == 0
    return {"root": root, "folder": folder, "real": real, "cal": cal_out / "calibration.json"}


def _table(out) -> dict:
    return json.loads(sorted(out.glob("table*.json"))[-1].read_text(encoding="utf-8"))


# 1. A MOCK pose or calibration joined to real labels made a MEASURED table.

def test_real_labels_alone_give_a_measured_table(written, tmp_path):
    assert main(["table", "--labels", str(written["real"]), "--out", str(tmp_path)]) == 0
    assert _table(tmp_path)["label"] == lb.MEASURED


def test_a_mock_pose_makes_the_table_mock(written, tmp_path):
    assert main(["table", "--labels", str(written["real"]), "--pose", str(written["folder"] / "pose.json"),
                 "--out", str(tmp_path)]) == 0
    t = _table(tmp_path)
    assert t["label"] == lb.MOCK and t["counts"]["with_toss_height_m"] > 0


def test_a_mock_calibration_makes_the_table_mock(written, tmp_path):
    assert main(["table", "--labels", str(written["real"]), "--calibration", str(written["cal"]),
                 "--out", str(tmp_path)]) == 0
    assert _table(tmp_path)["label"] == lb.MOCK


def test_a_pose_file_of_another_clip_is_refused(written, tmp_path):
    pose = json.loads((written["folder"] / "pose.json").read_text(encoding="utf-8"))
    for change in ({"fps": 30.0}, {"size": [1920, 1080]}, {"label": None}):
        bad = tmp_path / f"pose_{len(list(tmp_path.iterdir()))}.json"
        bad.write_text(json.dumps(dict(pose, **change)), encoding="utf-8")
        assert main(["table", "--labels", str(written["real"]), "--pose", str(bad), "--out", str(tmp_path)]) == 2
    assert not list(tmp_path.glob("table*"))


# 2. --session could send the click log outside --out.

@pytest.mark.parametrize("name", ["../../escaped", "a/b", "..", ".hidden", "", "x" * 65, "a b", "a\\b"])
def test_bad_session_names_are_refused(name):
    with pytest.raises(BadInputError):
        io.check_session(name)


def test_label_session_cannot_leave_out(tmp_path, monkeypatch):
    def no_server(*a, **k):
        raise RuntimeError("the page would have been served")

    monkeypatch.setattr(lp, "serve_page", no_server)
    out = tmp_path / "a" / "b" / "out"
    assert main(["label", "--mock", "--session", "../../escaped_session", "--out", str(out), "--no-open"]) == 2
    assert not list(tmp_path.rglob("escaped_session*"))
    with pytest.raises(RuntimeError):
        main(["label", "--mock", "--session", "2026-12-20", "--out", str(out), "--no-open"])
    assert (out / "labels" / "2026-12-20.jsonl").exists()
    assert io.session_log(out, "ok.name").parent == out / "labels"


# 3. Repeated tape rows were counted twice; a nan was taken and crashed check.

def _tape(tmp_path, rows: list[str]):
    p = tmp_path / f"tape{len(list(tmp_path.iterdir()))}.csv"
    p.write_text("serve_id,from_centre_m,from_service_line_m\n" + "\n".join(rows) + "\n", encoding="utf-8")
    return p


@pytest.mark.parametrize("rows", [["s001,1.0,0.5", "s001,1.0,0.5"], ["s001,nan,0.5"], ["s001,1.0,inf"],
                                  [",1.0,0.5"], ["s001,abc,0.5"]])
def test_tape_refuses_repeats_and_non_numbers(tmp_path, rows):
    with pytest.raises(BadInputError):
        io.read_tape(_tape(tmp_path, rows))


def test_a_repeated_tape_row_cannot_turn_the_check_into_a_pass(written, tmp_path):
    assert main(["table", "--labels", str(written["folder"] / "labels.jsonl"), "--out", str(tmp_path)]) == 0
    table = sorted(tmp_path.glob("table*.json"))[-1]
    row = next(r for r in _table(tmp_path)["rows"] if r["landing_side_m"] is not None)
    mark = f"{row['serve_id']},{row['landing_side_m']},{6.4 - row['landing_depth_m']}"
    assert main(["check", "--table", str(table), "--tape", str(_tape(tmp_path, [mark] * 20)),
                 "--out", str(tmp_path)]) == 2
    assert not list(tmp_path.glob("landing_check*"))


# 4 and 12. Clicks on the ball in the air land LONG; the words say so; the MOCK now makes that error.

def test_the_words_point_at_airborne_clicks():
    reading = rp.landing_check({"side": "deuce", "rows": []}, [])["reading"]
    assert "POSITIVE depth error" in reading and "in the air" in reading
    assert "meets the court" in lp.PAGE and "never its centre" in lp.PAGE
    assert "LONG" in tb.__doc__ and "not zero-mean" in tb.__doc__


def test_mock_nearest_frame_clicks_land_long_and_model_clicks_do_not():
    depth = {}
    for how in mock.BOUNCE_CLICKS:
        s = mock.make(n_first=30, n_second=0, n_flat=0, n_damp=0, gap_s=4.0, seed=5, bounce_click=how)
        lab = marks.replay(mock.log_records(s))
        lab["meta"] = marks.check_meta(lab["meta"])
        from serve import homography as hg

        T = tb.build(lab, hg.calibrate(lab["court_points"], lab["meta"]["size"]), None, None, mock=True)
        truth = {x["serve_id"]: x for x in s.truth}
        depth[how] = np.mean([r["landing_y_m"] - truth[r["serve_id"]]["landing_xy_m"][1] for r in T["rows"]
                              if r["landing_y_m"] is not None])
    assert depth["nearest"] > 0.08  # one-way long
    assert abs(depth["model"]) < 0.06


def test_the_ball_seen_in_the_air_is_above_the_court():
    land, fdir = np.array([-2.0, 15.0]), np.array([0.0, 1.0])
    before, at, after = (mock.ball_seen(land, fdir, "first", 30.0, dt) for dt in (-1 / 120, 0.0, 1 / 120))
    assert at[2] == 0.0 and before[2] > 0.0 and after[2] > 0.0
    assert before[1] < land[1] < after[1]


# 5. Malformed inputs crashed with a traceback (exit 1) instead of exit 2.

def test_malformed_inputs_exit_2(written, tmp_path):
    labels = str(written["folder"] / "labels.jsonl")
    bad = {
        "cal_no_points.json": {"kind": "serve_calibration", "label": "MOCK", "size": [3840, 2160]},
        "cal_list_points.json": {"kind": "serve_calibration", "label": "MOCK", "size": [3840, 2160], "points": [1]},
        "pose_no_serves.json": {"kind": "serve_pose", "label": "MOCK", "fps": 60.0, "size": [3840, 2160]},
        "points_list.json": {"size": [3840, 2160], "points": [[1, 2], [3, 4]]},
        "snap_short_pixel.json": {"meta": {"fps": 60, "size": [3840, 2160]}, "serves": [],
                                  "court_points": {"far_service_T": [5]}},
        "snap_points_list.json": {"meta": {"fps": 60, "size": [3840, 2160]}, "serves": [], "court_points": [1, 2]},
        "sync_list.json": [1, 2, 3],
    }
    for name, data in bad.items():
        (tmp_path / name).write_text(json.dumps(data), encoding="utf-8")
    out = str(tmp_path / "out")
    runs = [["table", "--labels", labels, "--calibration", str(tmp_path / "cal_no_points.json")],
            ["table", "--labels", labels, "--calibration", str(tmp_path / "cal_list_points.json")],
            ["table", "--labels", labels, "--pose", str(tmp_path / "pose_no_serves.json")],
            ["calibrate", "--points", str(tmp_path / "points_list.json")],
            ["calibrate", "--labels", str(tmp_path / "snap_short_pixel.json")],
            ["calibrate", "--labels", str(tmp_path / "snap_points_list.json")],
            ["table", "--labels", str(tmp_path)],
            ["table", "--labels", labels, "--watch", str(written["folder"] / "watch"), "--sync",
             str(tmp_path / "sync_list.json")]]
    for argv in runs:
        assert main(argv + ["--out", out]) == 2, argv


def test_a_short_court_pixel_in_the_log_is_skipped_not_a_crash(tmp_path):
    lines = [{"kind": "meta", "fps": 60, "size": [3840, 2160]}, {"kind": "court", "name": "far_service_T", "xy": [5]}]
    log = tmp_path / "x.jsonl"
    log.write_text("".join(json.dumps(r) + "\n" for r in lines), encoding="utf-8")
    lab = marks.replay(io.read_log(log))
    assert lab["court_points"] == {} and lab["skipped"] == 1
    assert main(["calibrate", "--labels", str(log), "--out", str(tmp_path / "out")]) == 3


def test_validate_real_with_too_few_corners_says_not_enough_data(tmp_path):
    from serve.validate import main as vmain

    lines = [{"kind": "meta", "fps": 60, "size": [3840, 2160]},
             {"kind": "court", "name": "far_service_T", "xy": [100, 100]}]
    log = tmp_path / "x.jsonl"
    log.write_text("".join(json.dumps(r) + "\n" for r in lines), encoding="utf-8")
    assert vmain(["--real", "--labels", str(log)]) == 3


# 6. The label log was appended through a symlink; a log with no meta never got one.

META = {"clip": "c.mov", "fps": 60.0, "size": [640, 360], "n_frames": 100, "session": "t", "side": "deuce",
        "hand": "right", "label": lb.MOCK}


def test_the_label_log_is_never_appended_through_a_symlink(tmp_path):
    victim = tmp_path / "victim.txt"
    victim.write_text("keep me\n", encoding="utf-8")
    (tmp_path / "labels").mkdir()
    link = tmp_path / "labels" / "y.jsonl"
    os.symlink(victim, link)
    with pytest.raises(UnsafePathError):
        io.append_record(link, {"kind": "court_undo"})
    with pytest.raises(UnsafePathError):
        lp.Labeller(None, link, META)
    with pytest.raises(UnsafePathError):
        io.append_record(tmp_path / "victim.txt", {"kind": "court_undo"})
    assert victim.read_text(encoding="utf-8") == "keep me\n"


def test_an_empty_log_gets_its_meta_and_a_log_without_one_is_refused(tmp_path):
    empty = tmp_path / "empty.jsonl"
    empty.write_text("", encoding="utf-8")
    lab = lp.Labeller(None, empty, META)
    assert io.read_log(empty)[0]["kind"] == "meta" and lab.labels()["meta"]["fps"] == 60.0
    lab.court({"name": "far_service_T", "xy": [10.0, 20.0], "frame": 0})
    assert marks.check_meta(marks.replay(io.read_log(empty))["meta"])["fps"] == 60.0
    headless = tmp_path / "headless.jsonl"
    headless.write_text(json.dumps({"kind": "court", "name": "far_service_T", "xy": [1, 2]}) + "\n", encoding="utf-8")
    with pytest.raises(BadInputError):
        lp.Labeller(None, headless, META)
    assert len(io.read_log(headless)) == 1


def test_the_snapshot_is_named_from_the_log_not_the_meta(tmp_path):
    log = tmp_path / "labels" / "safe.jsonl"
    lab = lp.Labeller(None, log, dict(META, session="../../evil"))
    assert lab.snapshot().parent == log.parent


# 7. The MOCK knock is timed as sync.watch times one (half height on the rising edge), so W1 tests the fit.

def test_mock_knocks_are_found_at_the_true_impact(small):
    s, join = small["s"], small["join"]
    kt = np.array([k.t for k in join.knocks])
    true_w = [mock.WATCH_OFFSET_S + (1 + mock.WATCH_DRIFT_PPM * 1e-6) * x["t_contact_s"] for x in s.truth]
    off_ms = np.array([kt[np.argmin(np.abs(kt - w))] - w for w in true_w]) * 1000
    assert abs(float(np.mean(off_ms))) < 1.5  # it was about -4 ms, all of it the MOCK's own definition


# 8. The landing check reports mean Mahalanobis^2, and the L1b bar fails an overstated uncertainty.

def test_the_mahalanobis_bar_fails_an_overstated_or_understated_uncertainty():
    rng = np.random.default_rng(0)
    e = rng.normal(size=(600, 2))
    lo, hi = rp.MAHAL2_BAR
    for scale, ok in ((1.0, True), (1.3, False), (0.75, False)):
        m2 = float(np.mean(np.sum(e ** 2, axis=1) / scale ** 2))
        assert (lo <= m2 <= hi) is ok, (scale, m2)


def test_the_landing_check_reports_mean_mahalanobis2(small):
    rep = rp.landing_check(small["table"], small["s"].tape)
    assert rep["mean_mahalanobis2"] is not None and rep["mean_mahalanobis2_honest"] == 2.0
    assert "Mahalanobis" in rp.check_md(rep, lb.MOCK)


# 9. The pass rule used d rounded to 3 decimals: 0.4996 passed.

def test_the_pass_rule_uses_the_unrounded_d(monkeypatch):
    monkeypatch.setattr(rp, "cohen_d", lambda a, b: 0.4996)
    tables = [{"measures": ["toss_side_m"], "rows": mock.quick_rows(80, seed=s)} for s in (1, 2)]
    m = rp.miss_finder(tables, n_boot=20)["measures"][0]
    assert [d["d"] for d in m["days"]] == [0.5, 0.5]  # shown rounded
    assert m["verdict"] == lb.FAIL
    assert rp.pass_rule([0.4996, 0.6]) == lb.FAIL and rp.pass_rule([None, 0.9]) == lb.FAIL


# 10. Without pose the speed proxy used the ASSUMED server spot.

def test_no_speed_proxy_without_pose(small):
    t = tb.build(small["lab"], small["cal"], None, small["join"], mock=True)
    rows = [r for r in t["rows"] if r["landing_x_m"] is not None]
    assert rows and all(r["ball_speed_proxy_mps"] is None for r in rows)
    assert all(r["missing"]["ball_speed_proxy_mps"] == tb.NO_FEET for r in rows)
    assert any(r["ball_speed_proxy_mps"] is not None for r in small["table"]["rows"])


# 11 and 14. The page records the frame it shows, and the server refuses other sites and host names.

def test_the_page_records_the_frame_shown():
    page = lp.PAGE
    assert "fi=k;img=im" in page and "fi=Math.max" not in page
    assert "Z.onclick=async e=>{if(busy())return" in page
    assert page.count("if(busy())return;cur.contact_frame=fi") == 2


def test_the_server_refuses_other_sites_and_host_names(tmp_path):
    out = lp.self_check(tmp_path)
    assert out["other-site or non-JSON post refused"] and out["other host name refused"]
