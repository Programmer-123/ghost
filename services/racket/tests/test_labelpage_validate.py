"""The label page (R11), the files, and the validate command's real-data path. Owner: aryan."""

from __future__ import annotations

import numpy as np

from racket import io, labelpage, validate


def test_r11_label_page_round_trip(tmp_path):
    out = labelpage.self_check(tmp_path)
    assert all(out.values()), out


def test_undo_removes_the_latest_click_and_repeats_are_left_out():
    recs = [{"kind": "click", "key": "h1@-5", "hit_id": "h1", "offset": -5, "name": "butt", "xy": [1, 2]},
            {"kind": "click", "key": "h1@-5", "hit_id": "h1", "offset": -5, "name": "throat", "xy": [3, 4]},
            {"kind": "undo"},
            {"kind": "click", "key": "h1@-5#repeat", "hit_id": "h1", "offset": -5, "name": "butt", "xy": [1, 3]}]
    assert labelpage.latest_clicks(recs) == {"h1": {-5: {"butt": [1, 2]}}}
    assert labelpage.score(recs, {})["repeat_pairs"] == 1


def test_crop_pads_at_the_frame_edge():
    img = np.ones((100, 200, 3))
    out, corner = labelpage.crop(img, (10.0, 10.0), side=40)
    assert out.shape == (40, 40, 3) and corner == (-10, -10)
    assert out[0, 0, 0] == 0.0 and out[-1, -1, 0] == 1.0


def test_records_survive_a_half_written_line(tmp_path):
    path = tmp_path / "x.jsonl"
    io.append_record(path, {"a": 1})
    with path.open("a") as fh:
        fh.write('{"b": ')
    assert io.read_records(path) == [{"a": 1}]


def test_real_mode_without_clicks_says_so(tmp_path):
    checks = validate.run_real("2026-12-03-pilot", label_dir=tmp_path, input_dir=tmp_path)
    assert [c.status for c in checks] == ["REPORT", "REPORT"]
    assert "no clicks" in checks[0].value


def test_real_mode_runs_the_carry_check_on_mock_clicks(tmp_path):
    from racket import sim

    ses = sim.make_session(17, 1)
    s = ses.swings[0]
    names = labelpage.CLICK_ORDER
    lab = tmp_path / "labels"
    for off in labelpage.FRAME_OFFSETS:
        R, butt = s.truth.racket(np.array([off / 240.0 - 1e-6]))
        uv = s.data.camera.project(ses.model.array(names) @ R[0].T + butt[0])
        for i, n in enumerate(names):
            io.append_record(io.labels_path("mock", lab), {"kind": "click", "key": f"m@{off}", "hit_id": "m",
                                                           "offset": off, "name": n, "xy": uv[i].tolist()})
    io.write_inputs(io.inputs_path("mock", tmp_path), [{
        "hit_id": "m", "t_contact": s.data.t_contact, "fps": 240.0, "block": 0, "gyro_t": s.data.gyro.t,
        "gyro_omega": s.data.gyro.omega, "full_scale_dps": 2000.0, "launch": None}])
    checks = validate.run_real("mock", label_dir=lab, input_dir=tmp_path)
    assert checks[0].numbers["pairs"], checks[0].value
    assert checks[0].status in ("PASS", "FAIL")


def test_validate_lines_and_exit_code():
    c = validate.Check("R0", "a check", "1.0", "at most 2", "PASS")
    assert "PASS" in c.line() and c.as_dict()["report_only"] is True
    assert "1 PASS, 0 FAIL" in validate.render_table([c], "t")
