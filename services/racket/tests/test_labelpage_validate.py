"""The label page (R11), the files, and the validate command's real-data path. Owner: aryan."""

from __future__ import annotations

import numpy as np
import pytest

from racket import io, labelpage, render, validate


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


# ---- the tape colour for --score and the bare-frame break-even ------------------------------------------------

DULL_ORANGE = np.array([0.85, 0.45, 0.15])  # far from the default pure green
DULL_BLUE = np.array([0.15, 0.35, 0.85])


class _TapedFrames:
    """MOCK: two hits, grey frames with three 6 px squares of tape at the tape places, one colour per hit."""

    centres = {"tip": (60.0, 50.0), "hoop_left": (140.0, 70.0), "hoop_right": (100.0, 150.0)}

    def __init__(self, colours=(DULL_ORANGE, DULL_ORANGE)):
        self.colours = {"m0": colours[0], "m1": colours[1]}
        self.hits = [{"hit_id": h, "clip": "m.mov", "contact_frame": 100 + 50 * i, "hand_px": [100.0, 100.0]}
                     for i, h in enumerate(self.colours)]

    def image(self, task):
        img = np.full((200, 200, 3), 0.5) + np.random.default_rng(task.frame).normal(0.0, 0.01, (200, 200, 3))
        for x, y in self.centres.values():
            img[int(y) - 3:int(y) + 3, int(x) - 3:int(x) + 3] = self.colours[task.hit_id]
        return img


def _clicks_on_tape(hits=("m0", "m1")):
    recs = []
    for hit in hits:
        recs.append({"kind": "click", "key": f"{hit}@0", "hit_id": hit, "offset": 0, "name": "butt", "xy": None})
        for name, (x, y) in _TapedFrames.centres.items():
            recs.append({"kind": "click", "key": f"{hit}@0", "hit_id": hit, "offset": 0, "name": name,
                         "xy": [x + 1, y - 1]})
    return recs


def test_colour_is_learned_from_the_other_hits_clicked_tape_pixels():
    src, recs = _TapedFrames(), _clicks_on_tape()
    rgb, per_hit, how = labelpage.choose_colours(None, recs, src)
    assert set(per_hit) == {"m0", "m1"} and "leaving that hit out" in how and "6 points over 2 hits" in how
    assert all(np.allclose(c, DULL_ORANGE, atol=0.03) for c in per_hit.values())
    found = labelpage.score(recs, labelpage.tape_detections(recs, src, rgb, per_hit))["points"]
    assert all(found[n]["found"] == 2 for n in _TapedFrames.centres), found
    missed = labelpage.score(recs, labelpage.tape_detections(recs, src))["points"]  # the old pure green default
    assert all(missed[n]["found"] == 0 for n in _TapedFrames.centres), missed


def test_a_hit_is_never_scored_with_a_colour_learned_from_its_own_clicks():
    src = _TapedFrames((DULL_ORANGE, DULL_BLUE))
    _, per_hit, _ = labelpage.choose_colours(None, _clicks_on_tape(), src)
    assert np.allclose(per_hit["m0"], DULL_BLUE, atol=0.03) and np.allclose(per_hit["m1"], DULL_ORANGE, atol=0.03)
    rgb, per_hit, how = labelpage.choose_colours(None, _clicks_on_tape(("m0",)), src)
    assert per_hit == {} and np.allclose(rgb, render.TAPE_RGB) and "only one hit has tape clicks" in how


def test_colour_option_wins_and_the_default_is_said_out_loud():
    src = _TapedFrames()
    rgb, per_hit, how = labelpage.choose_colours(labelpage.parse_colour("10, 20,30"), _clicks_on_tape(), src)
    assert np.allclose(rgb, np.array([10, 20, 30]) / 255.0) and per_hit == {} and "from --colour" in how
    rgb, per_hit, how = labelpage.choose_colours(None, [], src)
    assert np.allclose(rgb, render.TAPE_RGB) and "51,255,64" in how and "no tape point was clicked" in how


def test_bad_colour_is_refused_in_plain_words(capsys):
    for bad in ("1,2", "a,b,c", "300,0,0", "-1,0,0", "nan,0,0"):
        with pytest.raises(labelpage.LabelError, match="three numbers from 0 to 255"):
            labelpage.parse_colour(bad)
    assert labelpage.main(["--session", "no-such-session", "--score", "--colour", "300,0,0"]) == 2
    assert "Cannot start: --colour" in capsys.readouterr().out


def test_score_compares_click_repeatability_with_the_2px_break_even():
    def recs(gap):
        return [{"kind": "click", "key": "h1@-5", "hit_id": "h1", "offset": -5, "name": "tip", "xy": [10, 10]},
                {"kind": "click", "key": "h1@-5#repeat", "hit_id": "h1", "offset": -5, "name": "tip",
                 "xy": [10 + gap, 10]}]
    assert labelpage.BREAK_EVEN_PX == 2.0
    good, poor = labelpage.score(recs(1.0), {}), labelpage.score(recs(10.0), {})
    assert good["break_even_bare_px"] == 2.0 and good["click_sd_px"] < 2.0 and good["tape_buys_little"] is True
    assert poor["click_sd_px"] > 2.0 and poor["tape_buys_little"] is False
    assert labelpage.score(recs(1.0)[:1], {})["tape_buys_little"] is None


def test_click_sd_is_a_lower_bound_with_a_chi_square_interval():
    out = labelpage.click_sd([1.0, 2.0, 1.5, 0.5, 1.2, 2.2, 0.8, 1.1, 1.9, 1.4])
    lo, hi = out["click_sd_interval_px"]
    assert out["click_sd_is_lower_bound"] is True and lo < out["click_sd_px"] < hi
    assert 0.5 < hi / lo < 4.0  # ten pairs: wide, but finite
    rng = np.random.default_rng(3)
    covered = 0
    for _ in range(400):  # MOCK clicks with a true sd of 1.5 px per axis
        d = rng.normal(0.0, 1.5 * np.sqrt(2.0), (10, 2))
        lo, hi = labelpage.click_sd(list(np.hypot(d[:, 0], d[:, 1])))["click_sd_interval_px"]
        covered += lo <= 1.5 <= hi
    assert 0.90 <= covered / 400 <= 0.99
    assert labelpage.click_sd([])["click_sd_px"] is None


def test_real_table_header_does_not_call_everything_mock():
    c = validate.Check("V1", "a real check", "1 of 2", "at least 70% of pairs", "FAIL")
    assert "Every number is MOCK" not in validate.render_table([c], "t", validate.REAL_NOTE)
    assert "Every number is MOCK" in validate.render_table([c], "t")
