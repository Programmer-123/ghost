"""reference.normalise: mirroring, the court frame, time zero at contact, the phase marks and the time warp."""

from __future__ import annotations

import json

import numpy as np
import pytest

from proshape.phases import hand_speed
from proshape.skeleton import Track
from reference.normalise import (PHASE_GRID, NormaliseError, load_skeleton, normalise, normalise_row, phase_time,
                                 skeleton_path, warp)
from reference.synth import synthetic_swing

L_ANKLE, R_ANKLE, R_WR = 27, 28, 16


def test_a_right_hander_lands_on_the_courts_axes_centred_on_the_hips():
    norm = normalise(synthetic_swing())
    hip = (norm.P[:, 23] + norm.P[:, 24]) / 2
    assert np.allclose(hip, 0.0, atol=1e-12)
    # Facing the front wall (-z), y up: the front (left) foot is nearer the front wall, the shoulders above the hips.
    assert np.all(norm.P[:, L_ANKLE, 2] < norm.P[:, R_ANKLE, 2])
    assert np.all(norm.P[:, 11:13, 1] > 0)
    assert not norm.mirrored and norm.hand == "R"


def test_a_left_hander_normalises_onto_the_right_handers_swing():
    right = normalise(synthetic_swing(hand="R"))
    left = normalise(synthetic_swing(hand="L"), hand="L")
    assert left.mirrored and left.hand == "L"
    assert np.allclose(left.P, right.P, atol=1e-9)
    assert left.marks == right.marks
    assert np.allclose(left.phase, right.phase)


def test_the_given_hand_wins_over_the_swings_own():
    swing = synthetic_swing(hand="L")
    swing["metadata"]["hand"] = "R"  # a wrong guess in the file
    assert normalise(swing, hand="left").mirrored
    assert not normalise(swing).mirrored


def test_time_zero_is_the_sound_even_between_frames():
    swing = synthetic_swing(t_contact_s=12.0)
    norm = normalise(swing, t_contact_s=12.0015)  # frames are 4.17 ms apart: the nearest is the one at 12.0
    c = norm.marks["contact"]
    assert c == swing["contactFrame"]
    assert norm.t_ms[c] == pytest.approx(-1.5, abs=1e-6)
    assert norm.mark_ms["contact"] == 0.0
    assert norm.phase[c] == pytest.approx(2.0, abs=0.05)
    assert norm.contact_from.startswith("sound")


def test_the_sound_contact_takes_off_the_travel_the_skeleton_file_records():
    swing = synthetic_swing(t_contact_s=12.0)
    swing["metadata"] = {**(swing.get("metadata") or {}), "sound_travel_s": 0.0146}
    norm = normalise(swing, t_contact_s=12.0146)  # heard 14.6 ms after contact (measure/timing.py)
    c = norm.marks["contact"]
    assert c == swing["contactFrame"] and norm.t_ms[c] == pytest.approx(0.0, abs=1e-6)
    assert norm.contact_from.startswith("sound")


def test_without_a_sound_contact_the_contact_frame_is_used_and_said():
    swing = synthetic_swing(t_contact_s=12.0)
    norm = normalise(swing)
    assert "contactFrame" in norm.contact_from and norm.marks["contact"] == swing["contactFrame"]
    outside = normalise(swing, t_contact_s=99.0)
    assert "outside the clip" in outside.contact_from


def test_the_peak_speed_rule_times_contact_from_the_hand_alone():
    swing = synthetic_swing()
    norm = normalise(swing, t_contact_s=12.0, contact_rule="peak_speed")
    track = Track(id="x", t=norm.t, world=norm.P[:, :33], fps_real=norm.fps_real, hand="R")
    assert norm.marks["contact"] == int(np.nanargmax(hand_speed(track)))
    assert norm.t_ms[norm.marks["contact"]] == 0.0
    assert "peak" in norm.contact_from
    assert norm.marks["contact"] != swing["contactFrame"]  # the made-up hand is fastest a little before the sound


def test_phase_time_is_piecewise_linear_through_the_marks():
    norm = normalise(synthetic_swing(), t_contact_s=12.0)
    for mark, value in (("top", 0.0), ("forward", 1.0), ("contact", 2.0), ("finish", 3.0)):
        assert norm.phase[norm.marks[mark]] == pytest.approx(value, abs=1e-9)
    assert np.all(np.diff(norm.phase) > 0)
    assert norm.phase[0] < 0 and norm.phase[-1] > 3  # carried on past the ends
    assert norm.ms_at_phase(2.0) == pytest.approx(0.0, abs=1e-9)
    assert norm.ms_at_phase(0.0) == pytest.approx(norm.mark_ms["top"])
    assert norm.fps_real == pytest.approx(240.0)


def test_phase_time_refuses_marks_out_of_order():
    with pytest.raises(NormaliseError, match="in order"):
        phase_time(np.arange(5.0), [-100.0, -150.0, 0.0, 200.0])
    with pytest.raises(NormaliseError, match="in order"):
        phase_time(np.arange(5.0), [-100.0, -50.0, 0.0])


def test_the_time_warp_lines_up_two_tempos():
    slow = normalise(synthetic_swing(backswing_s=0.45, forward_s=0.30), t_contact_s=12.0)
    quick = normalise(synthetic_swing(backswing_s=0.60, forward_s=0.24), t_contact_s=12.0)
    grid = PHASE_GRID[(PHASE_GRID >= 0) & (PHASE_GRID <= 3)]
    a, b = warp(slow, grid), warp(quick, grid)
    in_phase = np.linalg.norm(a[:, R_WR] - b[:, R_WR], axis=1)
    # The same real milliseconds from contact instead of the same phase:
    ms = slow.ms_at_phase(grid)

    def hand_at(norm, when_ms):
        return np.stack([np.interp(when_ms, norm.t_ms, norm.P[:, R_WR, k]) for k in range(3)], axis=1)

    in_ms = np.linalg.norm(hand_at(slow, ms) - hand_at(quick, ms), axis=1)
    assert np.median(in_phase) < 0.02
    assert np.median(in_ms) > 3 * np.median(in_phase)


def test_warp_is_nan_outside_the_swing():
    norm = normalise(synthetic_swing(before_s=0.3), t_contact_s=12.0)
    out = warp(norm, [-50.0, 1.0, 50.0])
    assert np.isnan(out[0]).all() and np.isnan(out[2]).all() and np.isfinite(out[1, :33]).all()


def test_swings_that_cannot_be_normalised_are_refused():
    swing = synthetic_swing()
    with pytest.raises(NormaliseError, match="contact_rule"):
        normalise(swing, contact_rule="speed threshold")
    short = dict(swing, frames=swing["frames"][:2])
    with pytest.raises(NormaliseError, match="three frames"):
        normalise(short)
    backwards = dict(swing, frames=swing["frames"][::-1])
    with pytest.raises(NormaliseError, match="increase"):
        normalise(backwards)
    no_hand = {k: v for k, v in swing.items() if k != "metadata"}
    with pytest.raises(NormaliseError, match="which hand"):
        normalise(no_hand)


def test_normalise_row_uses_the_rows_contact_and_id():
    swing = synthetic_swing(t_contact_s=30.0)
    norm = normalise_row({"hit_id": "h7", "t_contact_s": 30.001}, swing)
    assert norm.hit_id == "h7" and norm.contact_from.startswith("sound")


def test_skeleton_files_follow_the_swings_contract(tmp_path):
    path = skeleton_path("2026-12-05-data1", "2026-12-05-data1-007", tmp_path)
    assert path == tmp_path / "2026-12-05-data1" / "swings" / "2026-12-05-data1-007.json"
    assert load_skeleton("2026-12-05-data1", "2026-12-05-data1-007", tmp_path) is None
    path.parent.mkdir(parents=True)
    swing = synthetic_swing()
    path.write_text(json.dumps(swing), encoding="utf-8")
    assert load_skeleton("2026-12-05-data1", "2026-12-05-data1-007", tmp_path)["id"] == swing["id"]
    path.write_text("{", encoding="utf-8")
    assert load_skeleton("2026-12-05-data1", "2026-12-05-data1-007", tmp_path) is None
    for bad in ("../secret", "a/b", ""):
        with pytest.raises(ValueError, match="plain name"):
            skeleton_path("s", bad, tmp_path)
