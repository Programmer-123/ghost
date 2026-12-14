"""io.py: the write guard, the read guard and the hand clicks of a fake session. Owner: aryan."""

from __future__ import annotations

import json
import os

import pytest

from balltrack import io
from balltrack.core import InputError
from balltrack.tests import fake

OK = {"report_only": True, "x": 1}


def test_reports_go_only_to_its_own_folder_or_outside_data(tmp_path):
    own = tmp_path / "data" / "processed" / "frontier" / "balltrack" / "a.json"
    assert io.write_json(own, OK, root=tmp_path) == own
    assert json.loads(own.read_text())["report_only"] is True
    out = tmp_path / "elsewhere" / "b.json"
    io.write_json(out, OK, root=tmp_path)
    for bad in (tmp_path / "data" / "raw" / "c.json", tmp_path / "data" / "processed" / "sessions" / "c.json",
                tmp_path / "data" / "processed" / "trials" / "c.json", tmp_path / "docs" / "showcase" / "c.json",
                tmp_path / "data" / "Processed" / "sessions" / "c.json", tmp_path / "DATA" / "RAW" / "c.json",
                tmp_path / "data" / "processed" / "frontier" / "other" / "c.json"):
        with pytest.raises(InputError):
            io.write_json(bad, OK, root=tmp_path)
        assert not bad.exists()


def test_never_overwrites_and_never_follows_a_symlink_into_a_forbidden_place(tmp_path):
    own = tmp_path / "data" / "processed" / "frontier" / "balltrack"
    own.mkdir(parents=True)
    first = own / "a.json"
    io.write_json(first, OK, root=tmp_path)
    with pytest.raises(InputError):
        io.write_json(first, OK, root=tmp_path)
    raw = tmp_path / "data" / "raw"
    raw.mkdir(parents=True)
    link = tmp_path / "out.json"
    os.symlink(raw / "target.json", link)  # a dangling symlink whose target is in data/raw
    with pytest.raises(InputError):
        io.write_json(link, OK, root=tmp_path)
    assert not (raw / "target.json").exists()
    folder_link = tmp_path / "linked"
    os.symlink(raw, folder_link)
    with pytest.raises(InputError):
        io.write_json(folder_link / "x.json", OK, root=tmp_path)
    benign = tmp_path / "ok_link.json"
    os.symlink(tmp_path / "somewhere.json", benign)
    with pytest.raises(InputError):  # an existing symlink is never written through
        io.write_json(benign, OK, root=tmp_path)
    with pytest.raises(InputError):
        io.write_json(tmp_path / "no_flag.json", {"x": 1}, root=tmp_path)


def test_only_data_or_pilot_names_are_read():
    assert io.check_name("2026-12-05-data1") == "2026-12-05-data1"
    assert io.check_name("2026-12-03-pilot") == "2026-12-03-pilot"
    for bad in ("2026-12-09-trial", "2026-12-09-trial-am", "../2026-12-05-data1", "2026-12-05-data1/..", "x",
                "", " 2026-12-05-data1", "2026-12-05-data1\\x"):
        with pytest.raises(InputError):
            io.check_name(bad)


def test_listing_never_names_a_trial_and_a_symlink_into_trials_is_refused(tmp_path):
    proc = tmp_path / "data" / "processed" / "sessions"
    for n in ("2026-12-05-data1", "2026-12-09-trial", "2026-12-03-pilot", "2026-12-06-data2"):
        (proc / n).mkdir(parents=True)
        (proc / n / "fixes.jsonl").write_text("")
    trials = tmp_path / "data" / "processed" / "trials"
    trials.mkdir(parents=True)
    (trials / "order.jsonl").write_text("secret\n")
    (proc / "2026-12-06-data2" / "fixes.jsonl").unlink()
    os.symlink(trials / "order.jsonl", proc / "2026-12-06-data2" / "fixes.jsonl")
    assert io.data_sessions(proc) == ["2026-12-05-data1"]
    with pytest.raises(InputError):
        io.safe_path(proc / "2026-12-06-data2" / "fixes.jsonl", proc, proc)
    os.symlink(trials, proc / "2026-12-07-data3")
    with pytest.raises(InputError):
        io.safe_path(proc / "2026-12-07-data3", proc, proc)
    os.symlink(proc / "2026-12-09-trial", proc / "2026-12-08-data4")
    with pytest.raises(InputError):
        io.safe_path(proc / "2026-12-08-data4" / "fixes.jsonl", proc, proc)


def test_a_malformed_line_is_an_input_error(tmp_path):
    p = tmp_path / "fixes.jsonl"
    p.write_text('{"action": "fix"\n')
    with pytest.raises(InputError):
        io.read_clicks(p)
    assert io.read_clicks(tmp_path / "missing.jsonl") == []


def test_a_wall_click_with_a_bad_frame_size_is_an_input_error(tmp_path):
    line = {"v": 1, "id": "fix-1", "at": "2026-12-05T10:00:00Z", "action": "fix", "session": fake.NAME,
            "hit_id": "h1", "clip": "a.mov", "sound_t_contact_s": 0.1, "contact": None,
            "wall": {"frame": 3, "ball_px": [10.0, 20.0], "frame_size": [320, 240], "time": "hand", "spot": "A"}}
    p = tmp_path / "fixes.jsonl"
    p.write_text(json.dumps(line) + "\n")
    assert len(io.read_clicks(p)) == 1
    for bad in ([None, 240], [320.5, 240], [False, 240], [0, 240], [320, float("inf")], "320x240", [320], {}):
        line["wall"]["frame_size"] = bad
        p.write_text(json.dumps(line) + "\n")
        with pytest.raises(InputError, match="frame_size"):
            io.read_clicks(p)
    del line["wall"]["frame_size"]
    p.write_text(json.dumps(line) + "\n")
    assert len(io.read_clicks(p)) == 1  # no frame_size at all is fine: the size check is then skipped


def test_gather_reads_the_fake_session_s_clicked_frames(tmp_path, monkeypatch):
    raw, proc, n = fake.make_session(tmp_path, monkeypatch)
    assert all(p.stat().st_size == 0 for p in (raw / fake.NAME / "phone").glob("*.mov"))  # placeholders, no video
    g = io.gather([fake.NAME], raw, proc, fake.media)
    assert g.clicks == n and len(g.windows) == n and not g.skipped
    w = g.windows[0]
    assert w.frames.ndim == 3 and 0 <= w.k < w.frames.shape[0] and w.ball_px == fake.BALL_PX
    x, y = int(round(w.click[0])), int(round(w.click[1]))
    assert w.frames[w.k, y, x] < 120  # the hand click sits on the dark ball in the cropped frame


def test_the_tests_never_open_a_video_file(tmp_path, monkeypatch):
    import cv2

    import measure.wall_point as wp

    with pytest.raises(AssertionError):
        cv2.VideoCapture(str(tmp_path / "x.mov"))  # refused in every test (conftest.no_video_file)
    own_reader = wp.read_windows
    raw, proc, _ = fake.make_session(tmp_path, monkeypatch)
    monkeypatch.setattr(wp, "read_windows", own_reader)  # wall_point's own reader would open the clip: refused
    with pytest.raises(AssertionError, match="video file"):
        io.gather([fake.NAME], raw, proc, fake.media)


def test_a_session_holding_a_symlink_into_trials_is_refused_whole(tmp_path, monkeypatch):
    raw, proc, _ = fake.make_session(tmp_path, monkeypatch)
    dry = tmp_path / "data" / "processed" / "trials-dryrun"
    dry.mkdir(parents=True)
    (dry / "order.jsonl").write_text("secret\n")
    (raw / fake.NAME / "watch").mkdir()
    os.symlink(dry, raw / fake.NAME / "watch" / "export")
    with pytest.raises(InputError):
        io.gather([fake.NAME], raw, proc, fake.media)
    with pytest.raises(InputError):
        io.safe_path(dry / "order.jsonl", tmp_path, proc)
