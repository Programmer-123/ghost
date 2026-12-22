"""The click page: a real local round trip on MOCK frames, refusals, and the page's own text. Owner: aryan."""

from __future__ import annotations

import json

import pytest

from bowltarget import io
from bowltarget import labelpage as lp
from bowltarget import labels as lb
from bowltarget import mock


def test_self_check_over_local_http(tmp_path):
    got = lp.self_check(tmp_path)
    assert all(got.values()), got


def test_the_page_text():
    assert lp.page_problems() == []
    assert lp.page_problems(lp.PAGE.replace("#FF8A3D", "#000")) == ["colour #FF8A3D is missing"]
    assert any("network" in p for p in lp.page_problems(lp.PAGE + '<link href="https://x">'))


def _lab(tmp_path, scale=0.25):
    s = mock.make()
    frames = mock.MockFrames(s, scale=scale)
    meta = dict(s.meta, size=frames.info["size"], session="t")
    return lp.Labeller(frames, tmp_path / "labels" / "t.jsonl", meta), frames


def test_deliveries_replace_and_delete(tmp_path):
    lab, frames = _lab(tmp_path)
    try:
        rec = {"id": "d001", "block": "yorkers", "result": "pitched", "pitch": {"frame": 3, "xy": [10.0, 20.0]}}
        lab.delivery(rec)
        lab.delivery(dict(rec, result="full_toss", pitch=None, pace_kph="121"))
        st = lab.state()
        assert [(d["id"], d["result"], d["pace_kph"]) for d in st["deliveries"]] == [("d001", "full_toss", 121.0)]
        assert st["next_id"] == "d002" and st["blocks"] == list(mock.KINDS)
        lab.delete("d001")
        assert lab.state()["deliveries"] == []
    finally:
        frames.close()


@pytest.mark.parametrize("bad, words", [
    ({"result": "pitched", "pitch": None}, "click where the ball pitched"),
    ({"result": "full_toss", "pitch": {"frame": 1, "xy": [1, 1]}}, "has no pitching point"),
    ({"result": "bounced"}, "result must be"),
    ({"result": "not_seen", "pace_kph": 300}, "outside 40 to 170"),
    ({"result": "not_seen", "block": ""}, "block"),
    ({"result": "pitched", "pitch": {"frame": 1, "xy": [9999, 1]}}, "outside the"),
])
def test_bad_deliveries_are_refused(tmp_path, bad, words):
    lab, frames = _lab(tmp_path)
    try:
        with pytest.raises(io.BowlError, match=words):
            lab.delivery(dict({"id": "d001", "block": "short"}, **bad))
        assert lab.state()["deliveries"] == []
    finally:
        frames.close()


def test_pitch_clicks_undo_and_cant_see(tmp_path):
    lab, frames = _lab(tmp_path)
    try:
        lab.pitch({"name": "bat_crease_left", "xy": [10, 20], "frame": 0})
        lab.pitch({"name": "bat_middle_stump", "xy": None, "frame": 0})
        assert lab.state()["pitch_points"] == {"bat_crease_left": [10.0, 20.0], "bat_middle_stump": None}
        assert lab.state()["next_point"] == "bat_crease_right"
        lab.pitch_undo()
        assert lab.state()["pitch_points"] == {"bat_crease_left": [10.0, 20.0]}
        with pytest.raises(io.BowlError, match="unknown pitch point"):
            lab.pitch({"name": "tee", "xy": [1, 1]})
    finally:
        frames.close()


def test_a_log_for_another_clip_is_refused(tmp_path):
    lab, frames = _lab(tmp_path)
    frames.close()
    s = mock.make()
    other = dict(s.meta, clip="another.mov", session="t")
    with pytest.raises(io.BowlError, match="another clip"):
        lp.Labeller(frames, lab.log, other)


def test_the_log_is_what_the_report_reads(tmp_path):
    lab, frames = _lab(tmp_path)
    try:
        lab.delivery({"id": "d001", "block": "short", "result": "not_seen"})
        snap = lab.snapshot()
    finally:
        frames.close()
    a, b = lb.load(lab.log), lb.load(snap)
    assert a["deliveries"] == b["deliveries"] and json.loads(snap.read_text())["label"] == "MOCK"
    assert lb.check_meta(a["meta"])["size"] == [480, 270]
